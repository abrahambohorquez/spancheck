"""Optional dense winding reference from tifxyz meshes: cuts of the meshes with horizontal rays.

Only needed to attach truth to a graph (`graph --reference ...`) or to calibrate; the rest of spancheck does not use it.

Two mesh layouts are supported, selected by `scroll`:

  - "PHercParis4": the team's 20260701 meshes (`<data_dir>/w0701/20260701*-wAAA-BBB/{x,y,z}.tif`, windings AAA..BBB,
    xyz in the L2 frame, 9.6 um), umbilicus `<data_dir>/anotaciones/umbilicus.json`.
  - "PHerc1545": the community fit's "snap" meshes
    (`<data_dir>/ahggggg_v1/mallas/PHerc1545-proof/r1545_z5300-6800_proof/snap/wNNN_r1545_*/{x,y,z}.tif`, native grid of
    the fit, 9.362 um), umbilicus `<data_dir>/ahggggg_v1/PHerc1545__umbilicus_PHerc1545_drobkov.json`. This is an
    automatic reference, not human truth.

Winding number per vertex: along each mesh row (column direction = along the spiral) the angle around the umbilicus
is unwrapped. Each mesh covers exactly BBB - AAA + 1 windings and starts at the fit's own cut, which is not a fixed
angle with respect to the umbilicus. So the winding is renumbered with the machine's convention: it rises when
crossing theta = 0 in the direction of advance, k = AAA + floor((phi - phi0) / 2 pi) + 1, with phi the angular
advance from the start of the row and phi0 the advance up to the first crossing of theta = 0 (here the cut sits at
-7.5 deg, between the 345 and 0 deg rays, to avoid falling on a ray).

For a ray (z, theta) every mesh is cut with the plane z and the crossings of the resulting polygon with the angle
theta are found; each gives (radius, k). `crossings` returns, per ray, the list sorted by radius.
"""
import glob
import json
import os
import re

import numpy as np
from PIL import Image

from .trace import load_umbilicus

CUT = np.radians(-7.5)   # machine cut: between the 345 and 0 deg rays, so it does not fall on a ray
SCROLLS = ("PHercParis4", "PHerc1545")


class Reference:
    """Reference crossings of one scroll's meshes.

    scroll: "PHercParis4" or "PHerc1545" (mesh layout, see the module docstring).
    data_dir: folder holding the meshes (the scroll's data folder).
    cache_dir: where per-band crossing tables are cached (None = no cache).
    umbilicus: umbilicus json (default: the scroll's standard location under data_dir).
    """

    def __init__(self, scroll, data_dir, cache_dir=None, umbilicus=None):
        if scroll not in SCROLLS:
            raise ValueError(f"scroll must be one of {SCROLLS}")
        self.scroll, self.data_dir, self.cache_dir = scroll, data_dir, cache_dir
        self.p1545 = os.path.join(data_dir, "ahggggg_v1")
        if umbilicus is None:
            umbilicus = (os.path.join(self.p1545, "PHerc1545__umbilicus_PHerc1545_drobkov.json")
                         if scroll == "PHerc1545" else os.path.join(data_dir, "anotaciones", "umbilicus.json"))
        self.umbilicus_path = umbilicus
        self.sense = []     # sign of the angular advance per row (turning direction of the spiral)

    def groups(self):
        out = []
        if self.scroll == "PHerc1545":
            base = os.path.join(self.p1545, "mallas", "PHerc1545-proof", "r1545_z5300-6800_proof", "snap")
            for d in sorted(glob.glob(os.path.join(base, "w*_r1545_*"))):
                m = re.match(r"w(\d+)_r1545", os.path.basename(d))
                if m and os.path.exists(os.path.join(d, "z.tif")):
                    out.append((d, int(m.group(1)), int(m.group(1))))
            return out
        for d in sorted(glob.glob(os.path.join(self.data_dir, "w0701", "20260701*-w*"))):
            m = re.search(r"-w(\d+)-(\d+)$", d)
            if m and os.path.exists(os.path.join(d, "z.tif")):
                out.append((d, int(m.group(1)), int(m.group(2))))
        return out

    def number_rows(self, X, Y, Z, ok, w0, umb):
        """Winding per vertex with the machine convention (rises when crossing CUT in the direction of advance). The
        row starts at winding w0 at the mesh's own cut (first valid column)."""
        K = np.full(X.shape, -1, np.int32)
        for i in range(X.shape[0]):
            cols = np.flatnonzero(ok[i])
            if len(cols) < 2 or cols[0] > 2:
                continue                       # row without a valid start: the winding cut cannot be fixed
            cx, cy = umb(Z[i, cols])
            th = np.unwrap(np.arctan2(Y[i, cols] - cy, X[i, cols] - cx))
            s = np.sign(th[-1] - th[0]) or 1.0
            phi = s * (th - th[0])
            phi0 = (s * (CUT - th[0])) % (2 * np.pi)
            K[i, cols] = w0 + np.floor((phi - phi0) / (2 * np.pi)).astype(np.int32) + 1
            self.sense.append(s)
        return K

    def load_group(self, d, w0, umb):
        X, Y, Z = [np.array(Image.open(os.path.join(d, c + ".tif")), dtype=np.float64) for c in "xyz"]
        ok = (X > 0) & (Y > 0) & (Z > 0)
        # gaps in the middle of a row: unwrap is still valid if the angular jump between valid columns is < pi.
        # Convention: the winding rises when crossing CUT (not at the fit's own cut, which varies from ~4 to ~24 deg);
        # contiguous groups stay continuous (see the module docstring).
        return X, Y, Z, ok, self.number_rows(X, Y, Z, ok, w0, umb)

    @staticmethod
    def cut_at_z(G, z):
        """Polygon of the mesh cut with the plane z: per column, linear interpolation between the rows enclosing z.
        Returns arrays (x, y, k) ordered by column (NaN where there is no cut)."""
        X, Y, Z, ok, K = G
        R, C = Z.shape
        zz = np.where(ok, Z, np.nan)
        a, b = zz[:-1], zz[1:]
        crosses = (a <= z) & (b > z) | (a > z) & (b <= z)
        xs = np.full(C, np.nan)
        ys = np.full(C, np.nan)
        ks = np.full(C, -1)
        rows, cols = np.nonzero(crosses)
        if len(cols) == 0:
            return xs, ys, ks
        # if a column crosses several times (it should not), keep the first
        _, first = np.unique(cols, return_index=True)
        rows, cols = rows[first], cols[first]
        t = (z - Z[rows, cols]) / (Z[rows + 1, cols] - Z[rows, cols])
        xs[cols] = X[rows, cols] + t * (X[rows + 1, cols] - X[rows, cols])
        ys[cols] = Y[rows, cols] + t * (Y[rows + 1, cols] - Y[rows, cols])
        kn = np.where(t < 0.5, K[rows, cols], K[rows + 1, cols])
        ks[cols] = kn
        return xs, ys, ks

    def _cache_file(self, z_rays, thetas_deg):
        prefix = "ref_" if self.scroll == "PHercParis4" else f"ref_{self.scroll}_"
        return os.path.join(self.cache_dir,
                            f"{prefix}z{min(z_rays)}-{max(z_rays)}_n{len(z_rays)}_t{len(thetas_deg)}.json")

    def crossings(self, z_rays, thetas_deg):
        """{(z, theta): [(r, k), ...] sorted by r} for the requested rays, over all meshes.

        The turning direction (`self.sense`) is stored in the cache next to the crossings so that it survives cache
        hits (legacy caches without it give +1)."""
        key = None
        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)
            key = self._cache_file(z_rays, thetas_deg)
            if os.path.exists(key):
                with open(key, encoding="utf-8") as f:
                    d = json.load(f)
                self.sense = list(d.pop("__sense__", []))
                return {tuple(map(float, k.split("|"))): v for k, v in d.items()}
        umb = load_umbilicus(self.umbilicus_path)
        res = {(float(z), float(t)): [] for z in z_rays for t in thetas_deg}
        for d, w0, w1 in self.groups():
            G = self.load_group(d, w0, umb)
            for z in z_rays:
                xs, ys, ks = self.cut_at_z(G, z)
                cx, cy = umb(z)
                v = np.isfinite(xs) & (ks >= 0)
                if v.sum() < 2:
                    continue
                th = np.arctan2(ys - cy, xs - cx)
                rr = np.hypot(xs - cx, ys - cy)
                idx = np.flatnonzero(v)
                for a, b in zip(idx[:-1], idx[1:]):
                    if b - a > 3:
                        continue                # gap in the mesh: do not interpolate across it
                    ta, tb = th[a], th[b]
                    dt = (tb - ta + np.pi) % (2 * np.pi) - np.pi
                    for t in thetas_deg:
                        tr = np.radians(t)
                        da = (tr - ta + np.pi) % (2 * np.pi) - np.pi
                        if dt == 0 or not (0 <= da / dt < 1):
                            continue
                        f = da / dt
                        r = rr[a] + f * (rr[b] - rr[a])
                        k = int(ks[a] if f < 0.5 else ks[b])
                        if w0 <= k <= w1 + 1:   # with the theta = 0 convention, the last stretch of a group is w1 + 1
                            res[(float(z), float(t))].append((float(r), k))
        for k in res:
            res[k].sort()
        if key:
            out = {f"{k[0]}|{k[1]}": v for k, v in res.items()}
            out["__sense__"] = [float(s) for s in self.sense]
            with open(key, "w", encoding="utf-8") as f:
                json.dump(out, f)
        return res


def validate(res):
    """Along a radial ray, consecutive reference crossings must differ by exactly one winding."""
    steps = []
    for v in res.values():
        ks = [k for _, k in v]
        steps += list(np.diff(ks))
    steps = np.array(steps)
    return dict(rays=len(res), crossings=int(sum(len(v) for v in res.values())), steps=len(steps),
                frac_step_1=float((steps == 1).mean()) if len(steps) else None,
                others=dict(zip(*[x.tolist() for x in np.unique(steps[steps != 1], return_counts=True)]))
                if len(steps) else {})

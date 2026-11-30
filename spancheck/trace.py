"""Mask z-slices and machine angular edges: follow each sheet on the mask's z-slice from one ray to the next.

On a horizontal slice the sheets are thin curves. The mask is skeletonized and, from the skeleton pixel closest to each
crossing of ray theta, the skeleton is walked in the direction of increasing theta, choosing at each step the neighbour
that best continues the (smoothed) direction. On reaching angle theta + dtheta the crossing of the neighbouring ray
within TOL_ARRIVAL voxels is looked up and a "same sheet" edge is created (d = 0, or the turning direction if it
crosses the machine's cut between 345 and 0 deg). Confidence features: ambiguous branchings crossed, minimum alignment
margin, gaps jumped and path length against the expected arc. Where sheets touch (frequent) the skeleton merges and the
follower may switch sheets: that is the machine error the question queue is meant to find.

Edges are of type "angular_mask". The umbilicus is a json with `control_points` [{x, y, z}, ...] in the mask frame.
"""
import json
import os
import time

import numpy as np
from scipy import ndimage as ndi

TOL_START = 3.0
TOL_ARRIVAL = 5.0
NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

DEFAULT_MASK_URL = ("s3://vesuvius-challenge-open-data/PHercParis4/representations/predictions/surfaces/"
                    "20260411134726-surface-20260413222639-surface-m7-L2-th0.2.zarr")


def load_umbilicus(path):
    """Function z -> (x, y) interpolating the umbilicus control points of a json file."""
    with open(path, encoding="utf-8") as f:
        u = json.load(f)["control_points"]
    uz = np.array([p["z"] for p in u], float)
    o = np.argsort(uz)
    ux = np.array([p["x"] for p in u], float)[o]
    uy = np.array([p["y"] for p in u], float)[o]
    uz = uz[o]
    return lambda z: (np.interp(z, uz, ux), np.interp(z, uz, uy))


# ---------------------------------------------------------------------------- mask slices
def download_slices(url, out, zs):
    """Download full z-slices of a surface-mask zarr (open bucket, anonymous read) as packed .npy files."""
    import zarr
    os.makedirs(out, exist_ok=True)
    g = zarr.open_group(url, mode="r", storage_options={"anon": True})
    arr = g["0"]
    print(arr.shape, arr.chunks, flush=True)
    for z in zs:
        t = time.time()
        s = np.asarray(arr[z]) > 0
        np.save(os.path.join(out, f"corte_z{z}.npy"), np.packbits(s, axis=None))
        np.save(os.path.join(out, f"corte_z{z}_shape.npy"), np.array(s.shape))
        print(z, s.shape, round(float(s.mean()), 4), round(time.time() - t, 1), "s", flush=True)


def load_slice(d, z):
    """Boolean mask slice z from the folder written by `download_slices`."""
    sh = tuple(np.load(os.path.join(d, f"corte_z{int(z)}_shape.npy")))
    return np.unpackbits(np.load(os.path.join(d, f"corte_z{int(z)}.npy")))[: sh[0] * sh[1]].reshape(sh).astype(bool)


def skeleton(m):
    from skimage.morphology import skeletonize
    return skeletonize(m)


# ---------------------------------------------------------------------------- following
def follow(sk, y0, x0, cx, cy, th_target, turn=1.0, max_steps=6000):
    """Walk the skeleton from (y0, x0) until crossing angle th_target (radians; increasing theta if turn > 0)."""
    H, W = sk.shape
    p = np.array([y0, x0], float)
    th0 = np.arctan2(y0 - cy, x0 - cx)
    v = np.array([np.cos(th0), -np.sin(th0)]) * turn      # tangent (dy, dx) towards increasing theta
    visit = {(y0, x0)}
    ambig, margin_min, gaps, length = 0, 1.0, 0, 0.0
    cur = (y0, x0)
    for _ in range(max_steps):
        cands = []
        for dy, dx in NEIGHBOURS:
            q = (cur[0] + dy, cur[1] + dx)
            if 0 <= q[0] < H and 0 <= q[1] < W and sk[q] and q not in visit:
                u = np.array([dy, dx], float)
                u /= np.linalg.norm(u)
                cands.append((float(u @ v), q, u))
        if not cands:
            # gap: look for skeleton ahead within <= 4 px
            best = None
            for r in (2, 3, 4):
                for ang in np.linspace(-0.6, 0.6, 7):
                    ca, sa = np.cos(ang), np.sin(ang)
                    dvec = np.array([ca * v[0] - sa * v[1], sa * v[0] + ca * v[1]])
                    q = tuple(np.rint(np.array(cur) + r * dvec).astype(int))
                    if 0 <= q[0] < H and 0 <= q[1] < W and sk[q] and q not in visit:
                        best = (q, dvec)
                        break
                if best:
                    break
            if not best:
                return None
            gaps += 1
            q, u = best
        else:
            cands.sort(key=lambda c: -c[0])
            if cands[0][0] < -0.2:
                return None
            good = [c for c in cands if c[0] > 0.3]
            if len(good) >= 2:
                # contiguous neighbours of the same stroke do not count as a branching
                q1, q2 = np.array(good[0][1]), np.array(good[1][1])
                if np.abs(q1 - q2).max() > 1:
                    ambig += 1
                    margin_min = min(margin_min, good[0][0] - good[1][0])
            _, q, u = cands[0]
        length += float(np.hypot(q[0] - cur[0], q[1] - cur[1]))
        v = 0.85 * v + 0.15 * u
        v /= np.linalg.norm(v)
        visit.add(q)
        cur = q
        th = np.arctan2(cur[0] - cy, cur[1] - cx)
        dth = (th - th_target + np.pi) % (2 * np.pi) - np.pi
        if dth * turn >= 0:
            return dict(y=cur[0], x=cur[1], r=float(np.hypot(cur[0] - cy, cur[1] - cx)), ambig=ambig,
                        margin=margin_min, gaps=gaps, length=length)
    return None


def mask_edges(G, slices_dir, umbilicus, dtheta=15.0, sense=1):
    """"angular_mask" edges of graph G, traced on the mask slices in `slices_dir` (one per ray z)."""
    nodes = G["nodes"]
    umb = umbilicus
    by_ray = {}
    for i, n in enumerate(nodes):
        by_ray.setdefault((n["z"], n["theta"]), []).append((n["r"], i))
    out = []
    for z in sorted({n["z"] for n in nodes}):
        sk = skeleton(load_slice(slices_dir, z))
        cx, cy = umb(z)
        # skeleton pixels to start from: distance transform with indices of the nearest one
        dist, (iy, ix) = ndi.distance_transform_edt(~sk, return_indices=True)
        for th in sorted({n["theta"] for n in nodes if n["z"] == z}):
            th2 = (th + dtheta) % 360
            B = by_ray.get((z, th2))
            if not B:
                continue
            rb = np.array([r for r, _ in B])
            for r, i in by_ray[(z, th)]:
                x0 = cx + r * np.cos(np.radians(th))
                y0 = cy + r * np.sin(np.radians(th))
                yi, xi = int(round(y0)), int(round(x0))
                if not (0 <= yi < sk.shape[0] and 0 <= xi < sk.shape[1]) or dist[yi, xi] > TOL_START:
                    continue
                s = follow(sk, int(iy[yi, xi]), int(ix[yi, xi]), cx, cy, np.radians(th2))
                if s is None:
                    continue
                j = int(np.argmin(np.abs(rb - s["r"])))
                if abs(rb[j] - s["r"]) > TOL_ARRIVAL:
                    continue
                arc = np.radians(dtheta) * r
                crosses = int(th2 < th)
                out.append(dict(a=i, b=B[j][1], type="angular_mask", d=sense if crosses else 0, crosses_cut=crosses,
                                ambiguous=s["ambig"], margin=s["margin"], gaps=s["gaps"],
                                excess=float(s["length"] / max(arc, 1.0)), arrival=float(abs(rb[j] - s["r"]))))
        print(z, len(out), flush=True)
    return out


def trace_graph(G, slices_dir, umbilicus, sense=None, dtheta=15.0):
    """Replace the "angular_mask" edges of G with freshly traced ones, and (if G has truth) add d_true and a summary.

    sense: +1/-1 turning direction used for cut-crossing edges; default = the graph summary's `cut_sign`, else +1."""
    if sense is None:
        sense = int(list(G["summary"].get("cut_sign", {"x": 1}).values())[0])
    E = mask_edges(G, slices_dir, umbilicus, dtheta=dtheta, sense=sense)
    if "k_true" in G["nodes"][0]:
        kt = np.array([n["k_true"] for n in G["nodes"]])
        for e in E:
            ka, kb = kt[e["a"]], kt[e["b"]]
            e["d_true"] = int(kb - ka) if ka > -999 and kb > -999 else None
        con = [e for e in E if e["d_true"] is not None]
        err = np.array([e["d"] != e["d_true"] for e in con])
        amb = np.array([e["ambiguous"] for e in con])
        G["summary"]["angular_mask"] = dict(
            n=len(E), with_truth=len(con), frac_error=float(err.mean()) if len(con) else None,
            frac_error_without_branching=float(err[amb == 0].mean()) if (amb == 0).any() else None,
            frac_without_branching=float((amb == 0).mean()) if len(con) else None)
    else:
        G["summary"]["angular_mask"] = dict(n=len(E))
    G["edges"] = [e for e in G["edges"] if e["type"] != "angular_mask"] + E
    return G

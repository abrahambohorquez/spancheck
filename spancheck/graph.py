"""Winding graph from an autowind run, and (optionally) reference truth.

Nodes: sheet crossings on every horizontal ray (z, theta) that autowind detected (those of `steps.csv`, after merging
duplicates). Edges, each with an integer displacement proposed by the machine and features for its confidence:

  - radial: consecutive steps on the same ray (`steps.csv`): d = dr, p_err from autowind's confidence model.
  - vertical: same theta, neighbouring z rays inside the same resolved 192^3 block; d = round(w_b - w_a) with the
    windings of the block's patch graph. Matching is by nearest radius.
  - angular: same z, neighbouring theta rays (15 deg); "same sheet" proposal by nearest radius, d = 0, except across
    the 345 -> 0 deg cut, where d = +-1 (the spiral gains one winding per turn). No machine information beyond the
    radius: the most ambiguous edge, and the one that closes the cycles around the scroll.

Truth (optional): each node is matched to the closest reference crossing in radius on the same ray (tolerance TOL
voxels) and gets k; the reference k are brought to the machine's cut convention (theta = 0) so that angular edges
have comparable truth.

Graph JSON schema (English keys): {"nodes": [...], "edges": [...], "summary": {...}}. Graphs written by the original
Spanish-named research scripts are converted on load (see `load_graph`).
"""
import csv
import glob
import json
import os
import pickle
from collections import defaultdict

import numpy as np

TOL = 5.0          # voxels (9.6 um): half the typical distance between sheets (~18) minus a margin
DTHETA = 15.0

# ---------------------------------------------------------------------------- legacy (Spanish) schema conversion
_EDGE_KEYS = dict(tipo="type", puente="bridge", dr_maquina="machine_dr", cruza_corte="crosses_cut", margen="margin",
                  ambig="ambiguous", huecos="gaps", exceso="excess", llegada="arrival")
_TYPE_VALUES = {"angular_m": "angular_mask"}
_SUMMARY_KEYS = dict(nodos="nodes", nodos_con_verdad="nodes_with_truth", dist_mediana="median_dist",
                     con_verdad="with_truth", sub_conteo="undercount", sobre_conteo="overcount",
                     precision_pasos_conservados="precision_kept_steps", frac_conservados="frac_kept",
                     signo_corte="cut_sign", frac_error_sin_bifurcacion="frac_error_without_branching",
                     frac_sin_bifurcacion="frac_without_branching")


def _convert_summary(s):
    if isinstance(s, dict):
        return {_SUMMARY_KEYS.get(k, "angular_mask" if k == "angular_m" else k): _convert_summary(v)
                for k, v in s.items()}
    return s


def convert_legacy(G):
    """Graph dict with the original Spanish keys -> the package's English schema (values unchanged)."""
    edges = []
    for e in G["aristas"]:
        e2 = {_EDGE_KEYS.get(k, k): v for k, v in e.items()}
        e2["type"] = _TYPE_VALUES.get(e2["type"], e2["type"])
        edges.append(e2)
    return dict(nodes=G["nodos"], edges=edges, summary=_convert_summary(G.get("resumen", {})))


def load_graph(path):
    """Read a graph JSON (English schema, or the legacy Spanish one, converted)."""
    with open(path, encoding="utf-8") as f:
        G = json.load(f)
    return convert_legacy(G) if "nodos" in G else G


def save_graph(G, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(G, f)


# ---------------------------------------------------------------------------- build
def read_steps(run):
    """Rows of the run's steps.csv grouped by ray (z, theta)."""
    with open(os.path.join(run, "steps.csv"), encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    rays = defaultdict(list)
    for f in rows:
        rays[(float(f["z"]), float(f["theta"]))].append(f)
    return rays


def build_graph(run):
    """Nodes and edges (radial, vertical, angular) of an autowind run directory (steps.csv + crops/*.pkl)."""
    rays = read_steps(run)
    nodes = []                      # dict(z, theta, r, i)
    idx = {}                        # (z, theta, i) -> id
    edges = []                      # dict(a, b, d, type, features...)
    for (z, th), fs in sorted(rays.items()):
        fs.sort(key=lambda f: int(f["k"]))
        rs = [float(fs[0]["r_a"])] + [float(f["r_b"]) for f in fs]
        for i, r in enumerate(rs):
            idx[(z, th, i)] = len(nodes)
            nodes.append(dict(z=z, theta=th, r=r, i=i))
        for i, f in enumerate(fs):
            dr = None if f["dr"] in ("", "None") else int(float(f["dr"]))
            pe = None if f["p_err"] in ("", "None") else float(f["p_err"])
            ag = None if f["agree"] in ("", "None") else int(float(f["agree"]))
            bridge = dr is None or dr < 1 or dr > 2
            edges.append(dict(a=idx[(z, th, i)], b=idx[(z, th, i + 1)], type="radial",
                              d=1 if bridge else dr, p_err=0.5 if pe is None else pe, bridge=int(bridge),
                              agree=-1 if ag is None else ag, kept=int(f["kept"]), machine_dr=-9 if dr is None else dr))
    # radii per ray, for matching
    by_ray = defaultdict(list)
    for n_id, n in enumerate(nodes):
        by_ray[(n["z"], n["theta"])].append((n["r"], n_id))
    for k in by_ray:
        by_ray[k].sort()

    def nearest_node(z, th, r, tol=2.5):
        lst = by_ray.get((float(z), float(th)))
        if not lst:
            return None
        rr = np.array([x[0] for x in lst])
        j = int(np.argmin(np.abs(rr - r)))
        return lst[j][1] if abs(rr[j] - r) <= tol else None

    # vertical edges from the resolved blocks
    seen = {}
    for f in glob.glob(os.path.join(run, "crops", "*.pkl")):
        with open(f, "rb") as fh:
            c, res = pickle.load(fh)
        if not res:
            continue
        zs = sorted(res)
        for z1, z2 in zip(zs[:-1], zs[1:]):
            c1 = [x for x in res[z1]["cr"] if "w" in x]
            c2 = [x for x in res[z2]["cr"] if "w" in x]
            if not c1 or not c2:
                continue
            t2 = np.array([x["t"] for x in c2])
            tc = (res[z1]["tc"] + res[z2]["tc"]) / 2
            for x in c1:
                j = int(np.argmin(np.abs(t2 - x["t"])))
                y = c2[j]
                dt = abs(y["t"] - x["t"])
                if dt > 9:
                    continue
                a = nearest_node(z1, c["theta"], x["t"])
                b = nearest_node(z2, c["theta"], y["t"])
                if a is None or b is None:
                    continue
                dw = y["w"] - x["w"]
                cen = abs((x["t"] + y["t"]) / 2 - tc)
                key = (a, b)
                if key not in seen or cen < seen[key]["cen"]:
                    seen[key] = dict(a=a, b=b, type="vertical", d=int(round(dw)), dfrac=float(abs(dw - round(dw))),
                                     res=float(max(x.get("res", 0), y.get("res", 0))), dt=float(dt), cen=float(cen))
    edges += list(seen.values())
    # angular edges by radius
    zs_all = sorted({n["z"] for n in nodes})
    thetas = sorted({n["theta"] for n in nodes})
    for z in zs_all:
        for i, th in enumerate(thetas):
            th2 = thetas[(i + 1) % len(thetas)]
            if (th2 - th) % 360 != DTHETA:
                continue
            A, B = by_ray.get((z, th)), by_ray.get((z, th2))
            if not A or not B:
                continue
            rb = np.array([x[0] for x in B])
            gap = np.median(np.diff(rb)) if len(rb) > 2 else 18.0
            for r, a in A:
                o = np.argsort(np.abs(rb - r))
                j = o[0]
                g1 = abs(rb[j] - r)
                g2 = abs(rb[o[1]] - r) if len(o) > 1 else 1e9
                if g1 > gap:
                    continue
                edges.append(dict(a=a, b=B[j][1], type="angular", d=0, crosses_cut=int(th2 < th),
                                  g1=float(g1 / gap), margin=float((g2 - g1) / gap)))
    return nodes, edges


def attach_truth(nodes, edges, crossings, sense=()):
    """Reference k per node (machine cut convention at theta = 0) and true d per edge.

    crossings: {(z, theta): [(r, k), ...] sorted by r} (see `spancheck.reference`); sense: per-row signs of the
    spiral's turning direction (empty -> +1). Mutates `edges` (d_true; d of cut-crossing angular edges) and returns
    (kv, dist, cut_sign)."""
    zs = sorted({n["z"] for n in nodes})
    ths = sorted({n["theta"] for n in nodes})
    # the reference is already in the machine's convention (the winding rises when crossing theta = 0); the turning
    # direction gives the displacement of angular edges crossing 345 -> 0 deg: +1 if the advance is in increasing theta
    direction = 1 if np.mean(list(sense) or [1]) > 0 else -1
    cut_sign = {z: direction for z in zs}
    delta = {(z, t): 0 for z in zs for t in ths}
    kv = np.full(len(nodes), -999, int)
    dist = np.full(len(nodes), np.nan)
    for i, n in enumerate(nodes):
        L = crossings.get((n["z"], n["theta"]), [])
        if not L:
            continue
        rr = np.array([r for r, _ in L])
        j = int(np.argmin(np.abs(rr - n["r"])))
        dist[i] = abs(rr[j] - n["r"])
        if dist[i] <= TOL:
            kv[i] = L[j][1] + delta[(n["z"], n["theta"])]
    for e in edges:
        ka, kb = kv[e["a"]], kv[e["b"]]
        e["d_true"] = int(kb - ka) if ka > -999 and kb > -999 else None
        if e["type"] == "angular" and e["crosses_cut"]:
            e["d"] = int(cut_sign.get(nodes[e["a"]]["z"], 1))
    return kv, dist, cut_sign


def summarize(nodes, edges, kv, dist):
    """Summary of graph errors against the truth (needs attach_truth)."""
    out = dict(nodes=len(nodes), nodes_with_truth=int((kv > -999).sum()), median_dist=float(np.nanmedian(dist)))
    for t in ("radial", "vertical", "angular"):
        E = [e for e in edges if e["type"] == t and e["d_true"] is not None]
        if E:
            err = np.array([e["d"] != e["d_true"] for e in E])
            out[t] = dict(n=len([e for e in edges if e["type"] == t]), with_truth=len(E), frac_error=float(err.mean()))
            if t == "radial":
                dt = np.array([e["d_true"] for e in E])
                dm = np.array([e["d"] for e in E])
                out[t]["undercount"] = float((dm < dt).mean())
                out[t]["overcount"] = float((dm > dt).mean())
                k = np.array([e["kept"] for e in E]).astype(bool)
                out[t]["precision_kept_steps"] = float((dm[k] == dt[k]).mean()) if k.any() else None
                out[t]["frac_kept"] = float(k.mean())
    return out


def make_graph(run, crossings=None, sense=()):
    """Build the graph of a run directory; with `crossings` (reference), attach truth and the truth summary."""
    nodes, edges = build_graph(run)
    if crossings is None:
        return dict(nodes=nodes, edges=edges, summary=dict(nodes=len(nodes)))
    kv, dist, cs = attach_truth(nodes, edges, crossings, sense)
    for i, n in enumerate(nodes):
        n["k_true"] = int(kv[i])
        n["dist_ref"] = None if np.isnan(dist[i]) else float(dist[i])
    s = summarize(nodes, edges, kv, dist)
    s["cut_sign"] = {str(k): v for k, v in cs.items()}
    return dict(nodes=nodes, edges=edges, summary=s)


def has_truth(G):
    """True if the graph carries reference truth on its radial edges."""
    return any(e.get("d_true") is not None for e in G["edges"] if e["type"] == "radial")

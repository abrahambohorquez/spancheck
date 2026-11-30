"""Chains with calibrated risk and verified spans -> relative_windings.json (VC3D / villa spiral fitter format).

The export itself (and the validator) is autowind's own exporter, `autowind.export` from PATS's
vesuvius-spiral-chains repo. autowind is not vendored: it is imported from a local clone whose `tools` folder is given by
the environment variable AUTOWIND_TOOLS or the `--autowind-tools` option.
"""
import copy
import os
import sys
from collections import defaultdict
from datetime import datetime

import numpy as np


def load_autowind(tools=None):
    """Import `autowind.export` from the `tools` folder of a vesuvius-spiral-chains clone."""
    tools = tools or os.environ.get("AUTOWIND_TOOLS")
    if not tools:
        raise SystemExit("autowind not found: set AUTOWIND_TOOLS (or pass --autowind-tools) to the `tools` folder of a "
                         "vesuvius-spiral-chains clone (https://github.com/CanadaApollo6/vesuvius-spiral-chains)")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    from autowind import export as awx  # standard library only
    return awx


def chain_nodes(c, nodes, by_ray):
    """Graph node id of each point of chain c (None if no node within 0.5 voxel in radius)."""
    ns = sorted(by_ray.get((float(c["z"]), float(c["theta"])), []), key=lambda k: nodes[k]["i"])
    r_n = np.array([nodes[k]["r"] for k in ns])
    out = []
    for r in c["r"]:
        j = int(np.argmin(np.abs(r_n - r))) if len(r_n) else -1
        out.append(ns[j] if j >= 0 and abs(r_n[j] - r) < 0.5 else None)
    return out


def nodes_by_ray(nodes):
    by_ray = defaultdict(list)
    for k, nd in enumerate(nodes):
        by_ray[(float(nd["z"]), float(nd["theta"]))].append(k)
    return by_ray


def apply_fixes(chains, nodes, fixes):
    """Replace autowind's value of the steps in `fixes` ({(a, b): value}, graph node ids) and shift the rest of each
    chain accordingly. Returns (new chains, number of steps changed)."""
    by_ray = nodes_by_ray(nodes)
    out, n_fix = [], 0
    for c in chains:
        sel = chain_nodes(c, nodes, by_ray)
        c2 = copy.deepcopy(c)
        wind = list(c2["wind"])
        for k in range(len(sel) - 1):
            key = (sel[k], sel[k + 1])
            if None in key or key not in fixes:
                continue
            delta = fixes[key] - (wind[k + 1] - wind[k])
            if delta:
                for j in range(k + 1, len(wind)):
                    wind[j] += delta
                n_fix += 1
        c2["wind"] = [int(v) for v in wind]
        out.append(c2)
    return out, n_fix


def chains_with_risk(chains, nodes, edges, risk, answers):
    """autowind's values, calibrated risk per step, and spans verified or corrected by the answers.

    Returns (chains, info, verified): info counts unmatched chains and confirmed / disagreeing spans; verified lists
    every answered span with its end points (for the two-point collections of disagreeing spans)."""
    rad = {(e["a"], e["b"]): k for k, e in enumerate(edges) if e["type"] == "radial"}
    by_ray = nodes_by_ray(nodes)
    ans_by_node = defaultdict(list)
    for r in answers:
        ans_by_node[r["a"]].append(r)
    out, unmatched, n_ok, n_bad, verified = [], 0, 0, 0, []
    for c in chains:
        sel = chain_nodes(c, nodes, by_ray)
        c2 = copy.deepcopy(c)
        c2["perr_autowind"] = c.get("perr")
        c2["nodes"] = sel
        if any(s is None for s in sel):
            unmatched += 1
            c2["perr"] = [1.0] * (len(sel) - 1)
            out.append(c2)
            continue
        pe = [float(risk[rad[(u, v)]]) if (u, v) in rad else 1.0 for u, v in zip(sel[:-1], sel[1:])]
        wind = list(c2["wind"])
        pos = {u: k for k, u in enumerate(sel)}
        for u in sel:
            for r in ans_by_node.get(u, []):
                if r["b"] not in pos:
                    continue
                ia, ib = pos[r["a"]], pos[r["b"]]
                if ib <= ia:
                    continue
                total = wind[ib] - wind[ia]
                if total != r["d"]:
                    # which step fails is unknown: cut at the most suspicious one and export the span apart as a
                    # verified two-point constraint (A, B, answered difference)
                    j = ia + int(np.argmax(pe[ia:ib]))
                    pe[j] = 1.0
                    n_bad += 1
                else:
                    for k in range(ia, ib):
                        pe[k] = 0.0
                    n_ok += 1
                verified.append(dict(a=r["a"], b=r["b"], d=r["d"], pa=c["pts"][ia], pb=c["pts"][ib], z=c["z"],
                                     theta=c["theta"], item=r.get("item"), coincide=total == r["d"]))
        c2["wind"] = [int(v) for v in wind]
        c2["perr"] = pe
        out.append(c2)
    return out, dict(chains_unmatched=unmatched, spans_confirmed=n_ok, spans_disagreed=n_bad), verified


def build_doc(awx, chains, meta, variant, n_answers, cut, table_name, verified, coverage=None):
    """relative_windings document: chains cut at steps with risk >= cut, plus one two-point collection per verified
    span whose answer disagrees with autowind's sum (p = [x, y, z] in the mask frame)."""
    info = dict(variant=variant, answers=n_answers, cut=cut, table=table_name,
                generated=datetime.now().isoformat(timespec="seconds"))
    if coverage is not None:
        info["coverage_target"] = coverage
    doc = awx.chains_to_doc(chains, dict(meta, spancheck=info), split_perr=cut, risk_perr=cut)
    for v in verified:
        if v["coincide"]:
            continue
        cid = str(len(doc["collections"]) + 1)
        pid0 = 1 + sum(len(c_["points"]) for c_ in doc["collections"].values())
        doc["collections"][cid] = {
            "uuid": str(awx.uuidlib.uuid5(awx.NS, f"spancheck|{v['item']}")), "name": f"verified_span_{v['item']}",
            "metadata": {"winding_is_absolute": False}, "color": [0.2, 0.6, 1.0],
            "tags": {"spancheck": "human_verified_span", "z": f"{v['z']:g}", "theta_deg": f"{v['theta']:g}"},
            "points": {str(pid0): {"p": [round(v["pa"][2], 2), round(v["pa"][1], 2), round(v["pa"][0], 2)],
                                   "wind_a": 0, "creation_time": pid0},
                       str(pid0 + 1): {"p": [round(v["pb"][2], 2), round(v["pb"][1], 2), round(v["pb"][0], 2)],
                                       "wind_a": int(v["d"]), "creation_time": pid0 + 1}}}
    return doc

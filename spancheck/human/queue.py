"""Question queue for the blind viewer: spans of TRAMO steps and single steps, stratified by calibrated risk.

Spans ("how many sheets lie between A and B?", A and B on the same ray, TRAMO radial steps apart) and single steps are
drawn in two risk strata (low and high). If the person disagrees with autowind much more in the high stratum, the risk
transfers to the scroll; and every answer is also a verified constraint for the export.

Outputs (in --out): queue.json (for the viewer) and map.json (links each item to its ray and nodes; it carries
autowind's answer, so do not open it before the session).
"""
import json
import os
import random

import numpy as np

from ..graph import load_graph
from ..risk import TYPES, apply_table, load_table, score

TRAMO, L_MAX, SEED = 8, 280.0, 20261125
COUNTS = dict(span_low=15, span_high=15, step_low=10, step_high=10)


def ray_geometry(run):
    """{(z, theta): (origin, direction)} in (y, x) from the run's chains.json: point = origin + r * direction."""
    with open(os.path.join(run, "chains.json"), encoding="utf-8") as f:
        chains = json.load(f)
    geo = {}
    for c in chains:
        q = np.array(c["pts"], float)
        r = np.array(c["r"], float)
        d = (q[-1, 1:] - q[0, 1:]) / (r[-1] - r[0])
        geo[(float(c["z"]), float(c["theta"]))] = (q[0, 1:] - r[0] * d, d)
    return geo


def build_queue(graph_path, run, table_path, out, scroll, frame, tutorial=None, tutorial_scroll=None,
                span=TRAMO, l_max=L_MAX, seed=SEED, counts=None, samples=30):
    """Write queue.json and map.json in `out`; returns (n_items, risk quantiles of spans)."""
    counts = dict(COUNTS, **(counts or {}))
    G = load_graph(graph_path)
    nodes = G["nodes"]
    A = [e for e in G["edges"] if e["type"] in TYPES]
    p = apply_table(load_table(table_path), score(A, len(nodes), samples=samples))
    geo = ray_geometry(run)

    def zyx(i):
        o, d = geo[(nodes[i]["z"], nodes[i]["theta"])]
        y, x = o + nodes[i]["r"] * d
        return [float(nodes[i]["z"]), float(y), float(x)]

    rad = [(k, e) for k, e in enumerate(A) if e["type"] == "radial"]
    nxt = {e["a"]: (k, e) for k, e in rad}
    spans, steps = [], []
    for a in range(len(nodes)):
        if (nodes[a]["z"], nodes[a]["theta"]) not in geo:
            continue
        path, cur = [], a
        for _ in range(span):
            if cur not in nxt:
                break
            path.append(nxt[cur])
            cur = nxt[cur][1]["b"]
        if len(path) == span and nodes[cur]["r"] - nodes[a]["r"] <= l_max:
            risk = 1 - np.prod([1 - p[k] for k, _ in path])          # P(at least one wrong step)
            spans.append(dict(kind="span", a=a, b=cur, risk=float(risk),
                              machine_n=int(sum(e["d"] for _, e in path) - 1)))
    for k, e in rad:
        if (nodes[e["a"]]["z"], nodes[e["a"]]["theta"]) in geo:
            steps.append(dict(kind="step", a=e["a"], b=e["b"], risk=float(p[k]), machine_n=int(e["d"] - 1)))
    rt = np.array([t["risk"] for t in spans])
    q1, q2 = np.quantile(rt, [0.1, 0.9])     # extremes: with high risks the terciles barely separate
    groups = dict(span_low=[t for t in spans if t["risk"] <= q1], span_high=[t for t in spans if t["risk"] >= q2],
                  step_low=[t for t in steps if t["risk"] < 0.1], step_high=[t for t in steps if t["risk"] >= 0.3])
    rng = random.Random(seed)
    used, queue = set(), []
    for g, n in counts.items():
        pool = groups[g][:]
        rng.shuffle(pool)
        sel = []
        for x in pool:
            ray = (nodes[x["a"]]["z"], nodes[x["a"]]["theta"])
            if ray in used:
                continue
            used.add(ray)
            sel.append(dict(x, stratum=g))
            if len(sel) == n:
                break
        queue += sel
        print(g, len(sel), "of", len(groups[g]))
    items, mapping = [], {}
    for i, x in enumerate(queue):
        iid = f"q{i:03d}_{scroll}_{x['kind']}"
        na, nb = nodes[x["a"]], nodes[x["b"]]
        items.append(dict(id=iid, kind=x["kind"], A=zyx(x["a"]), B=zyx(x["b"])))
        mapping[iid] = dict(kind=x["kind"], stratum=x["stratum"], z=na["z"], theta=na["theta"], iA=na["i"], iB=nb["i"],
                            machine_n=x["machine_n"], risk=x["risk"], band=scroll)
    doc = dict(scroll=scroll, coords="zyx", frame=frame,
               source="short queue: calibrated-risk strata, low / high")
    if tutorial:
        doc["tutorial"] = tutorial
        doc["tutorial_scroll"] = tutorial_scroll or scroll
    doc["items"] = items
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "queue.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=0)
    with open(os.path.join(out, "map.json"), "w", encoding="utf-8") as f:
        json.dump(dict(items=mapping, span_risk_quantiles=[float(q1), float(q2)]), f, indent=1)
    print(f"{len(items)} items; span risk: low decile <= {q1:.2f}, high >= {q2:.2f}")
    return len(items), (float(q1), float(q2))

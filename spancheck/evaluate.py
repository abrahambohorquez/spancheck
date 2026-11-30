"""Truth-based metrics (optional: only for graphs that carry reference truth).

Step precision, step coverage and pair precision of the exported segments (chains cut at perr >= cut), plus one pair for
each verified span that disagrees with autowind (a separate two-point collection). Pair precision is what the spiral fit
consumes: for every pair of points inside a segment, is the winding difference right?
"""
from .export import chain_nodes, nodes_by_ray


def true_steps(edges):
    """{(a, b): d_true} of the radial edges with truth."""
    return {(e["a"], e["b"]): e["d_true"] for e in edges if e["type"] == "radial" and e.get("d_true") is not None}


def evaluate(awx, chains, nodes, edges, cut, verified=(), kt=None):
    """Step precision, coverage and pair precision of the exported segments (cut at perr >= cut), plus one pair per
    verified span in disagreement (separate two-point collection)."""
    dt = true_steps(edges)
    by_ray = nodes_by_ray(nodes)
    ok = bad = p_ok = p_tot = 0
    for c in chains:
        sel = c.get("nodes") or chain_nodes(c, nodes, by_ray)
        for a0, b0 in awx._segments(c, cut):
            est = []
            for k in range(a0, b0 - 1):
                u, v = sel[k], sel[k + 1]
                if u is None or v is None or (u, v) not in dt:
                    est.append(None)
                    continue
                good = c["wind"][k + 1] - c["wind"][k] == dt[(u, v)]
                est.append(good)
                ok += good
                bad += not good
            for i0 in range(len(est)):                          # pairs of points of the segment
                allgood = True
                for j in range(i0, len(est)):
                    if est[j] is None:
                        break
                    allgood = allgood and est[j]
                    p_tot += 1
                    p_ok += allgood
    for v in verified:
        if not v["coincide"] and kt is not None and kt[v["a"]] > -999 and kt[v["b"]] > -999:
            p_tot += 1
            p_ok += v["d"] == kt[v["b"]] - kt[v["a"]]
    return dict(step_precision=ok / max(ok + bad, 1), coverage=(ok + bad) / max(len(dt), 1),
                pair_precision=float(p_ok / max(p_tot, 1)), pairs_correct=int(p_ok), pairs_wrong=int(p_tot - p_ok))


def cut_for_coverage(awx, chains, nodes, edges, coverage, key="perr"):
    """Risk threshold with which the given variant reaches (about) the requested step coverage, measured against the
    truth (bisection). Used to compare autowind's own p_err at the coverage of the graph variant."""
    vals = sorted(p for c in chains for p in (c.get(key) or []))
    if not vals:
        return 1.01
    lo, hi = 0.0, 1.01
    for _ in range(30):
        mid = (lo + hi) / 2
        cov = evaluate(awx, chains, nodes, edges, mid)["coverage"]
        lo, hi = (mid, hi) if cov < coverage else (lo, mid)
    return hi

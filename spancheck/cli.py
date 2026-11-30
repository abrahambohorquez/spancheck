"""Command line: python -m spancheck <slices|graph|trace|queue|apply|calibrate> ..."""
import argparse
import json
import os
import sys

import numpy as np

from . import __version__


# ---------------------------------------------------------------------------- commands
def cmd_slices(a):
    from .trace import download_slices
    download_slices(a.url, a.out, a.z)


def cmd_graph(a):
    from .graph import make_graph, save_graph
    crossings, sense = None, ()
    if a.reference:
        if not a.ref_data:
            raise SystemExit("--reference needs --ref-data (folder with the scroll's meshes)")
        from .graph import read_steps
        from .reference import Reference
        rays = read_steps(a.run)
        zs = sorted({z for z, _ in rays})
        ths = sorted({t for _, t in rays})
        ref = Reference(a.reference, a.ref_data, cache_dir=a.ref_cache, umbilicus=a.umbilicus)
        crossings = ref.crossings(zs, ths)
        sense = ref.sense
    G = make_graph(a.run, crossings, sense)
    save_graph(G, a.out)
    print(json.dumps(G["summary"], indent=1))


def cmd_trace(a):
    from .graph import load_graph, save_graph
    from .trace import load_umbilicus, trace_graph
    G = load_graph(a.graph)
    G = trace_graph(G, a.slices, load_umbilicus(a.umbilicus), sense=a.sense)
    save_graph(G, a.out)
    print(json.dumps(G["summary"]["angular_mask"], indent=1))


def cmd_queue(a):
    from .human.queue import build_queue
    build_queue(a.graph, a.run, a.table, a.out, a.scroll, a.frame, tutorial=a.tutorial,
                tutorial_scroll=a.tutorial_scroll, span=a.span, l_max=a.l_max, seed=a.seed,
                counts=dict(span_low=a.n_span_low, span_high=a.n_span_high, step_low=a.n_step_low,
                            step_high=a.n_step_high), samples=a.samples)


def cmd_calibrate(a):
    from .risk import apply_table, calibrate
    table, xs, ys = calibrate(a.graphs, samples=a.samples)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(table, f, indent=1)
    p = apply_table(table, xs)
    # check: observed error by calibrated-probability band
    for lo, hi in ((0, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 1.01)):
        m = (p >= lo) & (p < hi)
        if m.any():
            print(f"  calibrated p in [{lo}, {hi}): {m.sum()} steps, observed error {100 * ys[m].mean():.1f} %")
    print(f"{len(table['threshold'])} steps -> {a.out}")


def coverage_cut(chains, coverage):
    """Risk threshold that keeps about `coverage` of the radial steps (those with perr < cut), by quantile of the
    per-step risk. Among the observed risk values (and 1.01 = keep all) takes the one whose kept fraction is closest
    to the target (ties: the lower cut)."""
    vals = np.array([p for c in chains for p in (c.get("perr") or [])], float)
    if not len(vals):
        return 1.01
    cands = np.unique(np.r_[vals, 1.01])
    kept = np.array([(vals < t).mean() for t in cands])
    return float(cands[int(np.argmin(np.abs(kept - coverage)))])


def cmd_apply(a):
    from .evaluate import cut_for_coverage, evaluate
    from .export import apply_fixes, build_doc, chains_with_risk, load_autowind
    from .graph import has_truth, load_graph
    from .risk import TYPES, apply_table, load_table, score, stable_fixes
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    awx = load_autowind(a.autowind_tools)
    os.makedirs(a.out, exist_ok=True)
    G = load_graph(a.graph)
    nodes = G["nodes"]
    edges = [e for e in G["edges"] if e["type"] in TYPES]
    chains, meta = awx.load_run(a.run)
    chains_autowind = chains            # untouched, for the autowind baselines
    n_fixed = 0
    if a.fix_stable:                    # take the graph value where it is fully stable and contradicts autowind
        chains, n_fixed = apply_fixes(chains, nodes, stable_fixes(edges, len(nodes), samples=a.samples))
        print(f"fixed {n_fixed} steps where the graph solution is stable and contradicts autowind")
    table = load_table(a.table)
    table_name = os.path.basename(a.table) if a.table else "paris4_v1.json"
    truth = (not a.no_eval) and has_truth(G)
    cut_arg = a.cut if a.cut is not None else 0.2
    answers = []
    if a.answers:                       # experimental: human span checks
        from .human.answers import ledger, node_index, read_answers
        idx = node_index(nodes)
        if not a.map:
            raise SystemExit("--answers needs --map (the queue's map.json)")
        with open(a.map, encoding="utf-8") as f:
            mp = json.load(f)
        answers = read_answers(a.answers, mp.get("items", mp), a.band, idx)
        with open(os.path.join(a.out, "ledger.json"), "w", encoding="utf-8") as f:
            json.dump(ledger(a.answers), f, indent=1)
    variants = {"graph": []}
    if answers:
        variants["graph+human"] = answers
        if truth:
            kt = np.array([x["k_true"] for x in nodes])
            variants["graph+reference"] = [dict(r, d=int(kt[r["b"]] - kt[r["a"]])) for r in answers
                                           if kt[r["a"]] > -999 and kt[r["b"]] > -999]
    res, cad, ver, cuts = {}, {}, {}, {}
    kt = np.array([x["k_true"] for x in nodes]) if truth else None
    for name, rs in variants.items():
        risk = apply_table(table, score(edges, len(nodes), extra=rs, samples=a.samples))
        cad[name], info, ver[name] = chains_with_risk(chains, nodes, edges, risk, rs)
        cuts[name] = coverage_cut(cad[name], a.coverage) if a.coverage is not None else cut_arg
        if truth:
            res[name] = dict(evaluate(awx, cad[name], nodes, edges, cuts[name], ver[name], kt), answers=len(rs), **info)
    if truth:   # autowind cut by its own p_err, at the same coverage as the graph variant
        cov = res["graph"]["coverage"]
        t_aw = cut_for_coverage(awx, chains_autowind, nodes, edges, cov)
        res["autowind (same coverage)"] = dict(evaluate(awx, chains_autowind, nodes, edges, t_aw), cut_p_err=t_aw)
        res["autowind (p_err>=0.5)"] = evaluate(awx, chains_autowind, nodes, edges, 0.5)
    name = "graph+human" if "graph+human" in cad else "graph"
    cut = cuts[name]
    doc = build_doc(awx, cad[name], meta, name, len(answers), cut, table_name, ver[name], coverage=a.coverage)
    chk = awx.check_doc(doc, "relative", "relative_windings.json")
    with open(os.path.join(a.out, "relative_windings.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f)
    summary = dict(variant_exported=name, cut=cut, collections=len(doc["collections"]), check=chk, evaluation=res,
                   fixed_stable_steps=n_fixed)
    if a.coverage is not None:
        summary["coverage_target"] = a.coverage
        steps = [p for c in cad[name] for p in c["perr"]]
        summary["coverage_achieved"] = float(np.mean([p < cut for p in steps])) if steps else None
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(f"exported ({name}): {len(doc['collections'])} collections; validator ok={chk.get('ok')} "
          f"errors={len(chk.get('errors', []))} warnings={len(chk.get('warnings', []))}"
          + (f"; cut={cut:.4f} (coverage target {a.coverage})" if a.coverage is not None else ""))
    for k, v in res.items():
        print(f"  {k:28s} pairs {100 * v['pair_precision']:5.1f} % ({v['pairs_correct']} right, "
              f"{v['pairs_wrong']} wrong)  step {100 * v['step_precision']:.1f} %  coverage {100 * v['coverage']:.1f} %"
              + (f"  [spans: {v['spans_confirmed']} agree, {v['spans_disagreed']} disagree]"
                 if v.get("answers") else ""))


# ---------------------------------------------------------------------------- parser
def build_parser():
    ap = argparse.ArgumentParser(prog="spancheck", description="Risk-scored autowind chains, human span verification "
                                 "and relative-winding export.")
    ap.add_argument("--version", action="version", version=f"spancheck {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("slices", help="download full z-slices of a surface-mask zarr (anonymous S3 read)")
    p.add_argument("--url", default=None, help="mask zarr URL (default: the PHercParis4 m7 L2 mask)")
    p.add_argument("--out", default=".", help="output folder for corte_z<z>.npy files")
    p.add_argument("z", type=int, nargs="+", help="slice z indices (mask frame)")
    p.set_defaults(func=cmd_slices)

    p = sub.add_parser("graph", help="build the winding graph of an autowind run (optionally with reference truth)")
    p.add_argument("--run", required=True, help="autowind output folder (steps.csv, crops/*.pkl)")
    p.add_argument("--out", required=True, help="graph json to write")
    p.add_argument("--reference", choices=["PHercParis4", "PHerc1545"],
                   help="attach truth from this scroll's reference meshes (optional)")
    p.add_argument("--ref-data", help="folder with the reference meshes of the scroll (needed with --reference)")
    p.add_argument("--ref-cache", help="cache folder for reference crossings (default: no cache)")
    p.add_argument("--umbilicus", help="umbilicus json for the reference (default: scroll's standard location)")
    p.set_defaults(func=cmd_graph)

    p = sub.add_parser("trace", help="add angular edges traced on the mask z-slices")
    p.add_argument("--graph", required=True, help="graph json from `graph`")
    p.add_argument("--slices", required=True, help="folder with the corte_z<z>.npy slices (see `slices`)")
    p.add_argument("--umbilicus", required=True, help="umbilicus json (control_points) in the mask frame")
    p.add_argument("--out", required=True, help="graph json to write")
    p.add_argument("--sense", type=int, choices=[-1, 1], default=None,
                   help="turning direction for cut-crossing edges (default: from the graph's truth, else +1)")
    p.set_defaults(func=cmd_trace)

    p = sub.add_parser("queue", help="(experimental, human span checks) question queue for the viewer, stratified by calibrated risk")
    p.add_argument("--graph", required=True, help="graph json (with traced edges)")
    p.add_argument("--run", required=True, help="autowind output folder (chains.json)")
    p.add_argument("--out", required=True, help="output folder (queue.json, map.json)")
    p.add_argument("--table", default=None, help="calibration table json (default: shipped paris4_v1)")
    p.add_argument("--scroll", required=True, help="scroll key known to the viewer, e.g. p1545 or paris4")
    p.add_argument("--frame", required=True, help="text describing the coordinate frame of the queue points")
    p.add_argument("--tutorial", default=None, help="tutorial json (path relative to the viewer's work dir)")
    p.add_argument("--tutorial-scroll", default=None, help="scroll key of the tutorial (default: --scroll)")
    p.add_argument("--span", type=int, default=8, help="steps per span (default 8)")
    p.add_argument("--l-max", type=float, default=280.0, help="maximum span length in voxels (default 280)")
    p.add_argument("--seed", type=int, default=20261125)
    p.add_argument("--n-span-low", type=int, default=15)
    p.add_argument("--n-span-high", type=int, default=15)
    p.add_argument("--n-step-low", type=int, default=10)
    p.add_argument("--n-step-high", type=int, default=10)
    p.add_argument("--samples", type=int, default=30, help="perturb-and-MAP samples (default 30)")
    p.set_defaults(func=cmd_queue)

    p = sub.add_parser("apply", help="risk per step -> chains cut at risky steps -> relative_windings.json (optionally with human answers)")
    p.add_argument("--graph", required=True, help="graph json (with traced edges)")
    p.add_argument("--run", required=True, help="autowind output folder (chains.json)")
    p.add_argument("--out", required=True, help="output folder")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--cut", type=float, default=None,
                   help="error probability from which chains are cut (default 0.2)")
    g.add_argument("--coverage", type=float, default=None,
                   help="instead of --cut: choose the risk threshold that keeps about this fraction of the steps "
                        "(quantile of the per-step risk)")
    p.add_argument("--table", default=None, help="calibration table json (default: shipped paris4_v1)")
    p.add_argument("--samples", type=int, default=30, help="perturb-and-MAP samples (default 30)")
    p.add_argument("--fix-stable", action="store_true",
                   help="replace autowind's value by the graph's where the graph is stable under all samples and "
                        "disagrees (few steps; off by default)")
    h = p.add_argument_group("experimental: human span checks (optional)")
    h.add_argument("--answers", help="viewer log (jsonl)")
    h.add_argument("--map", help="queue map.json (items: {id: {z, theta, iA, iB, band?}})")
    h.add_argument("--band", help="only the items of this band")
    p.add_argument("--no-eval", action="store_true", help="do not compare with the graph's reference truth")
    p.add_argument("--autowind-tools", help="`tools` folder of a vesuvius-spiral-chains clone (or env AUTOWIND_TOOLS)")
    p.set_defaults(func=cmd_apply)

    p = sub.add_parser("calibrate", help="isotonic calibration table from graphs with truth")
    p.add_argument("graphs", nargs="+", help="graph json files with truth")
    p.add_argument("--out", required=True, help="calibration table json to write")
    p.add_argument("--samples", type=int, default=30)
    p.set_defaults(func=cmd_calibrate)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.command == "slices" and a.url is None:
        from .trace import DEFAULT_MASK_URL
        a.url = DEFAULT_MASK_URL
    a.func(a)


if __name__ == "__main__":
    main()

"""Equivalence check: runs the original research pipeline (Spanish scripts) and the spancheck package on the same inputs
and asserts identical outputs. Needs the original sources, so it is a development tool, not part of the package.

    python -I tools/check_equivalence.py --orig-dir <experimento/p1prima> --pilot-dir <piloto> --scratch <dir> \
        --autowind-tools <pats/tools> --python <python> \
        --graph-p4 grafo_z8448_m.json --run-p4 <autowind run> --answers resp.jsonl --map claves_piloto.json \
        --band z8448 --graph-1545 grafo_p1545_m.json --run-1545 <run> --slices-1545 <dir> \
        --ref-data-1545 <datos/PHerc1545> --umbilicus-1545 <umbilicus json>
Checks (each prints OK or the differences; the exit code is nonzero if anything differs):
  1. apply, Paris 4 band with synthetic answers, truth evaluation: relative_windings.json, summary, ledger.
  2. apply, PHerc1545 without evaluation: relative_windings.json, summary.
  3. graph + trace rebuilt for PHerc1545 (with reference truth): nodes and edges vs the original graph.
  4. risk score of the package vs the original `calibrar.puntaje`, and isotonic fit, on the Paris 4 graph.
  5. question queue vs the original `preparar_cola_p1545.py` (run from a scratch copy so nothing is written to originals).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

SUMMARY_KEYS = dict(variante_exportada="variant_exported", corte="cut", colecciones="collections",
                    evaluacion="evaluation", precision_paso="step_precision", cobertura="coverage",
                    precision_pares="pair_precision", pares_correctos="pairs_correct", pares_errados="pairs_wrong",
                    respuestas="answers", cadenas_sin_emparejar="chains_unmatched",
                    tramos_confirmados="spans_confirmed", tramos_en_desacuerdo="spans_disagreed",
                    corte_p_err="cut_p_err")
NAMES = {"grafo": "graph", "grafo+humano": "graph+human", "grafo+referencia": "graph+reference",
         "autowind (misma cobertura)": "autowind (same coverage)", "autowind (p_err>=0,5)": "autowind (p_err>=0.5)"}
LEDGER_KEYS = dict(total_segundos="total_seconds", total_horas="total_hours", respuestas="answers",
                   por_tipo_segundos="seconds_by_kind", practica_segundos="practice_seconds", sesiones="sessions",
                   segundos="seconds", inicio="start", fin="end")
FAILS = []


def run(cmd, cwd=None, env=None):
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-3000:])
        raise SystemExit(f"command failed: {cmd}")
    return r.stdout


def translate(o, keymap, skip=("check",), value_names=False):
    if isinstance(o, dict):
        return {(NAMES.get(k, keymap.get(k, k)) if value_names else keymap.get(k, k)):
                (v if k in skip else translate(v, keymap, skip, value_names)) for k, v in o.items()}
    if isinstance(o, list):
        return [translate(v, keymap, skip, value_names) for v in o]
    return o


def diff(a, b, path=""):
    """First differences between two json-like objects (exact equality)."""
    out = []
    if type(a) != type(b) and not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        return [f"{path}: type {type(a).__name__} vs {type(b).__name__}"]
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'orig' if k in a else 'package'}")
            else:
                out += diff(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} vs {len(b)}"]
        for i, (x, y) in enumerate(zip(a, b)):
            out += diff(x, y, f"{path}[{i}]")
    elif a != b:
        out.append(f"{path}: {a!r} vs {b!r}")
    return out[:20]


def report(name, d):
    if d:
        FAILS.append(name)
        print(f"DIFF  {name}")
        for x in d[:10]:
            print("      ", x)
    else:
        print(f"OK    {name}")


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def find_meta(doc):
    """The dict stored under a 'spancheck' key anywhere in the document (parent dict, meta)."""
    stack = [doc]
    while stack:
        o = stack.pop()
        if isinstance(o, dict):
            if isinstance(o.get("spancheck"), dict) and ("variante" in o["spancheck"] or "variant" in o["spancheck"]):
                return o
            stack += list(o.values())
        elif isinstance(o, list):
            stack += o
    return None


def normalize_doc(doc, legacy):
    """Map the legacy spancheck meta block to the package's and drop the volatile fields (timestamp, table name)."""
    holder = find_meta(doc)
    s = holder["spancheck"]
    if legacy:
        s = dict(variant=NAMES.get(s["variante"], s["variante"]), answers=s["respuestas"], cut=s["corte"])
    else:
        s = dict(variant=s["variant"], answers=s["answers"], cut=s["cut"])
    holder["spancheck"] = s
    return doc


def compare_apply(tag, orig_out, pkg_out, check_ledger):
    a, b = load(os.path.join(orig_out, "relative_windings.json")), load(os.path.join(pkg_out, "relative_windings.json"))
    a, b = normalize_doc(a, True), normalize_doc(b, False)
    report(f"{tag}: relative_windings.json (parsed, exact floats)", diff(a, b))
    report(f"{tag}: relative_windings.json (serialized text, key order)", [] if json.dumps(a) == json.dumps(b)
           else ["serialized text differs"])
    sa = translate(load(os.path.join(orig_out, "resumen.json")), SUMMARY_KEYS, value_names=True)
    sb = load(os.path.join(pkg_out, "summary.json"))
    sa["variant_exported"] = NAMES.get(sa["variant_exported"], sa["variant_exported"])
    report(f"{tag}: summary.json (keys translated)", diff(sa, sb))
    if check_ledger:
        la = translate(load(os.path.join(orig_out, "libro_horas.json")), LEDGER_KEYS, skip=())
        lb = load(os.path.join(pkg_out, "ledger.json"))
        la.pop("definicion"), lb.pop("definition")
        report(f"{tag}: ledger (libro_horas.json)", diff(la, lb))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("orig-dir", "pilot-dir", "scratch", "autowind-tools", "python", "graph-p4", "run-p4", "answers", "map",
              "band", "graph-1545", "run-1545", "slices-1545", "ref-data-1545", "umbilicus-1545"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    py, S = a.python, a.scratch
    os.makedirs(S, exist_ok=True)
    env = dict(os.environ, AUTOWIND_TOOLS=a.autowind_tools)
    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    orig = a.orig_dir
    PKG = [py, "-E", "-s", "-m", "spancheck"]   # -I would drop the working directory (the package root) from sys.path
    # 1. apply, Paris 4 band
    o1, p1 = os.path.join(S, "orig_z8448"), os.path.join(S, "pkg_z8448")
    run([py, "-I", "aplicar.py", "--grafo", a.graph_p4, "--run", a.run_p4, "--out", o1, "--respuestas", a.answers,
         "--mapa", a.map, "--franja", a.band, "--corte", "0.2"], cwd=orig, env=env)
    run(PKG + ["apply", "--graph", a.graph_p4, "--run", a.run_p4, "--out", p1, "--answers", a.answers, "--map", a.map,
               "--band", a.band, "--cut", "0.2"], cwd=pkg_root, env=env)
    compare_apply("apply Paris 4 (answers, truth eval)", o1, p1, True)
    # 2. apply, 1545 without evaluation
    o2, p2 = os.path.join(S, "orig_p1545"), os.path.join(S, "pkg_p1545")
    run([py, "-I", "aplicar.py", "--grafo", a.graph_1545, "--run", a.run_1545, "--out", o2, "--sin-evaluar",
         "--corte", "0.2"], cwd=orig, env=env)
    run(PKG + ["apply", "--graph", a.graph_1545, "--run", a.run_1545, "--out", p2, "--no-eval", "--cut", "0.2"],
        cwd=pkg_root, env=env)
    compare_apply("apply PHerc1545 (no eval)", o2, p2, False)
    # 3. graph + trace rebuilt, PHerc1545. The reference is recomputed from the meshes into an empty scratch cache
    #    (the original cached graph was built from a fresh computation); a second `graph` call then reads that cache.
    cache = os.path.join(S, "fresh_ref_cache")
    shutil.rmtree(cache, ignore_errors=True)
    g1 = os.path.join(S, "pkg_p1545_graph.json")
    g1b = os.path.join(S, "pkg_p1545_graph_cached.json")
    g2 = os.path.join(S, "pkg_p1545_graph_m.json")
    gcmd = PKG + ["graph", "--run", a.run_1545, "--reference", "PHerc1545", "--ref-data", a.ref_data_1545,
                  "--umbilicus", a.umbilicus_1545, "--ref-cache", cache]
    run(gcmd + ["--out", g1], cwd=pkg_root, env=env)
    run(gcmd + ["--out", g1b], cwd=pkg_root, env=env)
    run(PKG + ["trace", "--graph", g1, "--slices", a.slices_1545, "--umbilicus", a.umbilicus_1545, "--out", g2],
        cwd=pkg_root, env=env)
    sys.path.insert(0, pkg_root)
    from spancheck.graph import load_graph
    ref_g = load_graph(a.graph_1545)
    new_g = load_graph(g2)
    report("graph PHerc1545: nodes (incl. k_true, dist_ref)", diff(ref_g["nodes"], new_g["nodes"]))
    report("graph PHerc1545: edges (a, b, d, d_true, features; order and types)", diff(ref_g["edges"], new_g["edges"]))
    report("graph PHerc1545: summary", diff(ref_g["summary"], new_g["summary"]))
    orig_nm = load_graph(os.path.join(orig, "resultados", "grafo_p1545.json"))
    report("graph PHerc1545 before tracing vs original grafo_p1545.json",
           diff(orig_nm["nodes"], load_graph(g1)["nodes"]) + diff(orig_nm["edges"], load_graph(g1)["edges"])
           + diff(orig_nm["summary"], load_graph(g1)["summary"]))
    report("graph PHerc1545: cached-reference rebuild equals fresh", diff(load_graph(g1), load_graph(g1b)))
    # 4. risk score and isotonic fit vs the original modules (in a subprocess: original modules import `sincronizar`)
    code = r"""
import json, sys, numpy as np
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
import calibrar as oc
import spancheck.risk as nr
from spancheck.graph import load_graph
Go = json.load(open(sys.argv[3])); Gn = load_graph(sys.argv[3])
Ao = [e for e in Go['aristas'] if e['tipo'] in oc.TIPOS]; An = [e for e in Gn['edges'] if e['type'] in nr.TYPES]
so = oc.puntaje(Ao, len(Go['nodos'])); sn = nr.score(An, len(Gn['nodes']))
print('score_equal', bool(np.array_equal(so, sn)), 'n', len(so), 'maxdiff', float(np.abs(so - sn).max()))
y = np.array([int(e['d'] != e['d_true']) if e['d_true'] is not None else 0 for e in Ao])
uo, vo = oc.isotonica(so, y); un, vn = nr.isotonic(sn, y)
print('iso_equal', bool(np.array_equal(uo, un) and np.array_equal(vo, vn)), len(uo))
t = json.load(open(sys.argv[4])); tn = nr.load_table(None)
print('table_equal', t['umbral'] == tn['threshold'] and t['p_error'] == tn['p_error'])
po = oc.aplicar_tabla(t, so); pn = nr.apply_table(tn, sn)
print('calibrated_equal', bool(np.array_equal(po, pn)))
"""
    out = run([py, "-I", "-c", code, orig, pkg_root, a.graph_p4, os.path.join(orig, "resultados",
              "calibracion_riesgo.json")], cwd=S, env=env)
    print(out.strip())
    for k in ("score_equal True", "iso_equal True", "table_equal True", "calibrated_equal True"):
        report(f"risk: {k.split()[0]}", [] if k in out else [f"expected '{k}'"])
    # 5. queue vs the original preparar_cola_p1545.py, run from a scratch copy with paths pointed at scratch
    qd = os.path.join(S, "queue_orig")
    os.makedirs(qd, exist_ok=True)
    src = open(os.path.join(a.pilot_dir, "preparar_cola_p1545.py"), encoding="utf-8").read()
    src = src.replace("AQUI = os.path.dirname(os.path.abspath(__file__))", f"AQUI = {qd!r}")
    src = src.replace('P1 = os.path.join(AQUI, "..", "experimento", "p1prima")', f"P1 = {orig!r}")
    src = re.sub(r'RUN = r"[^"]*"', f"RUN = {a.run_1545!r}", src)
    open(os.path.join(qd, "preparar_cola_orig.py"), "w", encoding="utf-8").write(src)
    run([py, "-I", os.path.join(qd, "preparar_cola_orig.py")], cwd=qd, env=env)
    qp = os.path.join(S, "queue_pkg")
    run(PKG + ["queue", "--graph", a.graph_1545, "--run", a.run_1545, "--out", qp, "--scroll", "p1545", "--frame",
               "PHerc1545 L0 of 20250821151648 (9.362 um), autowind mask frame", "--tutorial", "tutorial_paris4.json",
               "--tutorial-scroll", "paris4"], cwd=pkg_root, env=env)
    qo, qn = load(os.path.join(qd, "cola_p1545.json")), load(os.path.join(qp, "queue.json"))
    qo.pop("source"), qn.pop("source")
    report("queue: queue.json items, scroll, coords, frame, tutorial", diff(qo, qn))
    mo, mn = load(os.path.join(qd, "mapa_p1545.json")), load(os.path.join(qp, "map.json"))
    kmap = dict(estrato="stratum", n_maquina="machine_n", riesgo="risk", franja="band")
    nm = {"tramo_bajo": "span_low", "tramo_alto": "span_high", "paso_bajo": "step_low", "paso_alto": "step_high"}
    mo2 = {"items": {k: {kmap.get(f, f): (nm.get(v, v) if f == "estrato" else v) for f, v in d.items()}
                     for k, d in mo["items"].items()}, "span_risk_quantiles": mo["cuantiles_riesgo_tramo"]}
    report("queue: map.json (keys translated)", diff(mo2, mn))
    print("\nRESULT:", "ALL IDENTICAL" if not FAILS else f"{len(FAILS)} DIFFERENCES: {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()

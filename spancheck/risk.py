"""Calibrated risk of an autowind step: score p_local x (0.05 + q) -> error probability.

q is the frequency with which the step ends with a nonzero residual under perturb-and-MAP on the winding graph
(radial + vertical + traced angular edges). The score ranks errors well but is not a probability; it is calibrated
with isotonic regression (pool-adjacent-violators) on graphs with truth, and the table is applied to scrolls without
truth. A shipped table (`calibration/paris4_v1.json`) is the default.
"""
import json
from importlib import resources

import numpy as np

from .graph import load_graph
from .solve import L1Flow, base_weights, perturb_map

TYPES = ("radial", "vertical", "angular_mask")
W_RESP = 50.0        # weight of human-answer edges (high, not scored)
SAMPLES = 30
SIGMA = 0.7


def score(A, n, extra=(), samples=SAMPLES, seed=0):
    """Combined score per edge of A (extra: edges from human answers, high weight, not scored)."""
    w, pl = base_weights(A)
    a = np.array([e["a"] for e in A] + [r["a"] for r in extra], int)
    b = np.array([e["b"] for e in A] + [r["b"] for r in extra], int)
    d = np.array([e["d"] for e in A] + [r["d"] for r in extra], int)
    ww = np.r_[w, np.full(len(extra), W_RESP)]
    S = L1Flow(n, a, b, d, ww)
    q, _ = perturb_map(S, ww, samples=samples, sigma=SIGMA, seed=seed)
    return pl * (0.05 + q[:len(A)])


def stable_fixes(A, n, samples=SAMPLES, seed=0):
    """Radial steps where the graph's L1 solution contradicts autowind and is stable under every perturb-and-MAP sample.

    Out of band on PHercParis4 the graph value is right 70-88 % of the time on these steps and autowind's 10-14 %, but
    they are few (tens per band). Returns {(a, b): graph step value}."""
    w, _ = base_weights(A)
    a = np.array([e["a"] for e in A], int)
    b = np.array([e["b"] for e in A], int)
    d = np.array([e["d"] for e in A], int)
    S = L1Flow(n, a, b, d, w)
    x, _ = S.solve()
    _, X = perturb_map(S, w, samples=samples, sigma=SIGMA, seed=seed)
    out = {}
    for k, e in enumerate(A):
        if e["type"] != "radial":
            continue
        dg = int(x[b[k]] - x[a[k]])
        if dg != d[k] and dg >= 0 and np.all((X[:, b[k]] - X[:, a[k]]) == dg):
            out[(int(a[k]), int(b[k]))] = dg
    return out


def isotonic(x, y):
    """PAV: non-decreasing fit of y ordered by x. Returns (x thresholds, values)."""
    o = np.argsort(x, kind="stable")
    xs, ys = x[o], y[o].astype(float)
    blocks = []                       # [sum, count, x_max]
    for xv, yv in zip(xs, ys):
        blocks.append([yv, 1.0, xv])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            s, c, xm = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += c
            blocks[-1][2] = xm
    return np.array([b[2] for b in blocks]), np.array([b[0] / b[1] for b in blocks])


def apply_table(table, s):
    """Calibrated probability for scores s (steps: first threshold >= s)."""
    u, v = np.array(table["threshold"]), np.array(table["p_error"])
    i = np.searchsorted(u, s, side="left")
    return v[np.clip(i, 0, len(v) - 1)]


def load_table(path=None):
    """Calibration table: the given json, or the shipped default (`calibration/paris4_v1.json`).

    Tables written by the original research scripts (keys umbral / fuentes / tasa_error) are accepted."""
    if path is None:
        text = resources.files("spancheck").joinpath("calibration", "paris4_v1.json").read_text(encoding="utf-8")
        t = json.loads(text)
    else:
        with open(path, encoding="utf-8") as f:
            t = json.load(f)
    if "umbral" in t:
        t = dict(definition=t.get("definicion"), sources=t.get("fuentes"), n=t.get("n"),
                 error_rate=t.get("tasa_error"), threshold=t["umbral"], p_error=t["p_error"])
    return t


def calibrate(paths, samples=SAMPLES, seed=0):
    """Isotonic calibration table from graphs with truth. Returns (table, scores, errors) over the radial steps."""
    xs, ys = [], []
    for path in paths:
        G = load_graph(path)
        A = [e for e in G["edges"] if e["type"] in TYPES]
        s = score(A, len(G["nodes"]), samples=samples, seed=seed)
        for e, sc in zip(A, s):
            if e["type"] == "radial" and e.get("d_true") is not None:
                xs.append(sc)
                ys.append(int(e["d"] != e["d_true"]))
        print(path, "done", flush=True)
    if not xs:
        raise SystemExit("no radial edge with truth in the given graphs")
    xs, ys = np.array(xs), np.array(ys)
    u, v = isotonic(xs, ys)
    table = dict(definition="Calibrated (isotonic) error probability of an autowind radial step given the score "
                            "p_err x (0.05 + q_perturb-and-MAP); q with 30 samples, sigma 0.7",
                 sources=[str(p) for p in paths], n=int(len(xs)), error_rate=float(ys.mean()),
                 threshold=[float(t) for t in u], p_error=[float(t) for t in v])
    return table, xs, ys

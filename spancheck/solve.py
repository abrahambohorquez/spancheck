"""L1 winding synchronization on the graph and per-edge ambiguity from perturb-and-MAP.

    min_x  sum_e w_e |x_b - x_a - d_e|          (integer x per node; integer d_e proposed by the machine)

It is the dual of a min-cost flow (Costantini). The incidence matrix is totally unimodular, so the LP with integer d has
integer vertices: solved here through the dual circulation (OR-Tools) with potentials from Bellman-Ford, falling back to
an exact HiGHS LP when the flow solution is degenerate.

Ambiguity measure used by the risk score:
  - p_local: local error probability (radial: autowind's p_err; vertical: non-integrality of the block; angular_mask:
    from traced-path features).
  - pmap: frequency of residual != 0 over perturb-and-MAP samples (log-normal noise on the weights): approximate
    probability that the edge is wrong according to the set of near-optimal solutions.
"""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
from scipy.sparse.csgraph import connected_components


def p_local(e):
    """Local error probability of an edge from its own features (no labels)."""
    if e["type"] == "radial":
        return float(np.clip(e["p_err"], 1e-3, 1 - 1e-3)) if not e.get("bridge") else 0.5
    if e["type"] == "vertical":
        return float(np.clip(0.05 + 2 * e["dfrac"], 1e-3, 0.95))
    if e["type"] == "angular_mask":
        # no labels: gaps jumped, arrival distance to the crossing and path longer than the expected arc
        return float(np.clip(0.05 + 0.10 * e["gaps"] + 0.04 * e["arrival"] + 0.3 * max(0.0, e["excess"] - 1.3)
                             + 0.15 * e["ambiguous"], 0.02, 0.9))
    return float(np.clip(1 - e["margin"], 0.02, 0.98))


def base_weights(edges):
    """(weights, p_local) per edge: w = clip(log((1 - p) / p), 0.05, 6)."""
    p = np.array([p_local(e) for e in edges])
    return np.clip(np.log((1 - p) / p), 0.05, 6.0), p


def solve_lp(n, a, b, d, w):
    """Exact LP (HiGHS dual simplex): integer x (gauge: first node of each component at 0), and residuals."""
    m = len(a)
    G = sp.coo_matrix((np.ones(m), (a, b)), shape=(n, n))
    ncomp, lab = connected_components(G, directed=False)
    # x_b - x_a - s+ + s- = d
    rows = np.r_[np.arange(m), np.arange(m), np.arange(m), np.arange(m)]
    cols = np.r_[b, a, n + np.arange(m), n + m + np.arange(m)]
    vals = np.r_[np.ones(m), -np.ones(m), -np.ones(m), np.ones(m)]
    A = sp.csr_matrix((vals, (rows, cols)), shape=(m, n + 2 * m))
    c = np.r_[np.zeros(n), w, w]
    bounds = [(None, None)] * n + [(0, None)] * (2 * m)
    first = {}
    for i in range(n):
        first.setdefault(lab[i], i)
    for i in first.values():
        bounds[i] = (0, 0)
    r = linprog(c, A_eq=A, b_eq=d.astype(float), bounds=bounds, method="highs-ds")
    if r.status != 0:
        raise RuntimeError(r.message)
    x = np.rint(r.x[:n]).astype(int)
    res = x[b] - x[a] - d
    return x, res, lab


class L1Flow:
    """L1 synchronization through its dual: min-cost circulation (OR-Tools, C++) and potentials by Bellman-Ford.

    Dual of min sum w|Bx - d|:  min_f sum f_e d_e  s.t.  B^T f = 0, |f_e| <= w_e. Each edge gives two arcs (a->b with
    cost d_e and b->a with cost -d_e, capacity w_e). Complementary slackness (saddle point, checked against the LP):
    f_e = +w_e => x_b - x_a >= d_e, f_e = -w_e => <=, |f_e| < w_e => x_b - x_a = d_e. The difference constraints are
    solved with shortest paths (Bellman-Ford) from a virtual root."""
    ESC = 1000

    def __init__(self, n, a, b, d, w):
        self.n, self.a, self.b = n, np.asarray(a), np.asarray(b)
        self.m = len(a)
        self.d = np.asarray(d, float).copy()
        self.w = np.asarray(w, float).copy()
        G = sp.coo_matrix((np.ones(self.m), (a, b)), shape=(n, n))
        _, self.lab = connected_components(G, directed=False)

    def fix(self, edge_idx, d_val=None, w_val=None):
        idx = np.atleast_1d(edge_idx).astype(int)
        if d_val is not None:
            self.d[idx] = d_val
        if w_val is not None:
            self.w[idx] = w_val

    def set_weights(self, w):
        self.w = np.asarray(w, float).copy()

    def solve(self):
        from ortools.graph.python import min_cost_flow
        n, m, a, b = self.n, self.m, self.a, self.b
        d = np.rint(self.d).astype(np.int64)
        cap = np.maximum(1, np.rint(self.w * self.ESC)).astype(np.int64)
        f = min_cost_flow.SimpleMinCostFlow()
        f.add_arcs_with_capacity_and_unit_cost(np.r_[a, b], np.r_[b, a], np.r_[cap, cap], np.r_[d, -d])
        f.set_nodes_supplies(np.arange(n), np.zeros(n, np.int64))
        st = f.solve()
        if st != f.OPTIMAL:
            raise RuntimeError(f"min_cost_flow: {st}")
        fl = f.flows(np.arange(2 * m))
        fe = fl[:m] - fl[m:]                       # net flow a->b
        sat_pos = fe >= cap                        # f = +w  =>  x_b - x_a >= d   (saddle point)
        sat_neg = fe <= -cap                       # f = -w  =>  x_b - x_a <= d
        inter = ~(sat_pos | sat_neg)               # |f| < w =>  x_b - x_a = d
        try:
            x = _potentials(n, a, b, d, inter, sat_pos, sat_neg)
        except Exception:                          # degenerate (e.g. ties in the circulation): exact LP
            x, _, _ = solve_lp(n, a, b, d, self.w)
        lab = self.lab
        first = np.full(lab.max() + 1, -1)
        order = np.arange(n)[::-1]
        first[lab[order]] = order                  # first node (lowest index) of each component
        x = x - x[first[lab]]
        res = x[b] - x[a] - d
        return x, res


def _potentials(n, a, b, d, inter, sat_pos, sat_neg):
    """Integer potentials meeting the equalities (interior edges) and inequalities (saturated): BFS inside the equality
    components and Bellman-Ford on the (small) graph of components."""
    from scipy.sparse.csgraph import bellman_ford, breadth_first_order
    ai, bi, di = a[inter], b[inter], d[inter]
    G = sp.coo_matrix((np.ones(len(ai)), (ai, bi)), shape=(n, n))
    nc, comp = connected_components(G, directed=False)
    # local potential by BFS; d(u->v) by binary search on keys u*n + v
    keys = np.r_[ai * n + bi, bi * n + ai].astype(np.int64)
    vals = np.r_[di, -di].astype(np.int64)
    o = np.argsort(keys)
    keys, vals = keys[o], vals[o]
    Gs = (G + G.T).tocsr()
    p = np.zeros(n, np.int64)
    seen = np.zeros(n, bool)
    for root in range(n):
        if seen[root]:
            continue
        order, pred = breadth_first_order(Gs, root, directed=False, return_predecessors=True)
        seen[order] = True
        if len(order) == 1:
            continue
        vs = order[1:]
        dd = vals[np.searchsorted(keys, pred[vs].astype(np.int64) * n + vs)]
        pl = p.tolist()
        pr = pred.tolist()
        for v, dv in zip(vs.tolist(), dd.tolist()):
            pl[v] = pl[pr[v]] + dv
        p = np.array(pl, np.int64)
    # inequalities between components: X_c(v) - X_c(u) <= c  =>  arc c(u) -> c(v)
    ca, cb = comp[a], comp[b]
    U = np.r_[cb[sat_pos], ca[sat_neg]]
    V = np.r_[ca[sat_pos], cb[sat_neg]]
    C = np.r_[(p[b] - p[a] - d)[sat_pos], (d + p[a] - p[b])[sat_neg]].astype(float)
    U = np.r_[U, np.full(nc, nc)]; V = np.r_[V, np.arange(nc)]; C = np.r_[C, np.zeros(nc)]
    keep = U != V
    U, V, C = U[keep], V[keep], C[keep]
    o = np.lexsort((C, V, U))                  # minimum per pair (u, v)
    U, V, C = U[o], V[o], C[o]
    first = np.r_[True, (U[1:] != U[:-1]) | (V[1:] != V[:-1])]
    U, V, C = U[first], V[first], C[first]
    Gc = sp.csr_matrix((np.where(C == 0, 1e-9, C), (U, V)), shape=(nc + 1, nc + 1))
    X = bellman_ford(Gc, directed=True, indices=nc)
    return np.rint(X[comp]).astype(np.int64) + p


def perturb_map(solver, w, samples=20, sigma=0.7, seed=0):
    """Frequency of residual != 0 per edge and the matrix of solutions, with perturbed weights; restores the weights."""
    rng = np.random.default_rng(seed)
    cnt = np.zeros(len(w))
    X = []
    for _ in range(samples):
        solver.set_weights(w * np.exp(sigma * rng.standard_normal(len(w))))
        x, res = solver.solve()
        cnt += res != 0
        X.append(x)
    solver.set_weights(w)
    return cnt / samples, np.array(X)

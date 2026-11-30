# spancheck: fewer winding errors fed to the spiral fit

![Error-free exported collections against the share of autowind steps kept, on PHerc. Paris 4](figures/results_paris4.png)

The spiral fit is only as good as the relative-winding constraints it gets. autowind (PATS) produces a lot of them, and
most are right, but a single wrong step can drag a whole region onto the wrong winding. spancheck sits between
autowind and the fitter. It gives every autowind step a calibrated probability of being wrong, cuts the chains at the
risky steps, and writes a cleaner `relative_windings.json` in the VC3D / villa fitter format. It is fully automatic
and runs on a CPU.

On PHerc. Paris 4, keeping 80 % of the steps, spancheck exports **+2.3 points more error-free collections** than
autowind's own `p_err`. Combined with PATS's `gm_p`, the best local signal we know of, it adds **+1.6 points** on top
of `gm_p` alone. Both gains hold in all four test blocks.

## What spancheck adds

![The pipeline: autowind chains, winding graph, perturb-and-MAP risk, calibrated cut, relative_windings.json](figures/pipeline.png)

The existing signals look at one step at a time. autowind's `p_err` uses the step's own geometry, and `gm_p` uses the
lasagna `grad_mag` along the step. spancheck asks a different question: **is this step consistent with everything
around it?**

1. **Winding graph.** Nodes are the sheet crossings on each horizontal ray `(z, theta)` of an autowind run. Edges are
   radial (autowind's steps), vertical (inside resolved blocks) and angular (the same sheet followed on the mask's
   z-slice skeleton from one ray to the next).
2. **Risk per step.** We solve an L1 winding synchronization on that graph many times, each time with slightly
   perturbed weights (perturb-and-MAP). A step that keeps ending up in conflict with the rest of the graph is a
   suspect. The score is `p_local × (0.05 + q)`, where `q` is how often the step ends with a nonzero residual. An
   isotonic table (`spancheck/calibration/paris4_v1.json`) turns the score into a probability.
3. **Export.** Chains are cut at steps with risk at or above `--cut` (default 0.2), or at the threshold that keeps a
   target share of the steps (`--coverage`). The result is exported with autowind's own values and checked with
   autowind's own validator.

## Why we built it

The 2026 open-problems page says the spiral fit is still under-constrained, and that relative-winding annotations
"seem to have a great impact". Hand-checking every chain does not scale, and the Grand Prize allows at most 8 hours of
human work. We wanted a filter that removes the worst constraints automatically, says how sure it is, and drops into the
existing autowind → fitter path without changing either tool.

## Results on PHerc. Paris 4

We tested on 4 blocks of 192 slices (z 8640–9408) next to the band where the method was developed, and scored against
the windings of the reference meshes. The metric is the share of exported collections with no winding error, at a fixed
share of kept steps. Confidence intervals come from resampling rays. **We wrote down each comparison rule before
computing the numbers.**

| at 80 % of steps kept | difference (points) | 95 % CI | blocks better |
|---|---|---|---|
| spancheck vs autowind `p_err` | **+2.3** | +1.1 to +3.6 | 4 of 4 |
| spancheck vs PATS `gm_p` | −0.2 | −1.4 to +1.0 | 2 of 4 |
| spancheck + `gm_p` vs `gm_p` | **+1.6** | +0.3 to +2.6 | 4 of 4 |

![Per-step AUROC in each block for the four scores](figures/auroc_blocks.png)

The graph signal is not a better version of `gm_p`. It sees something different. On its own it ties with `gm_p`, but
the two together beat either one in every block. Per-step AUROC goes from 0.75–0.78 (`gm_p`) to 0.78–0.81 (combined).

## What we checked, and what did not work

- **Against a stronger baseline** (`gm_p` refitted with bridge flags and two-winding steps, leaving one block out), the
  combined gain shrinks to about **+0.8 points**. We report it because it is the fairer comparison.
- **At 90 % of steps kept, nothing separates.** Every score keeps almost everything there, so the choice of score stops
  mattering. The gains live in the 60–80 % range.
- **Calibration moves between regions.** Calibrated probabilities can shift by several points from one band to another.
  That is why we recommend `--coverage` (keep a share of steps) over a fixed `--cut` when you move to a new scroll.
- `apply` does not compute `gm_p` yet. It needs PATS's model and the scroll's lasagna `grad_mag`. The `+gm_p`
  numbers above come from our evaluation scripts, not from the CLI.

## Get it and run it

```bash
git clone https://github.com/CanadaApollo6/vesuvius-spiral-chains      # autowind (PATS), not vendored here
pip install -e .                                                       # numpy scipy ortools highspy scikit-image zarr s3fs pillow
export AUTOWIND_TOOLS=/path/to/vesuvius-spiral-chains/tools            # or pass --autowind-tools
```

Python 3.10 or later, CPU only. On a band:

```bash
# 1. autowind chains for the band (autowind's own CLI; writes chains.json, steps.csv, crops/)
python -m autowind chains --mask <MASK_ZARR> --umbilicus <UMBILICUS_JSON> --z0 <Z0> --z1 <Z1> --voxel-um <UM> --out run/
# 2. full z-slices of the mask at the band's ray heights (anonymous S3 read), packed as .npy
python -m spancheck slices --url <MASK_ZARR> --out slices/ <Z_A> <Z_B> <Z_C>
# 3. winding graph
python -m spancheck graph --run run/ --out graph.json
# 4. angular edges traced on the mask slices
python -m spancheck trace --graph graph.json --slices slices/ --umbilicus <UMBILICUS_JSON> --out graph_m.json
# 5. risk per step + export
python -m spancheck apply --graph graph_m.json --run run/ --out out/ --coverage 0.8
```

The ray heights `<Z_A> <Z_B> <Z_C>` are the `z` values in `run/steps.csv`. In the `apply` output folder you get:

| file | content |
|---|---|
| `relative_windings.json` | the chains cut at the risky steps, in VC3D / villa spiral fitter format |
| `summary.json` | cut, number of collections, autowind's validator report, and truth-based metrics when the graph carries reference truth |

## Re-check every number

Reference truth comes from the published reference meshes. To attach it, run
`graph --reference PHercParis4|PHerc1545 --ref-data <mesh folder>`. It is only needed for evaluation and calibration.
`summary.json` then reports the error-free share of exported collections directly. To fit a new calibration table
for another scroll, run `python -m spancheck calibrate g1.json g2.json --out table.json` on graphs with truth, and pass
it with `--table`.

## Optional: human span checks (experimental)

`spancheck.human` is an optional workflow outside the automatic pipeline. It includes a question queue
(`python -m spancheck queue`), a blind viewer (`python -m spancheck.human.viewer`), and the `--answers/--map/--band`
options of `apply`. These read the viewer's log, apply span answers and keep a human-time ledger (`ledger.json`).

## Limits

One scroll, one reference, and test blocks next to the development band. We have not yet shown that the cleaner chains
improve a full spiral fit. That is the next test.

## Authors

**Abraham Bohorquez** (lead), **Alejandra Tabares** and **Pablo Cortes**: Universidad de los Andes, Bogotá, Colombia.

If you use spancheck, please cite it (see `CITATION.cff`).

## Credits and license

autowind and check_viewer are by Riel St. Amand and the Pattern-Aware Tracing Squad (PATS), Apache-2.0, from
[vesuvius-spiral-chains](https://github.com/CanadaApollo6/vesuvius-spiral-chains). autowind is imported from a local
clone and is not included. Modified copies of the viewer files are in `spancheck/human/viewer/`, with their license and
the list of changes (`NOTICE`). spancheck is released under the Apache License 2.0 (see `LICENSE` and `NOTICE`). Scroll
data are Vesuvius Challenge open data; check the data license of the scroll you use.

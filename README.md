# Parallelizing the Dual Revised Simplex Method

This project reproduces the HSOL, PAMI and SIP benchmark comparisons of Huangfu and Hall (2018). It also evaluates a dense NumPy suboptimization model, candidate selection variants, a solver selector and a HiGHS and Clp cross check.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AbdurRahman04/Parallelizing-the-Dual-Revised-Simplex-Method/blob/main/Parallel_Dual_Simplex_Replication.ipynb)

## Interactive demo

**[Open the interactive dual simplex demo](https://rawcdn.githack.com/AbdurRahman04/Parallelizing-the-Dual-Revised-Simplex-Method/6b47c16765e5a6071e4341fe95f3e560d7023608/docs/index.html)**

Choose HSOL, SIP, or PAMI and use Play or Step to follow the pivot tasks. Use the time cutoff slider to compare the published and recorded results over the 30 benchmark problems.

## How the dual simplex methods work

![Animated explanation of serial HSOL, task overlap in SIP, and grouped pivots in PAMI](figures/dual_simplex_flow.gif)

HSOL performs the pivot steps in sequence. SIP overlaps independent tasks within one pivot. PAMI computes several candidate rows together, accepts minor pivots in order, and groups forward solves for the major update. The animation shows selected dependencies from the original study. [Huangfu and Hall (2018)](https://doi.org/10.1007/s12532-017-0130-5)

## Animated solver comparison

![Animated performance profiles comparing the published timings with the archived runs on 30 benchmark LPs](figures/solver_profiles.gif)

The moving cutoff shows how many of the 30 LPs each solver solves within a given multiple of the fastest time on that problem. Timeouts are counted as unsolved. The animation uses the published timings and the archived HSOL runs.

## Results used in the report

| File | Contents |
| --- | --- |
| `results/hsol_runs.csv` | 142 recorded runs on 30 benchmark LPs. There are 137 optimal runs and five timeouts. The run records supply the report’s HSOL comparisons, per model medians and selector study. |
| `results/hsol_environment.json` | Archived source revision, benchmark URL, checksum and configurations. |
| `results/highs_clp_demo.csv` | Timings as printed by the executed notebook for the three generated demo LPs. This is the separate HiGHS and Clp comparison. |
| `results/table2_analogue.csv` and `results/extension_heuristics.csv` | Cutoff sweep and candidate selection variants from the NumPy cost model on 30 generated LPs. |
| `results/sgpf5y6_ipm.json` | Verified HiGHS IPM objective and residuals for the one model checked separately. |

The matched geometric mean speedups over serial HSOL were 0.631 for PAMI with one requested thread, 0.618 for PAMI with eight, and 0.750 for SIP with eight. The solver selector chose HSOL for all 27 eligible models.

## Recompute archived values and figures

Use Python 3.11 or later. The following commands start from the repository root.

```bash
python -m pip install -r requirements.txt
python scripts/recompute_archive_stats.py
OPENBLAS_NUM_THREADS=1 python scripts/make_figures.py
python scripts/make_profile_animation.py
python scripts/make_flow_animation.py
```

The script groups successful runs by model and configuration and calculates median times before forming matched speedup ratios. Its figure outputs are written to `figures/`. The recorded CSVs remain the source for the submitted report.

## Rerun the HiGHS comparison and cost model

Open the notebook in Colab and run all cells. The default `SCOPE = "full"` loads all 30 LPs in the authors’ benchmark for the HiGHS and Clp comparison. It verifies the archive checksum and reports any missing instances before solving. The full run can take many hours and depends on the runtime’s CPU and memory. The cost model and candidate heuristic evaluation use a separate set of 30 generated covering LPs. The notebook fixes generation seeds and writes outputs under `results/` inside its runtime. On Debian or Ubuntu, install `coinor-clp` if you want the Clp rows. An existing notebook results directory is treated as a cache. Start a fresh runtime to obtain new timings.

## Download the benchmark and rerun HSOL

The [University of Edinburgh benchmark page](https://webhomes.maths.ed.ac.uk/hall/HuHa13/) provides the [MPS archive](https://webhomes.maths.ed.ac.uk/hall/HuHa13/HuHa13_TestSet.zip). The harness checks the archive against the recorded SHA256 checksum. The inspected archive contains all 30 instances, including `dcp2`. The solver source is [HSOL](https://github.com/jajhall/hsol), revision `330fd9fb578273386ba9fdf3b7b3ddcc4f2be7e0`.

Use Linux with Git, GCC and OpenMP. Use at least eight available CPU cores for the full plan. The recorded harness requests the same thread counts and uses the original 1800 second limit.

```bash
python scripts/01_replicate.py env
python scripts/01_replicate.py build --no-factor-fix
python scripts/01_replicate.py fetch
python scripts/01_replicate.py run --profile full --run-plan results/hsol_runs.csv --limit-override 1800
python scripts/01_replicate.py analyze
python scripts/check_sgpf5y6.py hsol_work/testset/HuHa13_TestSet/sgpf5y6
```

Fresh HSOL timings and logs go to `hsol_work/`. The archive did not record compiler flags, processor affinity or CPU quotas. These commands rerun the recorded configurations with a documented build and may produce different wall times. The full plan can take many hours.

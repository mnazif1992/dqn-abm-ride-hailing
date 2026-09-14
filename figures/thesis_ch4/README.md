# Chapter 4 figures (revised thesis, 30 common test seeds)

All 13 figures are produced by one script from saved data, logs and evaluation tables:

```bash
python scripts/make_thesis_figures.py
```

The script writes `fig_4_01.png … fig_4_13.png` (PNG, 300 dpi, 16 cm wide) plus a PDF copy of each,
`manifest.json` (data source and every headline number per figure), `expected_vs_computed.md`
(revised-text values vs recomputed values) and `table_4_16_filled.csv` (mean, std and 95 % BCa
bootstrap CI of CR for the six methods).

Conventions: white background, no top/right spines, grid alpha 0.3, DejaVu Sans 8–10 pt, English labels.
Colours: Q-network blue `#1f77b4`, V-network orange `#ff7f0e`, Greedy grey `#7f7f7f`, Random light grey
`#c7c7c7`, Hungarian-Batch red `#d62728`, Hungarian-Resolve green `#2ca02c`; CR-best = red star;
mean in box plots = red diamond; calibration target = black dotted line.

## Evaluation protocol

* Test seeds: 10000–10029 (30 seeds, the same set for every method, paired design).
* Q-network checkpoint: `experiments/models/dqn_ep300.pt` (byte-identical to `dqn_final.pt`).
  V-network checkpoint: `experiments/models/v_best.pt` (episode 109).
* Q-network, V-network and the "gym-env" Greedy are evaluated in the same `RideHailingEnv` Gym pipeline.
  The four baselines of fig. 4-5 (Random, Greedy, Hungarian-Batch, Hungarian-Resolve) are evaluated in
  the ABM-direct pipeline (`src/baselines`). The two Greedy numbers therefore differ slightly
  (ABM-direct 0.6251 vs gym-env 0.6161); fig. 4-5 uses the ABM-direct Greedy of Table 4-8, figs. 4-7 to
  4-13 use the gym-env Greedy, and each figure states which one it shows.
* The RL checkpoints were evaluated with a torch-free numpy re-implementation of the two MLP forward
  passes (weights read directly from the `.pt` files); the environment, candidate construction and
  episode bookkeeping are the project's own code. On the 10 original seeds this reproduces the
  PyTorch evaluation values exactly (e.g. seed 10000: Greedy 0.6230, Q-net 0.6523, V-net 0.6288).

## Data files used (all under `experiments/results/thesis_ch4/`)

| file | content | used by |
|---|---|---|
| `baselines_30seeds_abm_direct.csv` | Random / Greedy / Hungarian-Batch / Hungarian-Resolve, ABM-direct pipeline, per seed | fig 4-5, 4-12 |
| `rl_30seeds_gym_env.csv` | Q-network (dqn_ep300), V-network (ep109), Greedy — gym-env pipeline, per seed | fig 4-7, 4-8 (Greedy line), 4-12, 4-13 |
| `dqn_checkpoint_sweep_30seeds.csv` | dqn_ep50 … dqn_ep300, v_best, greedy on the 30 seeds, incl. policy-agreement columns | fig 4-8, manifest (agreement) |
| `rl_30seeds_stats_revision.json` | paired statistics as computed for the revision (for cross-checking) | — |

## Figure-by-figure

| figure | content | data source |
|---|---|---|
| fig_4_01 | requests per hour of day, morning (7–9) and evening (17–20) peak bands | `data/raw/rides_farvardin_1403.csv` |
| fig_4_02 | (a) bubble map of the 14 zone centroids, (b) demand share ranked by zone | `data/calibration/zones.json` |
| fig_4_03 | density of time-to-cancel (`patience_min` of passenger-cancelled requests) with fitted Gamma; 2- and 5-min guides; calibrated ABM Gamma as dotted reference | raw CSV, `targets.json`, `calibration_summary.json` |
| fig_4_04 | five POM calibration targets vs calibrated ABM, MAPE colour-coded (green < 5 %, orange = structural gap) | `experiments/results/calibration_summary.json`, `targets.json` |
| fig_4_05 | mean CR ± std of the four baselines (ABM-direct pipeline, 30 seeds), dotted calibration target | `baselines_30seeds_abm_direct.csv` |
| fig_4_06 | Q-network training: reward, Huber loss, mean Q, ε (300 episodes) | `experiments/logs/dqn_training.csv` |
| fig_4_07 | Q-network validation CR every 10 episodes, red star = CR-best (ep 140), Greedy line, post-best range band | `dqn_training.csv`, `rl_30seeds_gym_env.csv` |
| fig_4_08 | box plots of per-seed CR for checkpoints ep50 … ep300, red diamond = mean, dotted Greedy mean | `dqn_checkpoint_sweep_30seeds.csv` |
| fig_4_09 | V-network training: reward, TD error, mean V(s), training CR | `experiments/logs/v_training.csv` |
| fig_4_10 | V-network validation CR, red star = CR-best (ep 109), Greedy line, post-best range band | `v_training.csv`, `rl_30seeds_gym_env.csv` |
| fig_4_11 | both validation curves overlaid (Q blue, V orange), stars at ep 140 / ep 109 | both logs |
| fig_4_12 | CR box plots of the six methods, red diamond = mean, black dotted calibration target; mean ± std printed | `baselines_30seeds_abm_direct.csv` + `rl_30seeds_gym_env.csv` |
| fig_4_13 | paired slope charts Q vs Greedy, V vs Greedy, Q vs V with Wilcoxon W/p, Δ, d_z and BCa CI in a stats box per panel; seeds 10000/10001 labelled | `rl_30seeds_gym_env.csv` |

Statistics: Wilcoxon signed-rank (scipy, `alternative="greater"` for the one-sided test, W = sum of
positive ranks; two-sided W = smaller rank sum), Cohen's d_z = mean(d)/sd(d), BCa bootstrap CI with
10,000 resamples (`numpy.random.default_rng(0)`), TOST equivalence test with a ±0.015 margin
(two paired one-sided t-tests; equivalent when max(p) < 0.05, i.e. the 90 % t-CI lies inside the margin).

## Regenerating the checkpoint sweep (fig. 4-8) and the policy-agreement numbers

```bash
# torch-free: numpy forward pass + the project's RideHailingEnv (mesa/gymnasium shims in scripts/shim)
OMP_NUM_THREADS=1 python scripts/eval_checkpoints_numpy.py \
    --seeds 10000:10030 --methods dqn_ep50,dqn_ep100,dqn_ep150,dqn_ep200,dqn_ep250,dqn_ep300,v_best,greedy \
    --out experiments/results/thesis_ch4/dqn_checkpoint_sweep_30seeds.csv
```

(`--methods` accepts any `dqn_*.pt` / `v_*.pt` file name in `experiments/models/` plus `greedy`; the output
CSV carries CR, cancel/no-driver rates, WT, DU, reward and the agreement-with-Greedy columns per seed.)

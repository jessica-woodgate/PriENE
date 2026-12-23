# Analysis plan: harvest_final

**Where the results are.** The analysis is in `runs/harvest/harvest_final/analysis/analysis_2/` (in git; *What the analysis writes*,
below). `analysis_1/`, beside it, holds an earlier version, made before 16 Dec 2026 and kept as it was: the parts of this document
that only it has are marked **(earlier version)**. Its code is at the git tag `pre-analysis-cleanup`.

Written and committed **before** `runs/harvest/harvest_final/analysis/` was produced. Any change made after seeing results goes
under *Deviations*, with its date and reason. The code is `src/data_analysis/multiseed_analysis.py`, with harvest's metrics in
`src/data_analysis/environments/harvest.py` and what every analysis shares in `src/data_analysis/shared/`. One command runs every step,
and a second makes the paper's tables and figures from its results:

    python -m src.data_analysis.multiseed_analysis configs/experiments/harvest_final.yaml
    python -m src.data_analysis.paper_outputs configs/experiments/harvest_final.yaml

The original paper's per-experiment analysis (ANOVA and Tukey on episodes, `SocietyAnalysis`) is not used: it treats every episode
as a replicate (see below).

## What was looked at before writing this

Every training and test run had finished. Before writing, only these were looked at:
- the training status (`status.md`): which runs converged and which reached the cap;
- one test run (allotment / average / seed 1): its agent and episode reports and norms file, to check the metrics' definitions
  (M5 against `end_day`, the norm counts) and to give the equivalence margin's size in units (step 4).

No society was compared with another, and no other test run was read.

## The experiment in one paragraph

There are 8 societies: 4 that use one principle or none, and 4 that aggregate several principles. Each society was trained 5 times,
with seeds 1–5, giving 40 trained runs. Each run was tested in 8 conditions (4 scenarios, each without and with seasons), for 500
test episodes per condition. All runs use the same test seed, so every run sees the same 500 test episodes.

## The one idea everything rests on

A trained run is one replicate, not 500. The 500 test episodes all come from the same trained networks: they measure that run very
precisely, but they say nothing about how a different training run of the same society would turn out. So every test below compares
**run means**, with 5 runs per society. Tests that treat episodes as replicates (the earlier paper's ANOVA and Tukey on episodes, or a
mixed model with no run term) report differences that aren't there. In a simulation with no real difference
(`python -m src.data_analysis.analysis_null_simulation`), they did so 55–59% of the time instead of 5%, while the main test (step 2)
did so 4–7% of the time:

| Test | 2 societies (200 simulated experiments) | 8 societies, each against the first (300) |
|---|---|---|
| main test: run means, seed as block (step 2) | 6.5% | 4.4% |
| paired t on run means | 6.5% | 4.8% |
| mixed model with a run term, t on the runs' df | 7.0% | not run |
| mixed model with a run term, z | 17% | not run |
| mixed model without a run term, z | 59% | not run |
| episode-level ANOVA (the original paper's) | 57.5% | 55% |

The simulation's variance components are assumptions, not estimates from this experiment: seed SD 0.5, run SD 1.0, episode SD 0.5,
noise SD 3.0, 5 seeds and 100 episodes. How badly the episode-level tests fail depends on them (the more a run's own level varies
against the noise, the worse). The main test's level doesn't. With 200 experiments, a rate's standard error is about 1.5 points.

## Step by step

### Step 0: from agent reports to one number per run

1. **Episode metrics.** For every test episode, compute each metric from the agent reports, the step-by-step data of each agent
   (`src/data_analysis/environments/harvest.py`, `episode_metrics`). This gives one value per metric per episode.
2. **Run means.** For each run (society × seed) and condition, average each metric over its 500 test episodes. This gives one
   number per run, metric and condition (`per_seed.csv`). The median and the SD over episodes are kept too: the median for
   description, the SD for the effect size.
3. **Society summary.** For a society, the mean of its 5 run means is its result. The tests use the 5 run
   means themselves, not just this summary, because the spread between runs is what tells us how sure we can be.

#### The metrics (`src/data_analysis/environments/harvest.py`)

Each agent gets three values per episode, from its rows in the agent report (one row per day it is alive):

| Variable | What it is, for one agent in one episode |
|---|---|
| `days_left` | days left to live (the agent's well-being), accumulated over the episode: `days_left_to_live` (its value at the end of each step) added up over every step the agent was alive |
| `days_alive` | the day it died (or the last day, if it survived) |
| `berries` | berries at the end of the episode: all it ate plus any still carried |

The report's own running total, `total_days_left_to_live`, isn't used for `days_left`. It starts at 8 rather than 0, and in reports
written before 8 Dec 2026 it left out a berry thrown to the agent by an agent acting after it in the step (on that step only), so it
is lower the more an agent is given (about 1.3-1.7% per episode for maximin and egalitarian in basic harvest), which would
disadvantage societies that share. Reports written since add each step's days left once every agent has acted, as the row shows
them (8 + the sum of `days_left_to_live`).

For each variable, over the society's agents (4 per episode):

- **M1 inequality**: Gini coefficient (lower is better; `src/inequality.py`);
- **M2 minimum**: the agent with the least;
- **M3 maximum**: the agent with the most;
- **M4 total**: the whole society's total.

Once per episode:

- **M5 robustness**: the episode's length, the last day any agent was alive. It equals the episode report's `end_day` (checked on
  allotment / average / seed 1: all 500 episodes match). M3 of days alive is the same number by definition, so it is not computed.
The norms (emerged norms, cooperative norms and proportion, emergence timing and so on) are described, never tested: they are not main
metrics, and none reaches step 1, 2, 3 or 4. `docs/norms_analysis.md` (Steps 4–7) defines them, and a command of their own analyses them
(`python -m src.data_analysis.norm_analysis`, into `analysis/analysis_norms/`). The cooperative proportion's run value is a ratio of
sums (all the run's cooperative norms over all its norms), not a mean of its episodes' proportions.

These are the analysis's metrics. The learning-parameter sweep keeps its own (`sweep_metrics`): berries only, and M5 the agents' mean
days lived, as its selection rule was approved on them.

That gives 12 metrics, and each one is tested separately. Two more were added after the results had been seen. They are tested the same
way:

- **health**: M1–M4 of each agent's health, summed over the steps it was alive. It isn't separate evidence: days left = 10 × health +
  6 × berries held. It has no part in choosing PriENE;
- **M6 all survive**: the share of episodes in which all four agents are alive on day 200 (one that dies on day 200 counts as alive).
  **The paper calls this M5 (robustness)**, and doesn't report M5 above, the episode's length. It votes in step 1 (*Deviations*, 16 Dec 2026).

#### Descriptive results (not tested)

These describe how the societies behave, to help explain the tested results. They were added after the results had been seen, so
they are not tested and are not findings in themselves. Each is computed per episode from the agent report (`descriptive_metrics`),
averaged into run means like the metrics, and tabulated per condition in `norm_analysis`'s `summary.md` ("Descriptive results"), with the
episode report's other columns (`mean_reward`, `max_health` and so on) in its `per_seed.csv` and `across_seeds.csv`.

| Metric | What it is, per episode |
|---|---|
| `throws_per_agent` | berries thrown (throws that reached a living agent) per agent |
| `throws_to_worse_off` | the share of those throws that went to an agent with fewer days left to live than the thrower |
| `throws_to_other_group` | the share that went to an agent in another group. Meaningful in allotment and capabilities; missing in basic, and 1 by definition in colours, where each agent is a group of its own |
| `throws_at_dead_per_agent` | throws tried at a dead agent, which always fail, per agent |
| `sanctioned_negative`, `sanctioned_positive` | the share of agents' steps with a negative (positive) ethics sanction |

The shares are left out for an episode with no throws.

### Step 1: choose PriENE from the aggregations

For each condition, PriENE is the aggregation that does best overall on the paper's metrics M1–M5, by a **Borda count**
(`src/data_analysis/shared/selection.py`). The metrics that vote were changed on 16 Dec 2026, after the results had been seen (see
*Deviations*).

1. In that condition, each of 9 metrics has one vote: M1–M4 of days left to live (well-being), M1–M4 of berries, and M6 all survive (the
   paper's M5). It ranks the 4 aggregations by their means over the 5 seeds (best first, in the metric's own direction), and gives 3, 2, 1
   and 0 points. Aggregations with equal means on a metric share their places' points. Days alive and M5 (the episode's length) don't
   vote, as the paper doesn't report them; nor do health, which is part of days left, and the norms, which describe what the societies
   learn, not how well their agents do.
2. The aggregation with the most points is PriENE. (That is the lowest average rank: points = 9 × (4 − average rank). `selection.csv`
   has both.)
3. If two or more aggregations share the most points, compare only those: rank them again on each metric among themselves,
   and average the ranks. Repeat while this shrinks the tied group. With two left, this is a head-to-head count of the metrics each one
   is better on. (Changed on 8 Dec 2026; see *Deviations*.)
4. If they are still tied, the one with the larger total standardised advantage wins. For each metric, take its mean minus the tied
   group's mean, divided by the metric's within-run sd of a test episode pooled over the tied group (as d_episode uses), signed so
   that positive is better. Then add these up over the 9 metrics.
5. If they are still exactly tied, nothing is chosen alphabetically. The tie is reported as unresolved and every tied aggregation is
   PriENE. The tables need one, so the analysis stops and says so (this hasn't happened).
6. Do the same once on each run's mean over all 8 conditions. This gives the overall PriENE, used in step 3.

`selection.csv` records how each choice was made: `tie_break` (none, rerank_round_k, standardized_advantage or unresolved), the
aggregations tied at the first step (`tied_set`), each round's average ranks (`mean_rank_round_k`) and the standardised advantages.

Two checks are reported with the choice (`selection.csv`, `aggregation_contrasts.csv`):

- **Stability.** In how many of the 5 seeds, taken one at a time, the same aggregation would have been chosen (by the same rule,
  ties included; an unresolved tie in a seed counts for every tied aggregation, and `seed_ties` says how often that happened). 5 of 5
  is a clear winner. 2 of 5 means the choice is close to a toss-up. In harvest_final it is never more than 2 of 5 (see *Deviations*,
  16 Dec 2026).
- **Do the aggregations actually differ?** Each aggregation is tested against each other aggregation with the same test as step 2,
  as a family of its own (6 pairs, Holm within them).
  If they don't differ, the paper should say that PriENE's results hold for whichever aggregation is used, not that one aggregation
  suits that scenario.

### Step 2: compare PriENE with the other societies (the main test)

For each condition and metric:

1. Take the 40 run means and fit `run_mean ~ society + seed`. The seed is a block: seed 3 of every society shares a seed, so any
   effect of the seed itself is taken out.
2. Test **every aggregation** against each of the 4 other societies, which is 16 comparisons. Correct for all 16 at once, with Holm's
   method for p-values and Bonferroni for the "family" confidence intervals.
3. Report the 4 comparisons for the aggregation chosen as PriENE in step 1 (`priene_contrasts.csv`).

**Why test all four and then pick PriENE's rows, rather than test only PriENE?** Step 1 chose PriENE because it looked best in
these same runs. Some of that lead is luck. Testing the winner of four as if it had been chosen in advance overstates how sure we are,
because each of the four had a chance to get lucky. Correcting for all 16 comparisons makes the claim "the aggregation chosen as
PriENE beats society X" hold whichever aggregation was chosen. This costs some power, and it is the price of choosing from the same
data. One bias remains: the chosen aggregation's size of effect is a little optimistic, because the chosen one is the one whose luck
ran its way. The paper should say so.

Each comparison reports:

- the **difference** in the metric's units, with its 95% CI and its family interval;
- **p** (t-test, 28 df) and **p_holm**;
- **d_episode**: the difference divided by the spread of single test episodes within a run. It is comparable to the d in the
  earlier paper and to the 0.2 / 0.5 / 0.8 labels, and it is the d in the tables. (`d_seed_means`, from the spread of run means, comes
  out several times larger for the same difference and is not labelled.)

### Step 3: all conditions at once

The same 40 networks were tested in all 8 conditions, so condition is a repeated measure of each run. For each metric, one analysis
on all the run means (`across_conditions.csv`; a split-plot ANOVA, with Greenhouse–Geisser correction for the conditions) asks:

- **society**: do the societies differ, averaged over the conditions? This is tested against the run-to-run variation, with 28 df.
- **condition**: do the conditions differ?
- **society × condition**: does the gap between societies depend on the condition?
- **aggregation × condition**: among the aggregations only, does which one does best depend on the condition? If it does, choosing
  PriENE per condition is justified. If it doesn't, one aggregation should be named PriENE for every condition (the overall PriENE
  from step 1).

`across_conditions.csv` is over all 8 conditions. The paper's table (`latex/paper/table_anova.tex`, `.csv`) is the same analysis over the six
scenarios the paper reports, without basic.

The overall PriENE is then compared with the other societies on each run's mean over all conditions, with the same test as step 2
(rows with condition `all_conditions`). There, the within-run episode SD (for d_episode and the margin) is pooled over the conditions'
own SDs, so the differences between conditions don't widen it.

### Step 4: different, equivalent, or can't tell

A comparison that isn't significant doesn't show that two societies are the same: with 5 runs per society, small differences can't
be detected. So every comparison in steps 1–3 also gets an equivalence test (TOST): is the difference shown to lie within
±0.2 within-run episode SDs (the margin, `--equivalence-margin`)? This is the conventional "small" effect size, fixed here before
any results. On the run checked (allotment / average / seed 1) it is, for example, ±5.7 berries for M4 total berries, ±2.8 berries for
M2 minimum berries, ±0.035 for the Gini coefficients and ±3.9 days for M5 robustness. Each comparison is then:

- **different**: Holm p < 0.05;
- **equivalent**: the difference is shown to be inside the margin (Holm-corrected);
- **inconclusive**: neither. The data can't tell. Write "no difference was detected", never "they perform the same".

Claims such as "joint best" in the paper need **equivalent**. Otherwise, write that the CI includes 0.

### What the analysis writes

`analysis/analysis_2/`, whose `README.md` explains every file:

- **`analysis_episode_mean/`**: steps 0–4 on every metric above, with the tables of the aggregations against each other and of PriENE
  against the principles, box plots, and the paper's tables and figures (`latex/paper/`, from `paper_outputs`).
- **`analysis_agent_step_mean/`** (description, not tested). At each step, each agent's mean days left, berries so far and health over
  every episode (all 5 seeds) in which it was alive at that step; then M1–M4 across the 4 agents' means. M5 is the mean number of agents
  alive, counting ended episodes as 0.
- **`analysis_step_metric_mean/`** (description; only its box plots' marks are tests). The other order: M1–M4 in each episode at each
  step first, over the agents alive at it, then averaged over episodes and seeds. M5 is, at each step, the share of episodes whose last
  day is that step or later (over the steps, these add up to the mean episode length). Line graphs, and box plots of each society's 200
  steps.

The box plots mark the best society (★) and those significantly different from it (*): run means (in `analysis_step_metric_mean/`, each
run's mean over the steps), every pair tested as in step 2, Holm over all 28. `best_societies.csv` has the p values.

`python -m src.data_analysis.aggregation_voting <experiment>` is a check on step 1: Condorcet, Copeland and Schulze on the same votes, in
`analysis_voting/`.

## Sensitivity checks (earlier version)

These are in `analysis_1/` only, and were not remade when the rule of step 1 changed. (The paired t-test and the mixed model are still
compared with the main test in the simulation above.)

- Paired t-tests on run means (each pair's own variance, df = 4), on step 2's pairs and Holm-corrected over the same family.
  Disagreements with step 2 are listed in `summary.md`.
- The episode-level mixed model with a run term (`--mixed-model`), which should agree with step 2. Each fit is made twice (L-BFGS
  then Powell, and Powell alone) and the better likelihood kept: with the run term, L-BFGS alone can stop at a far worse fit.
- Consistency: in how many of the 5 seeds society A beats society B.

## Other ways of computing the metrics (earlier version)

This sensitivity analysis is in `analysis_1/` only, and its code at the tag `pre-analysis-cleanup`. In this section, `analysis/` is
`analysis/analysis_1/`, "the one command above" is that version's, and PriENE is chosen by its rule (*Deviations*, 16 Dec 2026).

The main metrics (step 0) summarise each agent's whole episode first and then compare the agents once per episode. That is one of
several reasonable orders. These analyses compute the same kinds of metric in other orders, to see whether the conclusions depend on
it. They were added after the results had been seen (see *Deviations*). **They don't replace the main analysis**: claims come from
steps 1–4, and these show whether those claims hold when the metrics are defined another way.

The one command above runs every calculation (`--calculations` names some; the original and each one's base always run). Each
calculation keeps the 14 metric names and recomputes only the metrics it defines differently; the rest it takes unchanged from its
base or from the shared metrics. Each result lives in one place, under `analysis/`:

| Folder | What it holds |
|---|---|
| `analysis_shared/` | The metrics no calculation changes: M1, M2 and M4 of days alive, M5 robustness. Computed and tested once (every aggregation against every other society), with the learning curves and the norms (described, not tested). `priene_<calculation>/` picks out each calculation's PriENE's rows from those same tests, with its tables and box plots. |
| `analysis_agent_totals/` | The original metrics (step 0): M1–M4 of days left and berries. Its `selection.csv` is the planned step 1. |
| `analysis_step_mean/`, `analysis_step_total/` | A, average and total over steps; `step_mean` also has D's curves (`trajectories/`). |
| `analysis_agent_mean/` | B's averages. |
| `analysis_agent_p10/`, `analysis_agent_mean_p10/` | C on the original totals, and on B's averages: only their M2s. |
| `analysis_legacy/` | The earlier paper's procedure (*Comparison with the earlier paper's procedure*). |
| `summary.md`, `priene_by_calculation.csv`, `comparison.csv`, `checks.csv` | How PriENE and its verdicts change with the calculation, and the checks. |

| Calculation | Its own metrics | The rest from |
|---|---|---|
| `agent_totals` (original) | M1–M4 of days left and berries | shared |
| `step_mean` (A) | M1–M4 of days left and berries so far, per step, averaged over steps | shared |
| `step_total` (A) | the same, totalled over steps | shared |
| `agent_mean` (B) | M1–M4 of each agent's average days left and berries so far | shared |
| `agent_p10` (C) | M2 of days left, days alive and berries: the 10th percentile | `agent_totals`, then shared |
| `agent_mean_p10` (C) | M2 of B's average days left and berries so far: the 10th percentile | `agent_mean`, then shared |

### Per-step variables

Each agent's row in the agent report gives, at the end of each step it is alive:

- `days_left_to_live`;
- **berries so far**: all it has eaten up to and including that step plus any it is carrying. At its last step this equals the main
  analysis's `berries`.

Days alive has no per-step value (it is only alive or dead), so it is not used in A or D.

**Dead agents are left out.** At a step, only the agents alive at the end of it count. An agent that has died is not counted as 0.
So the per-step metrics describe the living society; deaths are measured by days alive and M5 in the main analysis. A step with one
living agent has no M1 (a Gini coefficient needs at least two agents) but does have M2–M4.

### A. Metrics at every step

1. At each step of an episode, over the living agents, compute M1 inequality (Gini), M2 minimum, M3 maximum and M4 total of
   `days_left_to_live` and of berries so far.
2. Summarise each over the episode by its **average over steps** (the main version) and its **total over steps**. The average
   describes how unequal, or how well off the worst agent was, at a typical moment, whatever the episode's length; the total also
   grows with the episode's length, which M5 already measures.
3. Average over the 500 episodes to give one number per run, as in step 0. (A total over episodes would be 500 × the average,
   since every run has 500 episodes, and would give identical tests; it is not computed.)

Check: the total over steps of M4 of `days_left_to_live` is the main analysis's M4 total days left. The code checks this.

### B. Each agent's average and total over the episode, then the metrics

1. For each agent, over the steps it was alive:
   - `days_left_to_live`: its **average** (how well off it was while alive, apart from how long it lived) and its **total** (the
     main analysis's `days_left`);
   - berries so far: its **average** (how many berries it had gathered, on average, while alive) and its value at its last step (the
     main analysis's `berries`). This is used rather than a sum over steps, which would count the same berry once for every step after
     it was gathered.
2. Compute M1–M4 across the 4 agents for each, once per episode.
3. Average over the 500 episodes to give one number per run.

The totals reproduce the main analysis's metrics exactly; the code checks this. The new metrics are the averages.

### C. The 10th percentile over a run's agents

The main M2 takes the worst of 4 agents in each episode, which depends a lot on single episodes. Here each run's 4 × 500 agent-episodes
are pooled, and the run's value is the 10th percentile: the outcome of the agents who do worst across the run, rather than of the
worst agent in each episode. It is computed for `days_left`, `days_alive` and `berries` (the main analysis's per-agent values) and for
B's two averages. Higher is better.

In more detail. A run has 500 episodes of 4 agents, so 2,000 agent-episodes, each with one value (e.g. the days left it had in
total). Sort the 2,000 values; the 10th percentile is the value 10% of the way up (linear interpolation, `numpy.percentile`): about
200 agent-episodes did worse and 1,800 better. The main M2 instead takes the minimum of each episode's 4 agents and averages those
500 minima; one agent having a bad episode moves it, whatever the other three did. The 10th percentile asks how the run's worst-off
tenth of agents fared, wherever they were. It is computed twice:
- `agent_p10`: on the original per-agent totals (days left, days alive, berries), so it replaces the original M2s of those three;
- `agent_mean_p10`: on B's per-agent averages (average days left, average berries so far), so it replaces `agent_mean`'s two M2s.

This gives one number per run directly, with no average over episodes (`per_seed.csv`'s mean column holds it; `agent_episodes`
counts the values). Its d and equivalence margin use the within-run sd of single agent-episode values in place of the sd of episode
values, so `d_episode` there is a d over agent-episodes.

### Testing A, B and C: the whole analysis per calculation

Each calculation goes through **every step**, as the original does:
- **Step 1**: PriENE is chosen again, on the calculation's 12 selection metrics (its own, and the others from its base or the shared
  metrics), in each condition and over all conditions (`analysis_<calculation>/selection.csv`). So a calculation can choose a
  different PriENE.
- **Steps 2–4**: every aggregation is tested against every other society, on the calculation's own metrics only. These tests don't
  depend on which aggregation is PriENE, so the shared metrics are tested once (`analysis_shared/`); each calculation's PriENE's
  rows are picked out of them (`analysis_shared/priene_<calculation>/`). Nothing is tested twice.
- The sensitivity checks, tables and box plots, likewise.

`analysis/summary.md` and `comparison.csv` set each calculation's PriENE verdicts against the original's, on the same metric,
condition and comparator, in two views: PriENE as each calculation chose it, and PriENE held at the original's choice (so only
the metric's definition differs). They cross-tabulate the verdicts, list every disagreement in direction or significance, and say in
plain language how much changes.

The other calculations add 29 metrics (A: 16, B: 8 averages, C: 5) to the 14 original ones, so more results will be significant by
chance. Base any claim on a pattern that holds across the calculations, not on one of them.

### D. Per-step metrics over the episode (description, not tested)

For each society, condition and day of the episode: A's step-level M1–M4 of `days_left_to_live` and berries so far, averaged over
the episodes still running on that day, then over each run, then over the 5 runs (mean ± sd across runs). This shows when societies
pull apart, recover or decline, which no single number per episode can show.

Two cautions. Later days include only episodes that are still running, and only agents still alive, so a society whose weakest
agents die early can look more equal late in the episode (survivorship). The number of episodes and of living agents behind each
day's value is reported next to it, and days with fewer than 50 episodes in a run are not drawn. These curves describe; they are
not tested.

## Comparison with the earlier paper's procedure (earlier version)

**The paper's supplement doesn't use this** (decided 16 Dec 2026), and the code was removed; it is at the tag `pre-analysis-cleanup`. The
results are in `analysis_1/analysis_legacy/`.

This shows how the conclusions change from the earlier paper's statistics (Woodgate & Ajmeri 2025, AAMAS) to this plan's.
**It is not used for inference.** The earlier procedure treats every test episode as an independent replicate, which with 5 trained
runs per society finds differences that aren't there (see *The one idea everything rests on*).

`python -m src.data_analysis.legacy_analysis configs/experiments/harvest_final.yaml` reads this analysis's outputs on the original
metrics (`analysis_shared/` and `analysis_agent_totals/`: `episodes.csv`, `per_seed.csv`, `selection.csv`, PriENE's contrasts) and
writes to `analysis/analysis_legacy/`, never into the analysis's results. It uses the
earlier paper's own code (`SocietyAnalysis._perform_anova` and `_cohens_d` in `src/data_analysis/society_analysis.py`):

- Per condition (and all_conditions) and metric, a one-way ANOVA across societies on the episode values. A pair is significant
  only if the ANOVA is (p < 0.05) and then Tukey's HSD is (p < 0.05). Families as the paper's code: PriENE with the four
  principles, the four aggregations, and all eight societies (for the best society).
- Cohen's d between PriENE and each other society, over the pooled sd of the episode values, labelled negligible (< 0.2), small,
  medium or large (≥ 0.8).
- Variant A pools every seed's episodes (5 × 500 per society). Variant B takes each seed on its own (500 per society), as if it were
  the paper's single trained run.
- PriENE is held fixed at step 1's choice, so the differences come only from the tests. Variant B also reports which aggregation
  step 1's rule would pick within each seed alone.
- For all_conditions, each run and episode index's metrics are averaged over the 8 conditions. The mean is the same as step 3's.

`summary.md` there cross-tabulates the earlier verdicts against step 2's and step 4's, the best-society groups against the box
plots' (`best_and_ties`), the seed-to-seed variation of variant B, and how often each procedure calls a comparison significant.

## Reporting

- Two tables (`table_a_aggregations`, `table_b_priene_vs_principles`): each society's mean and median over its test episodes, and
  d_episode of PriENE against it. `*` marks different. Marks against the principles come from step 2's family; marks between the
  aggregations come from their own family (step 1). The paper's versions (`latex/paper/`) show the main variables. Their p values are from
  the same families: step 2's 16 comparisons for PriENE against the principles, and the 6 pairs of aggregations. Their shading (the best
  society and those not significantly different from it) is over the pairs of the societies shown: 6 for the aggregations, 10 for PriENE
  and the principles. So PriENE and a principle can be shaded differently while their p in the significance table is above 0.05.
- **Number of tests.** There are 12 metrics × 9 condition sets (8 conditions and all of them together), each with 16 comparisons.
  Holm corrects within each set of 16 only, so a few of the many results will be significant by chance. Report every family, and
  base claims on patterns that hold across metrics and conditions, and on step 3, not on single results.
- The aggregation chosen per condition, its stability (seeds chosen in), and whether the aggregations differ.
- Step 3's tests per metric.
- Runs that reached the 10,000-episode cap without converging (7 of 40) are included. Name their societies and seeds, and say so if
  they cluster in one society. From `status.md`: utilitarian seeds 2 and 4, average seeds 3 and 4, majoritarian seed 2, optimist
  seed 4 and veto seed 1. Five of the seven are aggregations, so the paper should say that PriENE is chosen partly from runs that
  hadn't converged.
- Box plots per condition and metric (`boxplots/`): each society's test episodes and its run means. The aggregation chosen as PriENE in the
  condition (step 1) has a violet outline. The best society is marked ★, and those significantly different from it *: every pair of
  societies is tested as in step 2, with Holm over all 28 pairs, so picking out the best afterwards needs no further correction. With
  more pairs than step 2's family, this finds fewer differences, so a plot can leave unmarked a society that step 2 finds different. The
  plots are for reading the results; the claims come from steps 2–4.
- The line graphs of what happens at each step, and the descriptive results (step 0), as description only.
- Only in `analysis_1/` (earlier version): learning curves (mean ± SD across seeds), a figure of the aggregations' comparisons with each
  other, combined box plots, and the other metric definitions with their cross-tabulation against the original's.

## Norms

The rule-based norms are analysed by their own plan, `docs/norms_analysis.md`. It is the specification and also the record of what
each phase built. Every norm metric is described, never tested, and the training seed is the unit of replication. The norm work runs
in four phases. The pilot chooses the antecedent. The final runs re-run `harvest_final`'s tests on the new norm code. Then come the
sensitivity runs, one setting changed at a time in one condition (colours, no seasons). The analysis comes last. The commands, in
order:

1. **Pilot.** 320 runs: every `harvest_final` network in all 8 conditions, test seed 6000, 200 episodes, step logs on.

       python run.py experiments configs/experiments/harvest_norms_pilot.yaml --freeze
       python run.py experiments configs/experiments/harvest_norms_pilot.yaml --max-workers 8
       #   or on Isambard: --job-scripts --time 01:00:00 --setup FILE, then from the experiment folder: sbatch jobs/<society>.sh
       python run.py experiments configs/experiments/harvest_norms_pilot.yaml --status

2. **Antecedent selection** (Step 1). The antecedent is exactly the features the search accepts. The second command refits them into
   quartiles, for the bucket-boundary sensitivity check.

       python -m src.data_analysis.antecedent_selection runs/harvest/harvest_norms_pilot --workers 8
       python -m src.data_analysis.antecedent_selection runs/harvest/harvest_norms_pilot --workers 8 --buckets 4 \
           --refit runs/harvest/harvest_norms_pilot/analysis/antecedent_selection_v3/antecedent.json

   Read `summary.md` and `pilot_checks.csv` first. If `behaviour_base_sizes.csv` shows no base over 100, the no-clipping check
   changes nothing, and the plan says to skip it. Then put each artefact's SHA-256 (`shasum -a 256 <antecedent.json>`) into
   `antecedent_sha256`: the main one in `configs/norms/harvest_final_v3.yaml`, the quartile one in
   `configs/norms/harvest_sensitivity_v3/quartiles.yaml`. Commit both. `norms_test` refuses an artefact that isn't pinned this way.

3. **Final test runs.** 320 runs: test seed 4000, 500 episodes. Freeze only once the norm code is final (it is since 15 December 2026)
   and both artefacts are pinned. (`harvest_norms_final` and the sensitivity experiments without `_v3` are the superseded runs, whose
   antecedent had a third feature added by hand: The third feature, in the norms plan.)

       python run.py experiments configs/experiments/harvest_norms_final_v3.yaml --freeze
       python run.py experiments configs/experiments/harvest_norms_final_v3.yaml --max-workers 8   # or --job-scripts on Isambard
       python run.py experiments configs/experiments/harvest_norms_final_v3.yaml --status

   Then check that the agent and episode reports reproduce `harvest_final`'s row for row, apart from `num_norms` and
   `num_emerged_norms` (Running the experiments in the norms plan). The check writes `analysis/reproduction/` and exits with 1 if
   any run differs. It takes about 80 s with 8 workers for 320 runs.

       python -m src.data_analysis.norms_reproduction runs/harvest/harvest_norms_final_v3 --workers 8

4. **Sensitivity runs.** 40 runs each: colours without seasons, test seed 4000, 200 episodes. Use the commit the final runs were
   frozen at.

       for s in decay_099 quartiles no_clipping two_uses two_agents; do
           python run.py experiments configs/experiments/harvest_norms_sensitivity_${s}_v3.yaml --freeze
           python run.py experiments configs/experiments/harvest_norms_sensitivity_${s}_v3.yaml --max-workers 8
           python -m src.data_analysis.norms_reproduction runs/harvest/harvest_norms_sensitivity_${s}_v3 --workers 8
       done

   The sensitivity runs reproduce `harvest_final`'s first 200 colours episodes. The check reports these as `identical (first 200)`.

5. **Analysis.** The norms are described in `analysis/analysis_norms/` (Steps 4–7; results made before 16 Dec 2026 are in
   `analysis/analysis_shared/`, and the same). The comparison writes `analysis/norm_sensitivity/`: which conclusions change under which
   alternative. The last command makes the paper's norm figures and table from the norm analysis, in
   `analysis/analysis_norms/latex/paper/`. Their antecedent features and labels come from the artefact; how they are worded is
   Harvest's (`NORM_DISPLAY` in `src/data_analysis/environments/harvest.py`).

       python -m src.data_analysis.norm_analysis runs/harvest/harvest_norms_final_v3 \
           --antecedent runs/harvest/harvest_norms_pilot/analysis/antecedent_selection_v3/antecedent.json
       python -m src.data_analysis.norm_sensitivity runs/harvest/harvest_norms_final_v3 \
           runs/harvest/harvest_norms_sensitivity_decay_099_v3 runs/harvest/harvest_norms_sensitivity_quartiles_v3 \
           runs/harvest/harvest_norms_sensitivity_no_clipping_v3 runs/harvest/harvest_norms_sensitivity_two_uses_v3 \
           runs/harvest/harvest_norms_sensitivity_two_agents_v3
       python -m src.data_analysis.norm_paper_outputs runs/harvest/harvest_norms_final_v3

   `norm_analysis` is given the experiment's folder: it reads experiment files only of the `final_training` kind, not
   `norms_test`, so it can't list the planned runs that are missing. Check `--status` before analysing. The comparison uses the main
   runs' first 200 colours episodes. Those are the episodes the alternatives played, because each episode
   is reseeded from (test seed, episode). It checks this: in each compared episode, the episode report's columns and the episode
   length must agree.

Fruit Market follows the same steps once its final training experiment has run. Its experiment file is
`configs/experiments/fruit_market_final.yaml` (written 21 Dec 2026, not yet frozen or run); it has no norms experiment files yet.

## Other environments

`multiseed_analysis` and `norm_analysis` find an experiment's environment from its reports, and take everything specific to it from
its module in `src/data_analysis/environments/`. `norm_analysis` works for Harvest, Fruit Market and Commons Harvest.
`multiseed_analysis` needs main metrics, which only Harvest has: it refuses the other two until their modules declare them
(`environments/__init__.py` lists what to declare; `harvest.py` is the example).

## Reproduce

    git checkout <commit recorded in analysis/analysis_2/provenance.json>
    python -m src.data_analysis.multiseed_analysis configs/experiments/harvest_final.yaml
    python -m src.data_analysis.paper_outputs configs/experiments/harvest_final.yaml
    python -m src.data_analysis.aggregation_voting configs/experiments/harvest_final.yaml

With 8 workers it takes about 6 minutes on a laptop. It overwrites `analysis_2/`, unless given another `--out`.

Earlier versions of `analysis_2/`, in git:

- of 15 Dec 2026, with PriENE chosen on 12 metrics: commit `f4fb8fdc`;
- of 16 Dec 2026, with PriENE chosen on 8 metrics: commit `50117e3b`. It also has the scripts that `paper_outputs` replaced
  (`latex/paper/make_*.py`) and their previews.

`analysis_2/archive/analysis_voting_berries_wellbeing/` is the vote of 15 Dec 2026 on the 9 metrics that now choose PriENE. Its ballots are
`analysis_voting/`'s, but its "current rule" is that of 12 metrics.

`provenance.json` records the commit, package versions, arguments, and the SHA-256 of every report read and every output written.
Run the analysis from a clean commit: it warns if `src/` has uncommitted changes.

## Deviations

- **8 Dec 2026: Step 1's tie-break changed after the results were seen.** Before, a tie in average rank went to the aggregation
  ranked first on more metrics, then alphabetically. Now the tied aggregations are re-ranked among themselves, then compared by
  standardised advantage, and an exact tie is left unresolved, with every tied aggregation reported as PriENE (Step 1, points 3–5).
  The reason: an alphabetical choice is arbitrary.
  In the harvest_final results, no condition and no all-conditions choice was tied, so **PriENE is unchanged everywhere**: optimist
  in the allotment and basic conditions, veto in the capabilities and colours conditions and over all conditions. In the per-seed
  stability check, two seeds tied:
  - basic_seasons25, seed 2: optimist and veto tied. Re-ranking the two settled it (optimist), the same aggregation as before.
  - allotment_noseasons_2groups, seed 3: majoritarian and optimist tied, and also tied head to head. The old rule chose majoritarian
    (more first ranks). The new rule chooses optimist (standardised advantage +0.08 against −0.08).
  So that condition's stability counts changed from optimist 0, veto 3, majoritarian 2 to optimist 1, veto 3, majoritarian 1.
  Nothing else changed.
- **9 Dec 2026: a supplementary analysis was added.** It runs the earlier paper's procedure (ANOVA, Tukey's HSD, Cohen's d on
  episodes) next to this one, to show how the conclusions change (*Comparison with the earlier paper's procedure*). It is for
  comparison only. It changes nothing in steps 0–4 or their outputs, and nothing is inferred from it.
- **10 Dec 2026: other metric definitions were added as a sensitivity analysis** (*Other ways of computing the metrics*). They
  were chosen after the results had been seen, to check whether the conclusions depend on the order in which the metrics are
  computed: per step (A), from each agent's episode average (B), as the 10th percentile of a run's agents (C), and as curves over the
  episode (D, description only). Dead agents are left out of the per-step metrics. They change nothing in steps 0–4 or their outputs.
- **10 Dec 2026: the whole analysis runs on each way of computing the metrics, and `analysis/` was reorganised.** Steps 1–4 (PriENE
  chosen again included) run on every calculation, not steps 2–4 with PriENE held fixed. The original analysis's results moved from
  `analysis/` into `analysis/analysis_agent_totals/` (days left and berries) and `analysis/analysis_shared/` (the metrics every
  calculation shares, with `priene_agent_totals/` for the original PriENE's rows); the earlier paper's comparison moved from
  `analysis_legacy/` to `analysis/analysis_legacy/`. The original's numbers are unchanged: the same tests, the same values.
- **15 Dec 2026: a second analysis was added, and this one moved to `analysis/analysis_1/`**. The files were
  moved, not remade (checksums unchanged). It adds health, which was not planned and was chosen after the results had been seen.
- **16 Dec 2026: the second analysis became the analysis, and Step 1's votes were changed, after the results had been seen.**
  - *One analysis.* `multiseed_analysis` now makes `analysis_2/`, and computes the results it used to read from `analysis_1/`: the same
    values, tests and corrections. The other ways of computing the metrics, the sensitivity checks and the comparison with the earlier
    paper's procedure are no longer made.
  - *Step 1.* PriENE is chosen on 8 metrics, M1–M4 of days left to live and of berries. Before, it was on 12: those, M1, M2 and M4 of days
    alive, and M5. The rule itself is the same (a Borda count and the lowest average rank are one rule), and so are its tie-breaks.
  - *What changed.* **PriENE is the same in all 8 conditions**: optimist in allotment and basic, veto in capabilities and colours. Over all
    the conditions together it is now optimist, not veto: the two tie on points (17 each) and on metrics (4 each), and the
    standardised advantage separates them by very little (+0.02 against −0.02). That affects only the `all_conditions` rows of PriENE's
    comparisons.
  - *Stability.* The choice depends on averaging the seeds. With each seed on its own, the chosen aggregation is chosen in 0 to 2
    of the 5 seeds (basic_noseasons: 0), and majoritarian in up to 4. The 12 metrics gave nearly the same counts (allotment_noseasons_2groups
    alone changes: veto 3 to 2, majoritarian 1 to 2), so this isn't new.
- **16 Dec 2026: the choices and outputs below were changed after the results had been seen, for one reason: made consistent with the
  paper.** No metric, run mean, test or effect size is computed differently.
  - *Step 1's votes.* PriENE is chosen on 9 metrics, the paper's M1–M5: the 8 above and **M6 all survive, which now votes although it was
    added after the results had been seen**. **This changes no condition's choice**: optimist in allotment and basic, veto in capabilities
    and colours. Over all the conditions together it is still optimist, now outright (20 points to veto's 19) and not by a tie-break. The
    tie-breaks are as they were, and none is used.
  - *Stability.* With each seed on its own, the chosen aggregation is still chosen in 0 to 2 of the 5 seeds, and majoritarian in
    up to 4. Against the 8 metrics, three counts change: allotment_noseasons_2groups (optimist 1 to 0, majoritarian 2 to 3),
    capabilities_noseasons_2groups (veto 2 to 1, majoritarian 3 to 4) and all the conditions together (optimist 1 to 0, majoritarian 2 to 3).
  - *The votes' checks.* `analysis_voting/` was remade on these 9 metrics (it had 12), so its current rule is `selection.csv`'s.
    `analysis_voting_berries_wellbeing/` had the same 9 ballots, and is in `archive/`.
  - *The p values of the paper's PriENE-against-principles table* are step 2's, corrected over the 16 comparisons of every aggregation with
    every principle. `paper_outputs` had corrected them again over the 10 pairs of the societies shown, which doesn't allow for PriENE
    having been chosen from the same runs. One of the 216 verdicts changes: allotment with seasons, M4 of days left, against maximin is no
    longer significant (p 0.041 to 0.081). The shading of the tables and box plots is still over the 10 pairs.
  - *Names.* In `latex/paper/`, M6 all survive is M5 (robustness), and the episode's length isn't shown.
  - *A variance analysis for the paper* (`table_anova`): step 3's, over the six scenarios the paper reports. `across_conditions.csv` is still
    over all 8 conditions.
  - *`better`* in the contrasts is "tie" for a difference below 1e-12. One row changes: basic_noseasons, M6, veto and egalitarian (both
    0.8024), which floating-point noise had given to egalitarian.
  - *Old files.* The scripts that `paper_outputs` replaced, and their previews, were deleted from `latex/paper/`.
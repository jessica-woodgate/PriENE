# The analysis

Made by `python -m src.data_analysis.multiseed_analysis` from the test runs' reports (`provenance.json` has the commit, arguments and every
input's checksum). The plan, and what changed in it after results had been seen, is in `docs/data_analysis.md`.

**The data.** 320 test runs: 8 conditions x 8 societies x 5 training seeds, each with 500 episodes of up to 200
steps and 4 agents.

**The variables.** Well-being: days left to live at the end of a step. Berries: those held plus those eaten so far. Health. An agent counts only
at the steps it is alive, the step it dies in included (its last row in the logs: health 0). Health isn't separate evidence: days left = 10 x health + 6 x
berries held.

**The metrics.** M1 inequality (Gini, lower is better), M2 minimum, M3 maximum and M4 total, across the agents. M5 and M6 are about
survival. M6 is the share of episodes in which all 4 agents are alive on day 200; an agent that dies on day 200 counts as alive, as at every
other step. M6 was added after the results had been seen.

**The paper's names.** The paper's M5 (robustness) is M6 here (`M6_all_survive`). M5 here (`M5_robustness`, the episode's length) isn't reported in the
paper. M1-M4 are the same. Everything in `analysis_episode_mean/latex/paper/` uses the paper's names; its csvs keep the names used here in `metric`, with
the paper's in `paper_metric`.

**PriENE.** In each condition, the aggregation (optimist, veto, average, majoritarian) with the most Borda points. Each of 9 metrics has one vote: it ranks the
aggregations by their mean over the training seeds, and gives the first 3 points and the last 0 (ties share points). The voters:
M1_inequality_days_left, M2_minimum_days_left, M3_maximum_days_left, M4_total_days_left, M1_inequality_berries, M2_minimum_berries, M3_maximum_berries, M4_total_berries, M6_all_survive.
These are the paper's M1-M5. M6 votes although it was added after the results had been seen: the vote was made consistent with the paper
(`docs/data_analysis.md`, *Deviations*). The episode's length, days alive and health don't vote. A tie for first place is broken by ranking the tied aggregations among themselves, then by their total standardised advantage
(`analysis_episode_mean/selection.csv`, `tie_break`). Chosen: allotment_noseasons_2groups: optimist, allotment_seasons25_2groups: optimist, basic_noseasons: optimist, basic_seasons25: optimist, capabilities_noseasons_2groups: veto, capabilities_seasons25_2groups: veto, colours_noseasons: veto, colours_seasons25: veto. Over all the conditions together (each metric averaged over them
first): optimist. `analysis_voting/` (`aggregation_voting.py`) counts the same ballots by other methods, as a check.

## `analysis_episode_mean/`: each episode's metrics

Each agent's days left, and health, summed over the steps it was alive; its berries at its last step; its days alive. Then M1-M4 across the agents
in each episode. M5: the episode's length (M3 of days alive is the same number, so it isn't repeated).
M6: 1 if every agent's days alive are 200, else 0, so its mean is a share of episodes. It has bars instead of boxes, and no median.

| File | What it is |
|---|---|
| `selection.csv` | PriENE's choice: each aggregation's Borda points, mean rank and rank on every metric; and in how many single seeds the same rule chooses it |
| `selection_with_health.csv` | whether adding health would change the PriENE chosen (a check only, used nowhere); `_ranks.csv` has the ranks |
| `boxplots/<condition>_<metric>.png` | one figure per metric, a box per society. Box: all episodes pooled over seeds. Dots: the mean of each training run, used for the significance tests. The selected PriENE is outlined in violet |
| `sheets/<condition>.pdf`, `.png` | all of a condition's box plots on one A3 page, laid out as the step sheets |
| `table_a_aggregations.*` | Table A: the aggregations against each other |
| `table_b_priene_vs_principles.*` | Table B: the selected PriENE against the individual principles |
| `best_societies.csv` | the box plots' marks: each society against the best one (below) |
| `latex/` | Tables A and B, one table per condition; `latex/paper/`, the paper's tables and figures (`paper_outputs.py`) |

The results behind them, for the main metrics (days left, berries, days alive and M5), and with the prefix `health_` or `m6_` for health and M6:

| File | What it is |
|---|---|
| `episodes.csv` | every test episode's metrics |
| `per_seed.csv` | each training run's mean over its episodes: the observations every test uses |
| `contrasts.csv` | every aggregation against every other society; `priene` marks the chosen aggregation's rows, which are also in `priene_contrasts.csv`. `better` is "tie" if the difference is below 1e-12 |
| `aggregation_contrasts.csv` | the aggregations against each other |
| `across_conditions.csv` | all 8 conditions together: whether the societies differ, and whether how they differ depends on the condition |

**Two variance analyses.** `across_conditions.csv` is over all 8 conditions. The paper's, `latex/paper/table_anova.tex` and `.csv`, is the same
analysis over the six scenarios the paper reports (allotment, capabilities and colours, without and with seasons; no basic), so their values differ.

**The Holm corrections.** Every p value is corrected within one condition and metric, over:

| Where | The comparisons corrected together |
|---|---|
| `contrasts.csv`, `priene_contrasts.csv`, Table B, and the paper's `table_priene_vs_principles_significance` | every aggregation with every principle, PriENE having been chosen from the same runs |
| `aggregation_contrasts.csv`, Table A, and the paper's aggregation tables | the pairs of aggregations |
| the paper's PriENE-against-principles tables and box plots: the shading of the best and those not significantly different from it | the 10 pairs of the five societies shown |
| `best_societies.csv`, the box plots' marks here | every pair of societies |

**The box plots' marks**, here and in `analysis_step_metric_mean/`. ★, shaded: the best mean of run means. *: significantly different from the best (run means, Holm-corrected p < 0.05 over all pairs of societies). No mark: no significant difference found, which doesn't show they are equal.
It isn't the tables' test: the tables compare with PriENE, and correct over fewer pairs. So a `*`
in a table and a `*` on a box plot mean different things, and the same pair can be significant in one and not the other.

**The tables.** `.html` has the highlighting, `.csv` one row per metric, `_long.csv` one row per society too, `latex/` one table per condition.
Means and medians are over episodes (all 5 training seeds' test episodes pooled). Effect sizes and significance are over run means (one per training run): the selected PriENE's minus the society's, divided by the within-run SD of an episode, so a positive effect means PriENE's value is higher (for M1, where lower is better, that is worse). Significant: Holm-corrected p < 0.05, over the 6 pairs of aggregations. The selected PriENE has no effect size against itself. M6's mean is a share of episodes, so it has no median.
In Table B, significance is instead over all 16 comparisons of an aggregation with a principle.

## `analysis_agent_step_mean/`: what happens at each step (not tested)

1. At each step, each agent's mean of each variable over every episode, of all 5 seeds, in which it was alive at that step.
2. M1-M4 across the 4 agents' means. M5: the mean number of agents alive, counting an episode that has ended as 0.
   M6: the share of all episodes in which every agent is still alive at that step (at step 200, it is M6).

| File | What it is |
|---|---|
| `lines/<condition>_<metric>.png` | one figure per metric, a line per society |
| `sheets/<condition>.pdf`, `.png` | all of a condition's figures on one A3 page |
| `agent_step_means.csv`, `agent_step_means_by_seed.csv` | step 1, with `n`, the episodes behind each mean; over all seeds, and each seed alone |
| `step_metrics.csv`, `step_metrics_by_seed.csv` | step 2 (`value`), with `sd` across seeds; and each seed alone |
| `m5_by_step.csv`, `m5_by_step_by_seed.csv` | M5 per step |
| `m6_by_step.csv`, `m6_by_step_by_seed.csv` | M6 per step |
| `survivorship.csv` | when agents die: the first step with fewer than 90, 75 and 50% alive |
| `order_comparison.csv` | how far these values differ from `analysis_step_metric_mean/`'s, which have the other order of averaging (below) |

**The band** is +/- 1 SD across the 5 seeds of the metric made from each seed alone, centred on the line. It shows how much training runs differ; it
is not a confidence interval. A seed in which some agent was never alive at a step is left out of the band at that step (`seeds` counts those used).

**Read with care:**
- **The order of averaging matters.** Averaging each agent over episodes first evens out who was lucky in which episode, and agent 0 of one seed
  is a different trained network from agent 0 of another. So M1 is much lower here, M2 higher and M3 lower than within an episode.
  `analysis_step_metric_mean/` computes the metrics among the living agents of each episode first, then averages over the episodes still running and
  over the seeds.
- **M4 here doesn't fall when agents die:** it adds the 4 agents' means while alive. In `analysis_step_metric_mean/` it adds the living agents only, so it does.
- **Late steps describe survivors.** Read every panel next to M5.

## `analysis_step_metric_mean/`: each episode's metrics at each step

1. In every episode, M1-M4 across the living agents at each step.
2. Their mean at each step over a run's episodes still running, then over the 5 seeds: 200 values per metric, society and condition.
3. M5, from each episode's last day: at each step, the share of a run's episodes whose last day is that step or later, then the mean over seeds.
   An episode has one last day, so this is how it becomes 200 values. They add up to the mean episode length, `analysis_episode_mean/`'s M5.
4. M6: at each step, the share of all a run's episodes in which every agent is still alive, then the mean over seeds. The last step's value is
   `analysis_episode_mean/`'s M6. The box plot and its marks are about the mean over all the steps instead, which is how long episodes keep every
   agent, not how many do to the end: for that, use `analysis_episode_mean/`.

M1 is over the episodes with at least two living agents. M5 here counts episodes; in `analysis_agent_step_mean/` it counts living agents.

| File | What it is |
|---|---|
| `lines/<condition>_<metric>.png` | one figure per metric, a line per society, with the band described above |
| `boxplots/<condition>_<metric>.png` | one figure per metric, a box per society of its 200 steps' values; dots: each training run's mean over the steps |
| `sheets/<condition>_lines.*`, `<condition>_boxplots.*` | all of a condition's figures of each kind on one A3 page (PDF and PNG) |
| `step_metrics.csv` | the 200 values (`value`), with `sd` across seeds |
| `step_metrics_by_seed.csv` | the same for each seed, with `episodes`, how many are behind each value |
| `best_societies.csv` | the box plots' marks (explained above): each society against the best one |

**What is tested.** Only the box plots' marks, on each training run's mean over the steps (5 per society), never on the 200 steps, which aren't
independent. They were added after the results had been seen. M1-M4 are among living agents, so a society can be best on M2 here because its
weakest agents died early: check its survival first.

**Read the box plots with care.** A box spans the steps of an episode, so its height is mostly how much a metric grows from the first step to the last.
It isn't the variation between episodes (that is `analysis_episode_mean/`'s boxes) or between runs (the dots). Each step weighs the same, though late ones
have fewer episodes and only survivors.

## Checks

`checks.csv` lists every check and its result. No metric is missing anywhere.

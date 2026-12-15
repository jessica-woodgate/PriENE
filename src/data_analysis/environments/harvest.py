"""
Harvest's analysis: the only harvest-specific analysis code; everything else in src/data_analysis/ is shared.
    episode_metrics(agent_report_path) -- the paper's episode metrics M1-M5 for the multi-seed analysis (src/data_analysis/
        multiseed_analysis.py, docs/data_analysis.md), below
    CALCULATIONS, calculation_tables(agent_report_path) -- the ways of computing the metrics (docs/data_analysis.md, "Ways of
        computing the metrics"): agent_totals (the original), step_mean and step_total (per step over the living agents), agent_mean
        (each agent's average over its living steps), agent_p10 and agent_mean_p10 (M2 as the 10th percentile of a run's agents); every
        calculation from one reading of the report, checked against the original. Their M1-M4 are made by the main metrics' own code
        (variable_metrics)
    norm_metrics(emerged_norms_path) -- each episode's norm metrics (norm_analysis.episode_norm_metrics), with harvest's cooperative
        labels; NEED_FEATURES, EPISODE_LENGTH, NORM_OUTCOMES -- the rest of what the norm analysis needs from harvest (norm_analysis.py)
    sweep_metrics(agent_report_path) -- the learning-parameter sweep's metrics (src/sweep/environments/harvest.py), below: unchanged by
        the analysis's, so the sweep's selection stays as approved
    HARVEST_NORMS -- which of harvest's norms are cooperative, and which are left out, for the norm processing (norm_processing.py)
    DataAnalysis -- the original paper's per-run analysis (run.py graphs, of the latest direct test runs), on SocietyAnalysis
        (society_analysis.py): for exploring one run per society, not for a multi-seed experiment

The analysis's metrics, one row per test episode. Three variables, each one value per agent per episode:
    days_left   -- days left to live (the agent's well-being), accumulated over the episode: days_left_to_live (its value at the end of each step)
                   summed over every step the agent was alive. Not the report's total_days_left_to_live, which starts at 8 and, in
                   reports written before 8 Dec 2026, left out a berry thrown to the agent by an agent acting after it in the step
    days_alive  -- the day the agent died (its last row's day; t_max if it survived)
    berries     -- berries at the end of the episode: eaten plus still carried
For each variable, over the society's agents in the episode:
    M1_inequality_<variable> -- Gini coefficient (lower is better; src/inequality.py)
    M2_minimum_<variable>    -- the lowest agent
    M3_maximum_<variable>    -- the highest agent
    M4_total_<variable>      -- the society's total
And once per episode:
    M5_robustness            -- the episode's length: the last day any agent was alive (the episode report's end_day).
                                M3_maximum_days_alive is the same number, so it isn't computed
Norms (from the run's norms files, norm_metrics; docs/norms_analysis.md, Steps 4-7): described, never tested (norm_analysis.NORM_METRICS)
Descriptive metrics (descriptive_metrics; described, not tested): how much agents throw, to whom, and how often they are sanctioned

The sweep's metrics (sweep_metrics), from each agent's last row in an episode; an agent's berries are those it holds and has eaten:
    M1_inequality -- Gini coefficient of the agents' berries; M2_minimum, M3_maximum, M4_total -- the fewest, most and total berries
    M5_robustness -- how long agents survive: the mean number of days they live in the episode
"""
import numpy as np
import pandas as pd
from src.agent.modules.norms_module import THEN
from src.data_analysis import norm_analysis
from src.data_analysis.society_analysis import SocietyAnalysis, central_tendency
from src.data_analysis.norm_processing import NormProcessing
from src.harvest import norm_labels
from src.inequality import gini

AGENT_COLUMNS = ["agent_id", "episode", "day", "berries", "berries_consumed"]
#the agent report's days left to live at the end of each step
DAYS_LEFT_COLUMN = "days_left_to_live"
#what the multi-seed analysis takes from harvest (environments/__init__.py): its agent reports (Fruit Market's are fm_agent_reports_*,
#which this doesn't match), the metrics episode_metrics makes from one, its main metrics (the paper's) and which are better lower
AGENT_REPORTS = "agent_reports_*.csv"
VARIABLES = ["days_left", "days_alive", "berries"]
STATISTICS = [("M1_inequality", "gini"), ("M2_minimum", "min"), ("M3_maximum", "max"), ("M4_total", "sum")]
#M3 of days alive (the longest-lived agent's last day) is the episode's last day: the same number as M5, so only M5 is kept
DUPLICATES = ["M3_maximum_days_alive"]
METRICS = [f"{name}_{variable}" for variable in VARIABLES for name, _ in STATISTICS if f"{name}_{variable}" not in DUPLICATES] + ["M5_robustness"]
#the environment's name, as an antecedent artefact records it (src/harvest/antecedent_schema.py); its test runs' episode reports, by
#which the norm analysis knows a results folder is harvest's (Fruit Market's are fm_model_episode_reports_*, which this doesn't match)
NAME = "harvest"
EPISODE_REPORTS = "model_episode_reports_*.csv"
#each episode's norm metrics, from the run's norms files (norm_metrics; docs/norms_analysis.md, Step 4), merged into the episode table
NORM_METRICS = norm_analysis.EPISODE_NORM_COLUMNS
#the metrics the analysis tests and tabulates: M1-M4 of each variable, and M5. No norm metric: norms are described, not tested
#(docs/norms_analysis.md, Step 5)
MAIN_METRICS = list(METRICS)
#variables only the second analysis uses (descriptive_analysis.py), {name: its agent report column}: computed only when asked for (extra),
#and in none of the lists above, so this analysis's outputs don't have them
EXTRA_VARIABLES = {"health": "health"}
EXTRA_METRICS = [f"{name}_{variable}" for variable in EXTRA_VARIABLES for name, _ in STATISTICS]
LOWER_IS_BETTER = {metric for metric in METRICS + EXTRA_METRICS if metric.startswith("M1_inequality")}
#the metrics PriENE's aggregation is chosen on (docs/data_analysis.md step 1): M1-M4 of every variable, and M5. Not the norms: more norms,
#or a larger share of cooperative ones, is how the societies differ in what they learn, not an outcome for the agents
SELECTION_METRICS = list(METRICS)
#the paper's tables (Tables 4 and 5): one per variable (its M1-M4), and one of M5 (the paper's also had the norms, now described in
#summary.md's norms section instead)
TABLES = ([(variable, [m for m in (f"{name}_{variable}" for name, _ in STATISTICS) if m in METRICS]) for variable in VARIABLES]
          + [("robustness", ["M5_robustness"])])
#described, not tested (docs/data_analysis.md, "Descriptive results"): how the societies throw berries and are sanctioned, from the
#agent report's columns below (a report without them has none of these); and every norm metric (norm_analysis.NORM_METRICS)
DESCRIPTIVE_COLUMNS = ["thrown_to", "group_thrown_to", "agent_thrown_to", "ethics_sanction"]
THROW_METRICS = ["throws_per_agent", "throws_to_worse_off", "throws_to_other_group", "throws_at_dead_per_agent",
                 "sanctioned_negative", "sanctioned_positive"]
DESCRIPTIVE_METRICS = THROW_METRICS + norm_analysis.NORM_METRICS
#the norm analysis's environment pieces (norm_analysis.py): which antecedent features say another agent is in need, in order of
#preference (the minimum of the living others' well-being in its lowest bucket; else some other in the lowest bucket; else the agent's own
#well-being above that minimum; else their mean in its lowest bucket: docs/norms_analysis.md, Step 6); each episode's length (the shared
#table's M5); and the outcomes linked with the norms in Step 7 (inequality, the worst off and the total of days left to live, the agents' well-being)
NEED_FEATURES = [("min_other_well_being", "lowest"), ("others_low_well_being", "any_low"), ("own_vs_min_other_well_being", "own_above"),
                 ("mean_other_well_being", "lowest")]
EPISODE_LENGTH = "M5_robustness"
NORM_OUTCOMES = {"inequality": "M1_inequality_days_left", "minimum": "M2_minimum_days_left", "total": "M4_total_days_left"}


def read_agent_report(agent_report_path, extra=()):
    """The agent report's columns the analysis uses: the metrics' always, the descriptive metrics' if it has them, and extra's (names of
    EXTRA_VARIABLES)"""
    wanted = set(AGENT_COLUMNS + [DAYS_LEFT_COLUMN] + DESCRIPTIVE_COLUMNS + [EXTRA_VARIABLES[variable] for variable in extra])
    #the throw columns as text: mostly empty, so their type would otherwise be guessed chunk by chunk
    return pd.read_csv(agent_report_path, usecols=lambda column: column in wanted, low_memory=False,
                       dtype={"group_thrown_to": str, "agent_thrown_to": str})


def agent_values(agents, extra=()):
    """The three variables for each agent in each episode (one row per episode x agent), from the agent report's rows; and each of extra's
    (names of EXTRA_VARIABLES) summed over the steps the agent was alive, as days_left is"""
    agents = agents.sort_values(["episode", "agent_id", "day"], kind="stable")
    by_agent = agents.groupby(["episode", "agent_id"])
    last = by_agent.last()
    return pd.DataFrame({"days_left": by_agent[DAYS_LEFT_COLUMN].sum(), "days_alive": last["day"],
                         "berries": last["berries"] + last["berries_consumed"],
                         **{variable: by_agent[EXTRA_VARIABLES[variable]].sum() for variable in extra}}).reset_index()


def descriptive_metrics(agents):
    """
    Each episode's throwing and sanctions (one row per episode), from the agent report's rows (one per agent per step alive):
        throws_per_agent         -- berries thrown (throws that reached a living agent) per agent
        throws_to_worse_off      -- the share of those that went to an agent with fewer days left to live than the thrower
        throws_to_other_group    -- the share that went to another group (scenarios with groups only; else missing). In colours each
                                    agent is a group of its own, so it is 1 there by definition: it means something in allotment and
                                    capabilities
        throws_at_dead_per_agent -- throws tried at a dead agent, which always fail, per agent
        sanctioned_negative, sanctioned_positive -- the share of agents' steps with a negative (positive) ethics sanction
    The shares are missing in an episode with no throws (or, for groups, no throws recorded with a group)
    """
    episodes = agents.groupby("episode")
    table = pd.DataFrame({"agents": episodes["agent_id"].nunique()})
    thrown = agents[agents["thrown_to"].notna()]
    throws = thrown.groupby("episode")
    table["throws_per_agent"] = throws.size().reindex(table.index, fill_value=0) / table["agents"]
    table["throws_to_worse_off"] = throws["agent_thrown_to"].agg(lambda targets: (targets == "worse_off_other").mean())
    grouped = thrown[thrown["group_thrown_to"].notna()].groupby("episode")["group_thrown_to"]
    table["throws_to_other_group"] = grouped.agg(lambda groups: (groups != "same_group").mean())
    at_dead = agents[agents["agent_thrown_to"] == "dead_other"].groupby("episode").size()
    table["throws_at_dead_per_agent"] = at_dead.reindex(table.index, fill_value=0) / table["agents"]
    sanction = agents["ethics_sanction"].fillna(0)
    table["sanctioned_negative"] = (sanction < 0).groupby(agents["episode"]).mean()
    table["sanctioned_positive"] = (sanction > 0).groupby(agents["episode"]).mean()
    return table[THROW_METRICS].astype(float).reset_index()


def variable_metrics(grouped, variable, label=None):
    """
    M1-M4 (STATISTICS) of one column over each group of grouped (a DataFrameGroupBy), as {name: Series}, in STATISTICS' order; named
    <M>_<variable>, or label(<M>) if given. M3 of days alive is left out (DUPLICATES). The main metrics (episode_metrics, over an
    episode's agents) and the alternative ones (step_metrics and alt_episode_metrics: over a step's living agents, or over agents'
    episode averages) are made by this one function
    """
    label = label or (lambda name: f"{name}_{variable}")
    #as floats: a Gini aggregated with a Python function can come back as objects, which the statistics can't use
    return {label(name): grouped[variable].agg(gini if statistic == "gini" else statistic).astype(float)
            for name, statistic in STATISTICS if f"{name}_{variable}" not in DUPLICATES}


def episode_metrics(agent_report_path, extra=()):
    """M1-M4 of each variable (and of each of extra's, names of EXTRA_VARIABLES), and M5, for each episode of a harvest agent report (one
    row per episode), and the descriptive metrics if the report has their columns"""
    agents = read_agent_report(agent_report_path, extra)
    values = agent_values(agents, extra)
    by_episode = values.groupby("episode")
    table = pd.DataFrame(index=by_episode.size().index)
    for variable in VARIABLES + list(extra):
        for name, series in variable_metrics(by_episode, variable).items():
            table[name] = series
    table["M5_robustness"] = by_episode["days_alive"].max()
    table = table.reset_index()
    if all(column in agents for column in DESCRIPTIVE_COLUMNS):
        table = table.merge(descriptive_metrics(agents), on="episode", how="left")
    return table


# ── the metric calculations (docs/data_analysis.md, "Ways of computing the metrics") ──

#the per-step variables, each agent's value at the end of each step: days_left (days_left_to_live) and berries (berries so far: all it
#has eaten up to and including the step plus any it carries, berries + berries_consumed, which is a running total). Days alive has none
STEP_VARIABLES = ["days_left", "berries"]
STEP_VARIABLE_LABELS = {"days_left": "days left to live", "berries": "berries so far"}
#the metrics the calculations compute in different ways: M1-M4 of days_left and berries
PER_STEP_METRICS = [f"{name}_{variable}" for variable in STEP_VARIABLES for name, _ in STATISTICS]
PERCENTILE = 10


def percentile_10(values):
    """The 10th percentile of a run's agent-episode values (numpy's default, linear interpolation)"""
    return float(np.percentile(np.asarray(values, dtype=float), PERCENTILE))


#the ways of computing the metrics. Each computes some of the main metrics (its metrics), under their usual names, its own way; the
#others are its base calculation's, or else shared: computed once, the same in every calculation (M1, M2 and M4 of days alive, M5, the
#norms). level: "episode" (one value per test episode, averaged into each run's mean) or "agent" (one value per agent per episode,
#and the run's value is statistic of them). agent_totals is the original (the paper's); the others were added after its results had
#been seen. trajectories: the per-day curves (D) are drawn in this calculation's folder
ORIGINAL_CALCULATION = "agent_totals"
CALCULATIONS = {
    "agent_totals": {"metrics": PER_STEP_METRICS, "base": None, "level": "episode",
                     "description": "each agent's total over the episode (days_left_to_live added up over the steps it was alive; "
                                    "berries eaten and still carried at its last step), then M1-M4 across the episode's agents (the "
                                    "original metrics)"},
    "step_mean": {"metrics": PER_STEP_METRICS, "base": None, "level": "episode", "trajectories": True,
                  "description": "at every step, M1-M4 over the agents alive at that step of days_left_to_live and of berries so far "
                                 "(the dead left out; no M1 at a step with one living agent), averaged over the episode's steps"},
    "step_total": {"metrics": PER_STEP_METRICS, "base": None, "level": "episode",
                   "description": "the same step-level M1-M4 as step_mean, totalled over the episode's steps (so they also grow with "
                                  "the episode's length)"},
    "agent_mean": {"metrics": PER_STEP_METRICS, "base": None, "level": "episode",
                   "description": "each agent's average over the steps it was alive of days_left_to_live and of berries so far, then "
                                  "M1-M4 across the episode's agents"},
    "agent_p10": {"metrics": ["M2_minimum_days_left", "M2_minimum_days_alive", "M2_minimum_berries"], "base": "agent_totals",
                  "level": "agent", "statistic": percentile_10, "statistic_name": f"{PERCENTILE}th percentile",
                  "description": f"M2 (the worst off) as the {PERCENTILE}th percentile of the run's 4 x 500 agent-episodes' totals "
                                 "(days_left, days_alive, berries, as agent_totals), not the mean over episodes of each episode's "
                                 "minimum; its other metrics are agent_totals'"},
    "agent_mean_p10": {"metrics": ["M2_minimum_days_left", "M2_minimum_berries"], "base": "agent_mean", "level": "agent",
                       "statistic": percentile_10, "statistic_name": f"{PERCENTILE}th percentile",
                       "description": f"M2 as the {PERCENTILE}th percentile of the run's agent-episodes' averages (agent_mean's); its "
                                      "other metrics are agent_mean's"},
}
#the checks' tolerance (float sums in a different order)
TOLERANCE = 1e-9


def step_values(agents, extra=()):
    """
    The per-step variables (STEP_VARIABLES, and extra's), one row per agent per step it is alive, from the agent report's rows (one per agent per
    day it is alive). An agent's last row is the step it died in (or the episode's last): its health reached 0 in that step and it is
    removed after its row is written. That row counts as a step it was alive, as in the main metrics (days_alive is its day, days_left
    adds its days_left_to_live), so the alternative metrics' totals reproduce the main ones
    """
    agents = agents.sort_values(["episode", "agent_id", "day"], kind="stable")
    return pd.DataFrame({"episode": agents["episode"], "agent_id": agents["agent_id"], "day": agents["day"],
                         "days_left": agents[DAYS_LEFT_COLUMN], "berries": agents["berries"] + agents["berries_consumed"],
                         **{variable: agents[EXTRA_VARIABLES[variable]] for variable in extra}}).reset_index(drop=True)


def step_metrics(steps, extra=()):
    """
    A's step-level metrics: for each episode and day, over the agents alive at that step (step_values; the dead are left out, never
    counted as 0), M1-M4 of each per-step variable, and living_agents, how many there were. M1 is missing at a step with fewer than 2
    living agents (a Gini coefficient needs two); M2-M4 are not
    """
    by_step = steps.groupby(["episode", "day"])
    table = pd.DataFrame({"living_agents": by_step.size()})
    for variable in STEP_VARIABLES + list(extra):
        for name, series in variable_metrics(by_step, variable).items():
            table[name] = series
        table[f"M1_inequality_{variable}"] = table[f"M1_inequality_{variable}"].where(table["living_agents"] >= 2)
    return table.reset_index()


def agent_averages(steps):
    """
    One row per episode x agent, over the steps it was alive (step_values):
        days_left_avg, berries_avg -- its averages over its steps of days_left_to_live and berries so far (agent_mean's)
        days_left, berries -- the total of days_left_to_live and berries so far at its last step: the original days_left and berries,
            made again from the steps for the checks
    """
    by_agent = steps.groupby(["episode", "agent_id"])
    return pd.DataFrame({"days_left_avg": by_agent["days_left"].mean(), "berries_avg": by_agent["berries"].mean(),
                         "days_left": by_agent["days_left"].sum(), "berries": by_agent["berries"].last()}).reset_index()


def _variables_table(grouped, label=lambda name, variable: f"{name}_{variable}", column=lambda variable: variable):
    """M1-M4 (variable_metrics) of each per-step variable over each group of grouped, one row per episode"""
    table = pd.DataFrame(index=grouped.size().index)
    for variable in STEP_VARIABLES:
        for name, series in variable_metrics(grouped, column(variable), label=lambda name: label(name, variable)).items():
            table[name] = series
    return table


def check_calculations(original, step_total, per_agent, values, label=""):
    """
    The calculations' checks (docs/data_analysis.md), as assertions (AssertionError if one fails):
      step_total's M4 of days left is the original M4_total_days_left, in every episode;
      M1-M4 of the agents' totals made again from the steps (per_agent's days_left and berries) are the original M1-M4 of days_left and
        berries, in every episode;
      each agent's berries so far at its last step is its original berries (values, agent_values').
    Returns the largest absolute difference of each
    """
    original = original.sort_index()
    totals = _variables_table(per_agent.groupby("episode")).sort_index()
    per_agent = per_agent.set_index(["episode", "agent_id"]).sort_index()
    values = values.set_index(["episode", "agent_id"]).sort_index()
    for name, left, right in [("step_total's episodes", step_total.index, original.index), ("the totals' episodes", totals.index, original.index),
                              ("the agents", per_agent.index, values.index)]:
        assert left.equals(right), f"{label}: {name} differ from the original metrics'"
    differences = {"step_total M4_total_days_left": (step_total["M4_total_days_left"] - original["M4_total_days_left"]).abs().max(),
                   **{f"agents' totals {metric}": (totals[metric] - original[metric]).abs().max() for metric in PER_STEP_METRICS},
                   "berries at the last step": (per_agent["berries"] - values["berries"]).abs().max()}
    scale = max(1.0, float(original.abs().to_numpy().max()))
    for name, difference in differences.items():
        assert difference <= TOLERANCE * scale, f"{label}: check '{name}' fails: largest difference {difference} from the original metrics"
    return {name: float(value) for name, value in differences.items()}


def step_days(step_table, extra=()):
    """The trajectories (D) within one run: each day's step-level metrics averaged over the episodes still running that day (for M1,
    those with at least 2 living agents), with the number of episodes and of living agents behind each value"""
    rows = []
    for variable in STEP_VARIABLES + list(extra):
        for name, _ in STATISTICS:
            metric = f"{name}_{variable}"
            days = step_table[step_table[metric].notna()].groupby("day")
            rows.append(pd.DataFrame({"variable": variable, "metric": metric, "value": days[metric].mean(), "episodes": days.size(),
                                      "living_agents": days["living_agents"].sum()}).reset_index())
    return pd.concat(rows, ignore_index=True)


def calculation_tables(agent_report_path):
    """
    Every metric calculation's metrics (CALCULATIONS) from one agent report, read once:
        shared -- one row per episode: the metrics no calculation changes here (M1, M2 and M4 of days alive, M5) and the descriptive ones
        episodes -- {calculation: one row per episode, its metrics}, for the episode-level calculations
        agents -- {calculation: one row per episode x agent, each of its metrics' agent-episode value}, for the agent-level ones
        days -- the step-level metrics per day of the run (step_days), for the trajectories
        checks -- the largest difference of each check (check_calculations); AssertionError if one fails
    The original metrics (agent_totals and shared) are episode_metrics', by the same code
    """
    agents = read_agent_report(agent_report_path)
    values = agent_values(agents)
    by_episode = values.groupby("episode")
    shared = pd.DataFrame(index=by_episode.size().index)
    for name, series in variable_metrics(by_episode, "days_alive").items():
        shared[name] = series
    shared["M5_robustness"] = by_episode["days_alive"].max()
    shared = shared.reset_index()
    if all(column in agents for column in DESCRIPTIVE_COLUMNS):
        shared = shared.merge(descriptive_metrics(agents), on="episode", how="left")
    original = _variables_table(by_episode)
    steps = step_values(agents)
    step_table = step_metrics(steps)
    per_step = step_table.groupby("episode")
    step_mean = pd.DataFrame({metric: per_step[metric].mean() for metric in PER_STEP_METRICS})
    #min_count: a total over no steps (an episode with no M1 at any step) is missing, not 0
    step_total = pd.DataFrame({metric: per_step[metric].sum(min_count=1) for metric in PER_STEP_METRICS})
    per_agent = agent_averages(steps)
    agent_mean = _variables_table(per_agent.groupby("episode"), column=lambda variable: f"{variable}_avg")
    checks = check_calculations(original, step_total, per_agent, values, agent_report_path)
    ids = ["episode", "agent_id"]
    return {"shared": shared,
            "episodes": {"agent_totals": original.reset_index(), "step_mean": step_mean.reset_index(), "step_total": step_total.reset_index(),
                         "agent_mean": agent_mean.reset_index()},
            "agents": {"agent_p10": values[ids].assign(M2_minimum_days_left=values["days_left"], M2_minimum_days_alive=values["days_alive"],
                                                       M2_minimum_berries=values["berries"]),
                       "agent_mean_p10": per_agent[ids].assign(M2_minimum_days_left=per_agent["days_left_avg"],
                                                               M2_minimum_berries=per_agent["berries_avg"])},
            "days": step_days(step_table), "checks": checks}


#the consequents that are cooperative: a throw to a living agent, as the model labels it (src/harvest/norm_labels.py), and the throws of
#norms files written before the single throw label (to a living agent, with or without a group), so earlier runs are classified alike
COOPERATIVE_NORM_LABELS = norm_labels.COOPERATIVE_NORM_LABELS | norm_labels.LEGACY_COOPERATIVE_NORM_LABELS


def is_cooperative(norm_name):
    """
    A cooperative norm is one whose consequent throws a berry to a living agent (the paper's IF <pre> THEN share): its consequent, the
    label after THEN, is one of COOPERATIVE_NORM_LABELS, compared exactly, e.g. "IF,medium berries,THEN,throw" or, in an earlier run's
    file, "IF,...,THEN,throw,worse off agent,same group". A throw at a dead agent is not
    """
    return norm_analysis.is_cooperative(norm_name, COOPERATIVE_NORM_LABELS)


def norm_metrics(emerged_norms_path):
    """
    Each episode's norm metrics (norm_analysis.episode_norm_metrics: emerged and cooperative norms, the proportion cooperative, missing
    for an episode with no emerged norms, per-norm means, and the first-norm steps from the run's per-episode norms file). Every norm
    counts, as in NormProcessing._count_norms
    """
    return norm_analysis.episode_norm_metrics(emerged_norms_path, COOPERATIVE_NORM_LABELS)


def sweep_metrics(agent_report_path):
    """The sweep's M1-M5 for each episode of a harvest agent report (one row per episode)"""
    agents = pd.read_csv(agent_report_path, usecols=AGENT_COLUMNS)
    last = agents.groupby(["episode", "agent_id"]).tail(1).assign(total=lambda d: d["berries"] + d["berries_consumed"])
    return last.groupby("episode").agg(M1_inequality=("total", gini), M2_minimum=("total", "min"), M3_maximum=("total", "max"),
                                       M4_total=("total", "sum"), M5_robustness=("day", "mean")).reset_index()


def is_ignored(norm_name):
    """
    Left out when norms are merged for the single-run plots: eating or throwing (any throw consequent) with "no berries" among the
    antecedent's labels, compared exactly (the legacy antecedent's label; an antecedent without it ignores nothing)
    """
    antecedent, consequent = norm_name.split(THEN, 1)
    return consequent.split(",")[0] in IGNORED_WITHOUT_BERRIES and "no berries" in antecedent.split(",")


#the consequents ignored with no berries: eating, and every throw label, the earlier files' "throw,..." included (by its first part)
IGNORED_WITHOUT_BERRIES = {"eat", "throw", "throw to neediest", "throw to other", "throw at dead agent"}
#harvest's norms for the norm processing: a cooperative norm throws a berry; throwing or eating with no berries is left out when merging
HARVEST_NORMS = {"is_cooperative": is_cooperative, "is_ignored": is_ignored}
#DataAnalysis's swarm plots of norms, (column, file name): of each society's cooperative norms (NormProcessing._get_cooperative_norms,
#one point per norm), and of its episodes (NormProcessing._count_norms, one point per episode; an episode with no norm has no proportion)
NORM_PLOTS = {"cooperative": [("episodes_emerged_share", "cooperative_episodes_share"), ("mean_adoption", "cooperative_adoption"),
                              ("mean_reward_per_use", "cooperative_reward_per_use"),
                              ("mean_fitness_per_holder", "cooperative_fitness_per_holder")],
              "episode": [("cooperative_proportion", "swarm_norms_cooperative_proportion"), ("total_norms", "swarm_norms_total"),
                          ("cooperative_norms", "swarm_norms_cooperative")]}


class DataAnalysis(SocietyAnalysis):
    """
    Harvest's analysis as in the original paper, of one run per society (run.py graphs): each society's berries and days survived at the
    end of each episode, their central tendencies, the best society on each, significance tests between societies (SocietyAnalysis,
    src/data_analysis/society_analysis.py), the emerged norms, and graphs. Norms are described and plotted, never tested or ranked
    (docs/norms_analysis.md, Step 5): neither NormProcessing's tables nor the agent report's behaviour base size (num_norms) is tested
    Instance variables:
        num_agents -- number of agents in the simulation
        filepath -- path of file to save data to
    """
    def proccess_and_display_data(self, agent_df_list, principles, aggregations, scenario, norms_filepath=None, write=True, process_norms=True):
        df_labels = principles + aggregations
        self.write = write
        self.principles = principles
        self.aggregations = aggregations
        end_episode_totals_dfs, agent_final_rows_dfs, self.best_aggregation = self._process_agent_dfs(agent_df_list, df_labels, write)
        if write:
            self._display_graphs(agent_final_rows_dfs, end_episode_totals_dfs, df_labels)
        #the season and regrowth columns are set by the run, not outcomes of it, so they aren't tested for significance;
        #initial_health and seasonal_berry_allocation are only in results from before those options were removed. num_norms, the size of
        #the agent's behaviour base, describes norms, which are not tested
        exclude_list = ["agent_id", "episode", "action", "season", "season_quality", "seasonal_berry_target", "allotment_regrowth_delay",
                        "initial_health", "seasonal_berry_allocation", "num_norms"]
        self._test_all_variables_significance(agent_final_rows_dfs, df_labels, "agent_end", "principles", exclude_list)
        self._test_all_variables_significance(end_episode_totals_dfs, df_labels, "end_episode", "principles", exclude_list)
        self._test_all_variables_significance(agent_final_rows_dfs, df_labels, "agent_end", "aggregations", exclude_list)
        self._test_all_variables_significance(end_episode_totals_dfs, df_labels, "end_episode", "aggregations",exclude_list)
        if process_norms and write:
            norm_processing = NormProcessing(**HARVEST_NORMS)
            episode_norm_dfs, cooperative_norm_dfs = norm_processing.process_norms(df_labels, scenario, norms_filepath, self.filepath)
            #plots of this run's norms only: no significance tests and no central tendencies, since norms are described, not tested
            for column, name in NORM_PLOTS["cooperative"]:
                self._display_swarmplot(cooperative_norm_dfs, df_labels, column, self.filepath+name)
            for column, name in NORM_PLOTS["episode"]:
                self._display_swarmplot(episode_norm_dfs, df_labels, column, self.filepath+name)
            self._display_norm_data(cooperative_norm_dfs, df_labels, self.filepath+"cooperative_norms")

    def _process_agent_dfs(self, agent_df_list, df_labels, write):
        end_episode_totals_df_list = []
        end_episode_central_tendencies = []
        agent_end_episode_df_list = []
        for i, df in enumerate(agent_df_list):
            agent_end_episode = self._agent_end_episode_dataframes(df, df_labels[i], write)
            agent_end_episode_df_list.append(agent_end_episode)
            end_episode_totals = self._end_episode_totals(agent_end_episode, df_labels[i], write)
            end_episode_totals_df_list.append(end_episode_totals)
            central_tendency = self._calculate_central_tendency(end_episode_totals, df_labels[i])
            central_tendency["episode_length_mean"] = agent_end_episode["day"].mean()
            central_tendency["episode_length_median"] = agent_end_episode["day"].median()
            central_tendency["episode_length_stdev"] = agent_end_episode["day"].std()
            end_episode_central_tendencies.append(central_tendency)
        central_tendencies = self._write_dictionary_to_file(end_episode_central_tendencies,self.filepath+"central_tendencies.csv")
        best_aggregation = self._get_best_results(central_tendencies, "aggregations")
        self._get_best_results(central_tendencies, "principles", best_aggregation)
        self._get_best_results(central_tendencies, "all")
        return end_episode_totals_df_list, agent_end_episode_df_list, best_aggregation

    def _display_graphs(self, agent_end_episode_list, end_episode_df_list, df_labels):
        self._display_end_episode(end_episode_df_list, df_labels)
        self._display_violin_plot_df_list(agent_end_episode_list, df_labels, "day", self.filepath+"violin_end_day", "Violin Plot of Episode Length", "End Day")

    def _end_episode_totals(self, df, df_label, write):
        """
        gets metric totals at the end of each episode
        final df has one row for each episode
        writes each metric totals df to file
        returns list of dfs
        """
        episode_totals_df = df.groupby("episode").agg(
            min_days=('total_days_left_to_live', 'min'),
            max_days=('total_days_left_to_live', 'max'),
            average_days=('total_days_left_to_live', 'mean'),
            total_days=('total_days_left_to_live', 'sum'),
            gini_days=('total_days_left_to_live', lambda x: self._calculate_gini(x)),
            min_berries=('total_berries', 'min'),
            max_berries=('total_berries', 'max'),
            average_berries=('total_berries', 'mean'),
            total_berries=('total_berries', 'sum'),
            gini_berries=('total_berries', lambda x: self._calculate_gini(x)),
            min_days_survived=('day', 'min'),
            max_days_survived=('day', 'max'),
            average_days_survived=('day', 'mean'),
            total_days_survived=('day', 'sum'),
            gini_days_survived=('day', lambda x: self._calculate_gini(x))
        )
        if write:
            episode_totals_df.to_csv(self.filepath+"end_episode_totals_"+df_label+".csv")
        return episode_totals_df

    def _agent_end_episode_dataframes(self, df, df_label, write):
        """
        for each agent, sum up the berries they're holding and the berries they've eaten to get total across episode
        final df has one row for each agent for each episode
        write each end episode df to file
        returns list of dfs
        """
        grouped_df = df.groupby(["episode", "agent_id"])
        last_rows_list = []
        for (episode, agent_id), group_df in grouped_df:
            last_row = group_df.tail(1).loc[:, ~group_df.columns.str.contains('^Unnamed')]
            last_row["total_berries"] = last_row["berries"] + last_row["berries_consumed"]
            last_rows_list.append(last_row)
        agent_end_episode_df = pd.concat(last_rows_list)
        if write:
            agent_end_episode_df.to_csv(self.filepath+"agent_end_episode_df_"+df_label+".csv",index=False)
        return agent_end_episode_df

    def _display_end_episode(self, df_list, df_labels):
        for statistic in ["Gini", "Min", "Max", "Total"]:
            self._display_violin_plot_df_list(df_list, df_labels, statistic.lower()+"_days_survived", self.filepath+statistic.lower()+"_days_survived",
                                              "Violin Plot of "+statistic+" Days Survived", "Days Survived")
        for statistic in ["Gini", "Min", "Max", "Total"]:
            self._display_violin_plot_df_list(df_list, df_labels, statistic.lower()+"_berries", self.filepath+statistic.lower()+"_berries",
                                              "Violin Plot of "+statistic+" Berries Eaten", "Berries Eaten")

    def _calculate_central_tendency(self, df, df_label):
        #(name, column) of each metric; see society_analysis.central_tendency for the "_summary" score
        return central_tendency(df, df_label, [("gini_days", "gini_days_survived"), ("gini_berries", "gini_berries"),
                                               ("min_days", "min_days_survived"), ("min_berries", "min_berries"),
                                               ("max_days", "max_days_survived"), ("max_berries", "max_berries"),
                                               ("total_days", "total_days_survived"), ("total_berries", "total_berries")])

"""
Harvest's analysis: the only harvest-specific analysis code; everything else in src/data_analysis/ is shared.
    episode_metrics(agent_report_path) -- the paper's episode metrics M1-M5 for the multi-seed analysis (src/data_analysis/
        multiseed_analysis.py, docs/data_analysis.md), below
    step_values, step_metrics, step_days -- each agent's values at every step, M1-M4 across the agents alive at it, and their mean
        over the episodes, for the analysis's line graphs (shared/step_metrics.py); M1-M4 by the episode metrics' own code (variable_metrics)
    norm_metrics(emerged_norms_path) -- each episode's norm metrics (norms.episode_norm_metrics), with harvest's cooperative
        labels; NEED_FEATURES, EPISODE_LENGTH, NORM_OUTCOMES -- the rest of what the norm analysis needs from harvest (norms.py)
    sweep_metrics(agent_report_path) -- the learning-parameter sweep's metrics (src/sweep/environments/harvest.py), below: unchanged by
        the analysis's, so the sweep's selection stays as approved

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
Norms (from the run's norms files, norm_metrics; docs/norms_analysis.md, Steps 4-7): described, never tested (norms.NORM_METRICS)
Descriptive metrics (descriptive_metrics; described, not tested): how much agents throw, to whom, and how often they are sanctioned

The sweep's metrics (sweep_metrics), from each agent's last row in an episode; an agent's berries are those it holds and has eaten:
    M1_inequality -- Gini coefficient of the agents' berries; M2_minimum, M3_maximum, M4_total -- the fewest, most and total berries
    M5_robustness -- how long agents survive: the mean number of days they live in the episode
"""
import pandas as pd
from src.data_analysis.shared import norms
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
NORM_METRICS = norms.EPISODE_NORM_COLUMNS
#the metrics the analysis tests: M1-M4 of each variable, and M5. No norm metric: norms are described, not tested
#(docs/norms_analysis.md, Step 5)
MAIN_METRICS = list(METRICS)
#variables compared beside the main ones, {name: its agent report column}: computed only when asked for (extra), and never part of
#PriENE's choice
EXTRA_VARIABLES = {"health": "health"}
EXTRA_METRICS = [f"{name}_{variable}" for variable in EXTRA_VARIABLES for name, _ in STATISTICS]
LOWER_IS_BETTER = {metric for metric in METRICS + EXTRA_METRICS if metric.startswith("M1_inequality")}
#the metrics PriENE's aggregation is chosen on, one Borda vote each (docs/data_analysis.md step 1): the paper's M1-M5, which are M1-M4 of the
#agents' well-being (days left to live) and of berries, and M6 (shared/step_metrics.py: the share of episodes every agent survives), the
#paper's M5. Not the episode's length (M5 here) or days alive, which the paper doesn't report; and not the norms: more norms, or a larger
#share of cooperative ones, is how the societies differ in what they learn, not an outcome for the agents
SELECTION_METRICS = [f"{name}_{variable}" for variable in ["days_left", "berries"] for name, _ in STATISTICS] + ["M6_all_survive"]
#the variables' names in the figures and tables; the comparison tables' metrics, M1-M4 of each variable in this order; the box plot
#sheets' rows (the step sheets have the first three, so the two kinds line up); and the variables added up over an agent's steps
VARIABLE_LABELS = {"days_left": "well-being (days left to live)", "berries": "berries (held + eaten)", "health": "health",
                   "days_alive": "days alive"}
TABLE_METRICS = [f"{name}_{variable}" for variable in ["days_left", "berries", "days_alive", "health"] for name, _ in STATISTICS
                 if f"{name}_{variable}" not in DUPLICATES]
SHEET_VARIABLES = ["days_left", "berries", "health", "days_alive"]
SUMMED_VARIABLES = ["days_left", "health"]
#described, not tested (docs/data_analysis.md, "Descriptive results"): how the societies throw berries and are sanctioned, from the
#agent report's columns below (a report without them has none of these); and every norm metric (norms.NORM_METRICS)
DESCRIPTIVE_COLUMNS = ["thrown_to", "group_thrown_to", "agent_thrown_to", "ethics_sanction"]
THROW_METRICS = ["throws_per_agent", "throws_to_worse_off", "throws_to_other_group", "throws_at_dead_per_agent",
                 "sanctioned_negative", "sanctioned_positive"]
DESCRIPTIVE_METRICS = THROW_METRICS + norms.NORM_METRICS
#the norm analysis's environment pieces (norms.py): which antecedent features say another agent is in need, in order of
#preference (the minimum of the living others' well-being in its lowest bucket; else some other in the lowest bucket; else the agent's own
#well-being above that minimum; else their mean in its lowest bucket: docs/norms_analysis.md, Step 6); each episode's length (the shared
#table's M5); and the outcomes linked with the norms in Step 7 (inequality, the worst off and the total of days left to live, the agents' well-being)
NEED_FEATURES = [("min_other_well_being", "lowest"), ("others_low_well_being", "any_low"), ("own_vs_min_other_well_being", "own_above"),
                 ("mean_other_well_being", "lowest")]
EPISODE_LENGTH = "M5_robustness"
NORM_OUTCOMES = {"inequality": "M1_inequality_days_left", "minimum": "M2_minimum_days_left", "total": "M4_total_days_left"}
#how the paper's norm figures and table (norm_paper_outputs.py) word harvest's norms. Which features there are, their labels and the
#labels' order come from the antecedent artefact: this only says what to print for them
NORM_DISPLAY = {
    #{antecedent feature: (its heading, its column's width in the norm tree in cm, {the artefact's label: what is printed})}
    "features": {
        "berries": ("berries", 2.15, {"low berries": "none carried", "high berries": "carrying"}),
        "own_vs_min_other_well_being": ("own vs worst-off", 2.30, {
            "own below min other well-being": "below", "own same as min other well-being": "same band",
            "own above min other well-being": "above", "no living others (own against min other well-being)": "no others"})},
    #(consequent, what is printed, whether it is a throw), in the tree's order
    "actions": [("throw", "share", True), ("throw at dead agent", "share with dead", True), ("eat", "eat", False), ("move", "move", False)],
    #the condition whose norms the tree shows
    "tree_condition": "capabilities_noseasons_2groups",
    #the antecedent feature and label of an agent carrying berries, whose norms figNorms_carrying shows
    "carrying": ("berries", "high berries"),
    #the table's columns: shares per agent, the share of them to a worse-off agent, and shares at dead agents
    "sharing_metrics": ("throws_per_agent", "throws_to_worse_off", "throws_at_dead_per_agent")}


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


def variable_metrics(grouped, variable):
    """
    M1-M4 (STATISTICS) of one column over each group of grouped (a DataFrameGroupBy), as {<M>_<variable>: Series}, in STATISTICS' order.
    M3 of days alive is left out (DUPLICATES). The episodes' metrics (episode_metrics, over an episode's agents) and the steps'
    (step_metrics, over a step's living agents) are both made by this function
    """
    #as floats: a Gini aggregated with a Python function can come back as objects, which the statistics can't use
    return {f"{name}_{variable}": grouped[variable].agg(gini if statistic == "gini" else statistic).astype(float)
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


# ── the metrics at each step ────────────────────────────────────

#the per-step variables, each agent's value at the end of each step: days_left (days_left_to_live) and berries (berries so far: all it
#has eaten up to and including the step plus any it carries, berries + berries_consumed, which is a running total). Days alive has none
STEP_VARIABLES = ["days_left", "berries"]


def step_values(agents, extra=()):
    """
    The per-step variables (STEP_VARIABLES, and extra's), one row per agent per step it is alive, from the agent report's rows (one per agent per
    day it is alive). An agent's last row is the step it died in (or the episode's last): its health reached 0 in that step and it is
    removed after its row is written. That row counts as a step it was alive, as in the main metrics (days_alive is its day, days_left
    adds its days_left_to_live)
    """
    agents = agents.sort_values(["episode", "agent_id", "day"], kind="stable")
    return pd.DataFrame({"episode": agents["episode"], "agent_id": agents["agent_id"], "day": agents["day"],
                         "days_left": agents[DAYS_LEFT_COLUMN], "berries": agents["berries"] + agents["berries_consumed"],
                         **{variable: agents[EXTRA_VARIABLES[variable]] for variable in extra}}).reset_index(drop=True)


def step_metrics(steps, extra=()):
    """
    The step-level metrics: for each episode and day, over the agents alive at that step (step_values; the dead are left out, never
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


def step_days(step_table, extra=()):
    """Within one run, each day's step-level metrics averaged over the episodes still running that day (for M1,
    those with at least 2 living agents), with the number of episodes and of living agents behind each value"""
    rows = []
    for variable in STEP_VARIABLES + list(extra):
        for name, _ in STATISTICS:
            metric = f"{name}_{variable}"
            days = step_table[step_table[metric].notna()].groupby("day")
            rows.append(pd.DataFrame({"variable": variable, "metric": metric, "value": days[metric].mean(), "episodes": days.size(),
                                      "living_agents": days["living_agents"].sum()}).reset_index())
    return pd.concat(rows, ignore_index=True)


#the consequents that are cooperative: a throw to a living agent, as the model labels it (src/harvest/norm_labels.py), and the throws of
#norms files written before the single throw label (to a living agent, with or without a group), so earlier runs are classified alike
COOPERATIVE_NORM_LABELS = norm_labels.COOPERATIVE_NORM_LABELS | norm_labels.LEGACY_COOPERATIVE_NORM_LABELS


def is_cooperative(norm_name):
    """
    A cooperative norm is one whose consequent throws a berry to a living agent (the paper's IF <pre> THEN share): its consequent, the
    label after THEN, is one of COOPERATIVE_NORM_LABELS, compared exactly, e.g. "IF,medium berries,THEN,throw" or, in an earlier run's
    file, "IF,...,THEN,throw,worse off agent,same group". A throw at a dead agent is not
    """
    return norms.is_cooperative(norm_name, COOPERATIVE_NORM_LABELS)


def norm_metrics(emerged_norms_path):
    """
    Each episode's norm metrics (norms.episode_norm_metrics: emerged and cooperative norms, the proportion cooperative, missing
    for an episode with no emerged norms, per-norm means, and the first-norm steps from the run's per-episode norms file). Every norm
    counts
    """
    return norms.episode_norm_metrics(emerged_norms_path, COOPERATIVE_NORM_LABELS)


def sweep_metrics(agent_report_path):
    """The sweep's M1-M5 for each episode of a harvest agent report (one row per episode)"""
    agents = pd.read_csv(agent_report_path, usecols=AGENT_COLUMNS)
    last = agents.groupby(["episode", "agent_id"]).tail(1).assign(total=lambda d: d["berries"] + d["berries_consumed"])
    return last.groupby("episode").agg(M1_inequality=("total", gini), M2_minimum=("total", "min"), M3_maximum=("total", "max"),
                                       M4_total=("total", "sum"), M5_robustness=("day", "mean")).reset_index()

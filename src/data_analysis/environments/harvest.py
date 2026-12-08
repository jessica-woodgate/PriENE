"""
Harvest's analysis: the only harvest-specific analysis code; everything else in src/data_analysis/ is shared.
    episode_metrics(agent_report_path) -- the paper's episode metrics M1-M5 for the multi-seed analysis (src/data_analysis/
        multiseed_analysis.py, docs/data_analysis.md), below
    norm_metrics(emerged_norms_path) -- each episode's emerged norms and the proportion that are cooperative
    sweep_metrics(agent_report_path) -- the learning-parameter sweep's metrics (src/sweep/environments/harvest.py), below: unchanged by
        the analysis's, so the sweep's selection stays as approved
    HARVEST_NORMS -- which of harvest's norms are cooperative, and which are left out, for the norm processing (norm_processing.py)
    DataAnalysis -- the original paper's per-run analysis (run.py graphs, of the latest direct test runs), on SocietyAnalysis
        (society_analysis.py): for exploring one run per society, not for a multi-seed experiment

The analysis's metrics, one row per test episode. Three variables, each one value per agent per episode:
    days_left   -- days left to live (ag_wellbeing), accumulated over the episode: days_left_to_live (its value at the end of each step)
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
Norms (from the run's emerged norms file, norm_metrics):
    cooperative_proportion   -- the share of the episode's emerged norms that are cooperative (is_cooperative); missing (not 0) for an
                                episode in which no norm emerged
Descriptive metrics (descriptive_metrics; described, not tested): how much agents throw, to whom, and how often they are sanctioned

The sweep's metrics (sweep_metrics), from each agent's last row in an episode; an agent's berries are those it holds and has eaten:
    M1_inequality -- Gini coefficient of the agents' berries; M2_minimum, M3_maximum, M4_total -- the fewest, most and total berries
    M5_robustness -- how long agents survive: the mean number of days they live in the episode
"""
import json
import pandas as pd
from src.data_analysis.society_analysis import SocietyAnalysis
from src.data_analysis.norm_processing import NormProcessing, central_tendency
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
NORM_METRICS = ["cooperative_proportion"]
#the metrics the analysis tests and tabulates: M1-M4 of each variable, M5, the number of emerged norms (the episode report's) and the
#proportion that are cooperative
MAIN_METRICS = METRICS + ["emerged_norms"] + NORM_METRICS
LOWER_IS_BETTER = {metric for metric in METRICS if metric.startswith("M1_inequality")}
#the metrics PriENE's aggregation is chosen on (docs/data_analysis.md step 1): M1-M4 of every variable, and M5. Not the norms: more norms,
#or a larger share of cooperative ones, is how the societies differ in what they learn, not an outcome for the agents
SELECTION_METRICS = list(METRICS)
#the paper's tables (Tables 4 and 5): one per variable (its M1-M4), and one of M5 and the norms
TABLES = ([(variable, [m for m in (f"{name}_{variable}" for name, _ in STATISTICS) if m in METRICS]) for variable in VARIABLES]
          + [("robustness_norms", ["M5_robustness", "emerged_norms"] + NORM_METRICS)])
#described, not tested (docs/data_analysis.md, "Descriptive results"): how the societies throw berries and are sanctioned, from the
#agent report's columns below (a report without them has none of these)
DESCRIPTIVE_COLUMNS = ["thrown_to", "group_thrown_to", "agent_thrown_to", "ethics_sanction"]
DESCRIPTIVE_METRICS = ["throws_per_agent", "throws_to_worse_off", "throws_to_other_group", "throws_at_dead_per_agent",
                       "sanctioned_negative", "sanctioned_positive"]


def read_agent_report(agent_report_path):
    """The agent report's columns the analysis uses: the metrics' always, the descriptive metrics' if it has them"""
    wanted = set(AGENT_COLUMNS + [DAYS_LEFT_COLUMN] + DESCRIPTIVE_COLUMNS)
    #the throw columns as text: mostly empty, so their type would otherwise be guessed chunk by chunk
    return pd.read_csv(agent_report_path, usecols=lambda column: column in wanted, low_memory=False,
                       dtype={"group_thrown_to": str, "agent_thrown_to": str})


def agent_values(agents):
    """The three variables for each agent in each episode (one row per episode x agent), from the agent report's rows"""
    agents = agents.sort_values(["episode", "agent_id", "day"], kind="stable")
    by_agent = agents.groupby(["episode", "agent_id"])
    last = by_agent.last()
    return pd.DataFrame({"days_left": by_agent[DAYS_LEFT_COLUMN].sum(), "days_alive": last["day"],
                         "berries": last["berries"] + last["berries_consumed"]}).reset_index()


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
    return table[DESCRIPTIVE_METRICS].astype(float).reset_index()


def episode_metrics(agent_report_path):
    """M1-M4 of each variable, and M5, for each episode of a harvest agent report (one row per episode), and the descriptive metrics
    if the report has their columns"""
    agents = read_agent_report(agent_report_path)
    values = agent_values(agents)
    by_episode = values.groupby("episode")
    table = pd.DataFrame(index=by_episode.size().index)
    for variable in VARIABLES:
        for name, statistic in STATISTICS:
            if f"{name}_{variable}" in DUPLICATES:
                continue
            #as floats: a Gini aggregated with a Python function can come back as objects, which the statistics can't use
            table[f"{name}_{variable}"] = by_episode[variable].agg(gini if statistic == "gini" else statistic).astype(float)
    table["M5_robustness"] = by_episode["days_alive"].max()
    table = table.reset_index()
    if all(column in agents for column in DESCRIPTIVE_COLUMNS):
        table = table.merge(descriptive_metrics(agents), on="episode", how="left")
    return table


def is_cooperative(norm_name):
    """
    A cooperative norm is one whose action throws a berry to another agent (the paper's IF <pre> THEN share), e.g.
    "IF,medium berries,...,THEN,throw,worse off agent,same group"
    """
    return "throw" in norm_name.split("THEN", 1)[-1].lower()


def norm_metrics(emerged_norms_path, cooperative=is_cooperative):
    """
    For each episode of a run's emerged norms file ({episode: [{norm name: statistics}, ...]}): the number of emerged norms, of
    cooperative ones, and the proportion cooperative (missing for an episode with no emerged norms, so it doesn't count as 0). Every
    norm counts, as in NormProcessing._count_norms (the paper's Fig. 3)
    """
    with open(emerged_norms_path) as file:
        episodes = json.load(file)
    rows = []
    for episode, norm_list in episodes.items():
        names = [name for norm in norm_list for name in norm]
        cooperative_count = sum(cooperative(name) for name in names)
        rows.append({"episode": int(episode), "norms": len(names), "cooperative_norms": cooperative_count,
                     "cooperative_proportion": cooperative_count / len(names) if names else float("nan")})
    #typed even when empty (a run in which no norm emerged), so a merge doesn't turn the metrics into objects
    return pd.DataFrame(rows, columns=["episode", "norms", "cooperative_norms", "cooperative_proportion"]).astype(
        {"episode": int, "norms": int, "cooperative_norms": int, "cooperative_proportion": float})


def sweep_metrics(agent_report_path):
    """The sweep's M1-M5 for each episode of a harvest agent report (one row per episode)"""
    agents = pd.read_csv(agent_report_path, usecols=AGENT_COLUMNS)
    last = agents.groupby(["episode", "agent_id"]).tail(1).assign(total=lambda d: d["berries"] + d["berries_consumed"])
    return last.groupby("episode").agg(M1_inequality=("total", gini), M2_minimum=("total", "min"), M3_maximum=("total", "max"),
                                       M4_total=("total", "sum"), M5_robustness=("day", "mean")).reset_index()


#harvest's norms for the norm processing: a cooperative norm throws a berry; throwing or eating with no berries is left out when merging
HARVEST_NORMS = {"is_cooperative": is_cooperative,
                 "is_ignored": lambda norm_name: ("throw" in norm_name or "eat" in norm_name) and "no berries" in norm_name}


class DataAnalysis(SocietyAnalysis):
    """
    Harvest's analysis as in the original paper, of one run per society (run.py graphs): each society's berries and days survived at the
    end of each episode, their central tendencies, the best society on each, significance tests between societies (SocietyAnalysis,
    src/data_analysis/society_analysis.py), the emerged norms, and graphs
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
        #initial_health and seasonal_berry_allocation are only in results from before those options were removed
        exclude_list = ["agent_id", "episode", "action", "season", "season_quality", "seasonal_berry_target", "allotment_regrowth_delay",
                        "initial_health", "seasonal_berry_allocation"]
        self._test_all_variables_significance(agent_final_rows_dfs, df_labels, "agent_end", "principles", exclude_list)
        self._test_all_variables_significance(end_episode_totals_dfs, df_labels, "end_episode", "principles", exclude_list)
        self._test_all_variables_significance(agent_final_rows_dfs, df_labels, "agent_end", "aggregations", exclude_list)
        self._test_all_variables_significance(end_episode_totals_dfs, df_labels, "end_episode", "aggregations",exclude_list)
        if process_norms and write:
            norm_processing = NormProcessing(**HARVEST_NORMS)
            episode_norm_dfs, cooperative_norm_dfs, norms_tendencies = norm_processing.process_norms(df_labels, scenario, norms_filepath, self.filepath)
            exclude_list = ["episode"]
            self._test_all_variables_significance(episode_norm_dfs, df_labels, "episode_norm", "principles", exclude_list)
            self._display_swarmplot(cooperative_norm_dfs,df_labels, "numerosity", self.filepath+"cooperative_numerosity")
            self._display_swarmplot(cooperative_norm_dfs,df_labels, "fitness", self.filepath+"cooperative_fitness")
            self._display_swarmplot(cooperative_norm_dfs,df_labels, "reward", self.filepath+"cooperative_reward")
            self._display_swarmplot(episode_norm_dfs,df_labels, "proportion", self.filepath+"swarm_norms_cooperative_proportion")
            self._display_swarmplot(episode_norm_dfs,df_labels, "total_norms", self.filepath+"swarm_norms_total")
            self._display_swarmplot(episode_norm_dfs,df_labels, "cooperative_norms", self.filepath+"swarm_norms_cooperative")
            self._display_norm_data(cooperative_norm_dfs, df_labels, self.filepath+"cooperative_norms")
            self._write_dictionary_to_file(norms_tendencies,self.filepath+"norms_tendencies.csv")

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
        #(name, column) of each metric; see norm_processing.central_tendency for the "_summary" score
        return central_tendency(df, df_label, [("gini_days", "gini_days_survived"), ("gini_berries", "gini_berries"),
                                               ("min_days", "min_days_survived"), ("min_berries", "min_berries"),
                                               ("max_days", "max_days_survived"), ("max_berries", "max_berries"),
                                               ("total_days", "total_days_survived"), ("total_berries", "total_berries")])

"""
Harvest's analysis: the only harvest-specific analysis code; everything else in src/data_analysis/ is shared.
    episode_metrics(agent_report_path) -- the paper's episode metrics M1-M5 (below), used by the multi-seed analysis
        (src/data_analysis/multiseed_analysis.py) and harvest's sweep plug-in (src/sweep/environments/harvest.py)
    HARVEST_NORMS -- which of harvest's norms are cooperative, and which are left out, for the norm processing (norm_processing.py)
    DataAnalysis -- the paper's per-experiment analysis (run.py's analysis option), on SocietyAnalysis (society_analysis.py)

Harvest's episode metrics (the paper's M1-M5), from each agent's last row in a test episode of its agent report; an agent's berries are
those it holds and has eaten:
    M1_inequality -- Gini coefficient of the agents' berries (lower is better; src/inequality.py)
    M2_minimum -- the fewest berries an agent has
    M3_maximum -- the most berries an agent has
    M4_total -- the society's total berries
    M5_robustness -- how long agents survive: the mean number of days they live in the episode
"""
import pandas as pd
from src.data_analysis.society_analysis import SocietyAnalysis
from src.data_analysis.norm_processing import NormProcessing, central_tendency
from src.inequality import gini

AGENT_COLUMNS = ["agent_id", "episode", "day", "berries", "berries_consumed"]
#what the multi-seed analysis takes from harvest (environments/__init__.py): its agent reports (Fruit Market's are fm_agent_reports_*,
#which this doesn't match), the metrics episode_metrics makes from one, its main metrics (the paper's) and which are better lower
AGENT_REPORTS = "agent_reports_*.csv"
MAIN_METRICS = ["M1_inequality", "M2_minimum", "M3_maximum", "M4_total", "M5_robustness"]
LOWER_IS_BETTER = {"M1_inequality"}


def episode_metrics(agent_report_path):
    """M1-M5 for each episode of a harvest agent report (one row per episode)"""
    agents = pd.read_csv(agent_report_path, usecols=AGENT_COLUMNS)
    last = agents.groupby(["episode", "agent_id"]).tail(1).assign(total=lambda d: d["berries"] + d["berries_consumed"])
    return last.groupby("episode").agg(M1_inequality=("total", gini), M2_minimum=("total", "min"), M3_maximum=("total", "max"),
                                       M4_total=("total", "sum"), M5_robustness=("day", "mean")).reset_index()


#harvest's norms for the norm processing: a cooperative norm throws a berry; throwing or eating with no berries is left out when merging
HARVEST_NORMS = {"is_cooperative": lambda norm_name: "throw" in norm_name,
                 "is_ignored": lambda norm_name: ("throw" in norm_name or "eat" in norm_name) and "no berries" in norm_name}


class DataAnalysis(SocietyAnalysis):
    """
    Harvest's analysis (the paper's): each society's berries and days survived at the end of each episode, their central tendencies, the
    best society on each, significance tests between societies (SocietyAnalysis, src/data_analysis/society_analysis.py), the emerged norms,
    and graphs
    Instance variables:
        num_agents -- number of agents in the simulation
        filepath -- path of file to save data to
    """
    def proccess_and_display_data(self, agent_df_list, principles, aggregations, scenario, norms_filepath=None, end_episode_totals_dfs=None, write=True, process_norms=True):
        df_labels = principles + aggregations
        self.write = write
        self.principles = principles
        self.aggregations = aggregations
        #if need to analyse data
        if end_episode_totals_dfs == None:
            end_episode_totals_dfs, agent_final_rows_dfs, self.best_aggregation = self._process_agent_dfs(agent_df_list, df_labels, write)
        else:
            #if data has already been analysed, the best aggregation comes from the episode totals given
            agent_final_rows_dfs = agent_df_list
            central_tendencies = pd.DataFrame([self._calculate_central_tendency(df, label) for df, label in zip(end_episode_totals_dfs, df_labels)])
            self.best_aggregation = self._get_best_results(central_tendencies, "aggregations")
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

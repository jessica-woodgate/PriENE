import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from collections import Counter
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from patsy import PatsyError
from src.inequality import gini

#a test that can't be done on the data (too few rows, no variance, a name the formula can't read); other errors are bugs, and are raised
STATISTICS_ERRORS = (ValueError, ArithmeticError, np.linalg.LinAlgError, PatsyError)


def central_tendency(df, df_label, metrics):
    """
    {"df_label": df_label}, then for each (name, column) of metrics the column's mean, median and standard deviation across episodes, and
    its "_summary": (mean + median) - stdev, a single composite score that rewards a metric being centrally high while penalising it being
    spread out/inconsistent across episodes, used by SocietyAnalysis._get_best_results to rank societies on metrics where "more consistently
    high" should beat "occasionally very high but volatile". For outcomes only: norms are described, not ranked (docs/norms_analysis.md,
    Step 4)
    """
    tendency = {"df_label": df_label}
    for name, column in metrics:
        tendency[name+"_mean"] = df[column].mean()
        tendency[name+"_median"] = df[column].median()
        tendency[name+"_stdev"] = df[column].std()
        tendency[name+"_summary"] = (df[column].mean() + df[column].median()) - df[column].std()
    return tendency


class SocietyAnalysis():
    """
    What analysing societies' outcomes shares, whatever the environment: significance tests between societies (ANOVA, Tukey's HSD and
    Cohen's d), the Gini coefficient, ranking societies on their metrics' central tendencies, and the plots and tables they're shown
    in. An environment's analysis (src/data_analysis/environments/, e.g. harvest.py) subclasses it with its own metrics and graphs.
    Its significance tests (_perform_anova, _test_all_variables_significance) treat every episode as an independent replicate. They are
    valid only for one trained run per society. For a multi-seed experiment, such as harvest_final, the tests and effect sizes come from
    src/data_analysis/multiseed_analysis.py, which tests the runs (docs/data_analysis.md). Run on pooled episodes from several seeds,
    these tests find differences that aren't there. The plots and the Gini coefficient here are still fine for exploring one run.
    Instance variables:
        num_agents -- number of agents in the simulation
        filepath -- path of file to save data to
        principles, aggregations, best_aggregation, write -- set by the subclass's analysis before the shared methods use them
    """
    def __init__(self, num_agents, filepath):
        self.num_agents = num_agents
        self.filepath = filepath

    def _display_swarmplot(self, df_list, df_labels, column, filename):
        #combine the DataFrames and add labels; a missing value (e.g. the cooperative proportion of an episode with no norm) has no point
        combined_df = pd.concat([df.assign(label=label) for df, label in zip(df_list, df_labels)]).dropna(subset=[column])
        if combined_df.empty:
            print("no data for", column, "in any society, skipping", filename)
            return
        fig, ax = plt.subplots()
        #plot the swarm plot with reduced marker size
        sns.swarmplot(data=combined_df, x=column, y='label', ax=ax, size=2, hue='label', dodge=True, alpha=0.6)
        plt.xlabel(column)
        plt.ylabel('Society')
        plt.title('Swarm Plot of ' + column + ' by Society')
        plt.tight_layout()
        plt.savefig(str(filename).split()[0])
        plt.close(fig)

    def _display_norm_data(self, df_list, df_labels, filename):
        """Each society's norms (NormProcessing's merged norms, e.g. its cooperative ones) as one point: their mean fitness per holder
        against the mean share of the run's episodes they emerged in"""
        agg = pd.DataFrame({
            'society': df_labels,
            'fitness_per_holder': [df['mean_fitness_per_holder'].mean() for df in df_list],
            'episodes_share': [df['episodes_emerged_share'].mean() for df in df_list]
        })

        sns.scatterplot(data=agg, x='fitness_per_holder', y='episodes_share', hue='society', s=100)
        plt.title("Societies positioned by mean fitness per holder and share of episodes")
        plt.tight_layout()
        plt.savefig(str(filename+"_scatter").split()[0])
        plt.close()

    def _display_violin_plot_df_list(self, df_list, df_labels, column, filename, title, y_label):
        fig, ax = plt.subplots()
        combined_df = pd.concat([df.assign(label=label) for df, label in zip(df_list, df_labels)])
        colors = sns.color_palette("colorblind", n_colors=len(df_labels))
        sns.violinplot(
            data=combined_df,
            x="label",
            y=column,
            hue="label",
            palette=colors,
            ax=ax,
            legend=False,
        )

        plt.xlabel("Society")
        plt.ylabel(y_label)
        plt.title(title)
        plt.savefig(str(filename).split()[0])
        plt.close(fig)

    def _write_dictionary_to_file(self, dictionary, filepath):
        df = pd.DataFrame(dictionary)
        df.to_csv(filepath, index=False)
        return df

    def _calculate_gini(self, series):
        return gini(series)

    def _get_best_results(self, df, run_type, best_aggregation=None):
        best_results = []
        test_names = []
        test_name_column = df.columns[0]
        if run_type == "principles":
            df = df[df[test_name_column].isin(self.principles+[best_aggregation])]
        elif run_type == "aggregations":
            df = df[df[test_name_column].isin(self.aggregations)]
        for column in df.columns[1:]:
            if "gini" in column.lower() or "stdev" in column.lower():
                index = df[column].idxmin()
                type = "Minimum"
            else:
                index = df[column].idxmax()
                type = "Maximum"
            value = df.loc[index, column]
            test_name = df.loc[index, test_name_column]
            best_results.append({
                "Metric": column,
                "Test Name": test_name,
                "Value": value,
                "Type": type
            })
            test_names.append(test_name)
        most_common, tally = Counter(test_names).most_common(1)[0] #Find the most common test and the tally
        best_results.append({
                    "Metric": "most_common",
                    "Test Name": most_common,
                    "Value": tally,
                    "Type": np.nan
                })
        # Filter rows where Metric contains "summary"
        summary_rows = [row for row in best_results if "summary" in str(row["Metric"]).lower()]
        summary_test_names = [row["Test Name"] for row in summary_rows]
        # Get most common Test Name in summary rows
        if summary_test_names:
            most_common_best_summary, summary_tally = Counter(summary_test_names).most_common(1)[0]
        else:
            most_common_best_summary, summary_tally = None, 0
        best_results.append({
                    "Metric": "most_common_summary",
                    "Test Name": most_common_best_summary,
                    "Value": summary_tally,
                    "Type": np.nan
                })
        if self.write:
            self._write_dictionary_to_file(best_results,self.filepath+"best_results_"+run_type+".csv")
        return most_common_best_summary

    def _test_all_variables_significance(self, dfs, df_labels, df_type, agent_types, exclude_list):
        dfs, df_labels = self._extract_relevant_dfs(dfs, df_labels, agent_types)
        variables = dfs[0].columns
        variables = [var for var in variables if var not in exclude_list]
        #no results if no variable is numeric
        anova_table, tukey_results, anova, tukey = None, None, False, False
        for dependent_variable in variables:
            if not pd.api.types.is_numeric_dtype(dfs[0][dependent_variable]):
                #skip non-numeric variables
                continue
            anova_table, tukey_results, anova, tukey, cohens_results = self._perform_anova(dfs, df_labels, dependent_variable)
            if tukey and self.write:
                with open(self.filepath+agent_types+"_tukey_results_"+df_type+"_"+dependent_variable+".txt", "w") as f:
                    f.write(str(tukey_results.summary()))
                    f.write("\n      Effect Size - Cohen's D\n=========================================================\n")
                    f.write("\n"+str(cohens_results.to_string()))
        return anova_table, tukey_results, anova, tukey

    def _perform_anova(self, dfs, df_labels, dependent_variable):
        """
        Performs one-way ANOVA and post-hoc Tukey test
        Returns ANOVA table and Tukey results with cohen's d for effect size if successful
        """
        all_data = []
        for i, df in enumerate(dfs):
            temp_df = df[[dependent_variable]].copy()
            temp_df["society"] = df_labels[i]
            all_data.append(temp_df)
        combined_df = pd.concat(all_data, ignore_index=True)
        try:
            #ordinary least squares: dependent variable is predicted by society (which is a category)
            #fit linear regression model to data
            model = ols(f'{dependent_variable} ~ C(society)', data=combined_df).fit()
            #perform anova test based on fitted linear model, use type 2 sum of squares
            anova_table = sm.stats.anova_lm(model, typ=2)
        except STATISTICS_ERRORS as e:
            print(f"Exception during ANOVA test for {dependent_variable}: {e}")
            return None, None, False, False, None
        try:
            #perform Tukey's HSD post-hoc test used after a significant anova to determine which specific groups are significantly different
            tukey_results = pairwise_tukeyhsd(combined_df[dependent_variable], combined_df["society"], alpha=0.05)
            cohens_d_df = self._compute_pairwise_cohens_d(combined_df, dependent_variable)
            return anova_table, tukey_results, True, True, cohens_d_df
        except STATISTICS_ERRORS as e:
            print(f"Exception during post hoc test for {dependent_variable}: {e}")
            return anova_table, None, True, False, None

    def _compute_pairwise_cohens_d(self, combined_df, dependent_variable):
        groups = combined_df["society"].unique()
        cohens_d_results = []
        for i in range(len(groups)):
            for j in range(i+1, len(groups)):
                g1, g2 = groups[i], groups[j]
                x_series = combined_df[combined_df['society'] == g1][dependent_variable]
                y_series = combined_df[combined_df['society'] == g2][dependent_variable]
                cohens_d_results.append({
                    'group1': g1,
                    'group2': g2,
                    'cohens_d': self._cohens_d(x_series, y_series)
                })
        return pd.DataFrame(cohens_d_results)

    def _cohens_d(self, x_series, y_series):
        """
        Compute Cohen's d for two samples (works for unequal lengths).
        """
        nx, ny = len(x_series), len(y_series)
        mean_diff = x_series.mean() - y_series.mean()
        # pooled standard deviation
        s_pooled = np.sqrt(((nx - 1) * x_series.std(ddof=1) ** 2 + (ny - 1) * y_series.std(ddof=1) ** 2) / (nx + ny - 2))
        if s_pooled == 0:
            return 0.0  # avoid division by zero
        return mean_diff / s_pooled

    def _extract_relevant_dfs(self, dfs, df_labels, agent_types):
        if agent_types == "principles":
            principle_dfs = dfs[:len(self.principles)]
            best_aggregation_df = dfs[df_labels.index(self.best_aggregation)]
            relevant_dfs = principle_dfs + [best_aggregation_df]
            relevant_df_labels = self.principles + [self.best_aggregation]
        elif agent_types == "aggregations":
            relevant_dfs = dfs[-len(self.aggregations):]
            relevant_df_labels = self.aggregations
        assert len(relevant_dfs) == len(relevant_df_labels)
        return relevant_dfs, relevant_df_labels

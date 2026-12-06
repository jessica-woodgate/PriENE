import json
import pandas as pd

class NormProcessing():
    """
    NormProcessing reads the emerged-norms JSON files a run writes (one per society/agent_type; harvest's and Fruit Market's have the
    same format), and turns them into per-episode counts, merged/deduplicated norms across episodes, and central-tendency summaries
    used by DataAnalysis for graphing and significance testing. See process_norms for the overall pipeline.
    is_cooperative(norm_name) -- whether a norm is cooperative (harvest's: one that throws a berry, HARVEST_NORMS)
    is_ignored(norm_name) -- whether a norm is left out when norms are merged (harvest's: throwing or eating with no berries)
    """
    def __init__(self, is_cooperative, is_ignored=lambda norm_name: False):
        self.is_cooperative = is_cooperative
        self.is_ignored = is_ignored

    def process_norms(self, df_labels, scenario, norms_filepath, write_filepath):
        episode_norm_dfs = []
        cooperative_dfs = []
        norms_tendencies = []
        for label in df_labels:
            input_file = norms_filepath+label+"_emerged_norms.json"
            output_file = write_filepath+scenario+"_"+label+"_norms"
            episode_norm_data, cooperative_norms = self._process_society_norms(input_file, output_file)
            episode_norm_dfs.append(episode_norm_data)
            cooperative_dfs.append(cooperative_norms)
            norms_tendencies.append(self._calculate_norms_central_tendency(episode_norm_data, label))
        return episode_norm_dfs, cooperative_dfs, norms_tendencies

    def _process_society_norms(self, input_file, output_file):
        f = open(input_file)
        norm_data = json.load(f)
        #counts total norms, cooperative norms, and proportion of cooperative norms for each episode
        episode_norm_data = self._count_norms(norm_data, output_file)
        #merges norms repeated across episodes and writes unique norms to file
        merged_norms = self._merge_norms(norm_data, output_file)
        #looks at all the merged norms and collects data for the cooperative norms
        cooperative_norms = self._get_cooperative_norms(merged_norms, output_file)
        return episode_norm_data, cooperative_norms
    
    def _count_norms(self, data, output_file):
        df = {"episode": [],
                        "total_norms": [],
                        "cooperative_norms": [],
                        "proportion": [],
                        "reward": [],
                        "numerosity": [],
                        "fitness": []}
        for episode, rules in data.items():
            n_episode = str(episode)
            total_norms = len(rules)
            cooperative_norms = 0
            reward = 0
            numerosity = 0
            fitness = 0
            if total_norms != 0:
                cooperative_norms = 0
                for rule in rules:
                    for norm_name, norm_value in rule.items():
                        reward += norm_value["reward"]
                        numerosity += norm_value["numerosity"]
                        fitness += norm_value["fitness"]
                        if self.is_cooperative(norm_name):
                            cooperative_norms += 1
            df["episode"].append(n_episode)
            df["total_norms"].append(total_norms)
            df["cooperative_norms"].append(cooperative_norms)
            df["proportion"].append((cooperative_norms/total_norms)*100 if cooperative_norms > 0 and total_norms > 0 else 0)
            df["reward"].append(reward)
            df["numerosity"].append(numerosity)
            df["fitness"].append(fitness)
        df = pd.DataFrame(df)
        df.to_csv(output_file+"_emerged_norms_data.csv", index=False)
        return df
    
    def _get_cooperative_norms(self, data, output_file):
        cooperative_norms = []
        for norm_name, norm_value in data.items():
            if self.is_cooperative(norm_name):
                norm_data = {"norm": norm_name, "reward": norm_value["reward"], "numerosity": norm_value["numerosity"], "fitness": norm_value["fitness"], "num_instances_across_episodes": norm_value["num_instances_across_episodes"]}
                for held_field in ["total_days_held", "mean_days_held", "mean_first_day_held", "mean_last_day_held"]:
                    if held_field in norm_value:
                        norm_data[held_field] = norm_value[held_field]
                cooperative_norms.append(norm_data)
        if cooperative_norms:
            df = pd.DataFrame(cooperative_norms)
        else:
            #a society with no cooperative norms still gives a table with the expected columns
            df = pd.DataFrame(columns=["norm", "reward", "numerosity", "fitness", "num_instances_across_episodes"])
        df.to_csv(output_file+"_cooperative_data.csv",index=False)
        return df

    def _merge_norms(self,data,output_file):
        """
        Merges duplicates of norms into one dictionary
        Args:
            data: Norm base to remove duplicates from (dictionary).
            filename: The file to write the unique set of norms to.
            filter: Whether to filter the norms by fitness and number of instances.

        Returns:
            A dictionary containing the unique set of norms.
        """
        emerged_norms = {}
        for episode_number, episode_norms in data.items():
            #key is the episode number; value is the emerged norms from that episode
            for norm in episode_norms:
                for norm_name, norm_data in norm.items():
                    if self.is_ignored(norm_name):
                        continue
                    if norm_name not in emerged_norms.keys():
                        emerged_norms[norm_name] = {"reward": norm_data["reward"],
                                                    "numerosity": norm_data["numerosity"],
                                                    "fitness": norm_data["fitness"],
                                                    "adoption": norm_data["adoption"],
                                                    "num_instances_across_episodes": 1}
                    else:
                        emerged_norms[norm_name]["reward"] += norm_data["reward"]
                        emerged_norms[norm_name]["numerosity"] += norm_data["numerosity"]
                        emerged_norms[norm_name]["fitness"] += norm_data["fitness"]
                        emerged_norms[norm_name]["adoption"] += norm_data["adoption"]
                        emerged_norms[norm_name]["num_instances_across_episodes"] += 1
                    #held-day fields are only written by runs after emerged norm statistics stopped being summed every step
                    if "days_held" in norm_data:
                        self._merge_days_held(emerged_norms[norm_name], norm_data)
        for norm_value in emerged_norms.values():
            if "total_days_held" in norm_value:
                instances_held = norm_value.pop("instances_held")
                norm_value["mean_days_held"] = norm_value["total_days_held"] / instances_held
                norm_value["mean_first_day_held"] = norm_value.pop("sum_first_day_held") / instances_held
                norm_value["mean_last_day_held"] = norm_value.pop("sum_last_day_held") / instances_held
        emerged_norms = dict(sorted(emerged_norms.items(), key=lambda item: item[1]["fitness"], reverse=True))

        filename = output_file+"_merged.json"
        #written afresh: appending to an earlier analysis's file would leave two JSON documents in it
        with open(filename, "w") as file:
            file.write("\n")
            json.dump(emerged_norms, file, indent=4)
            file.write("\n")
        with open(output_file+"_merged_keys.txt", "w") as keys_file:
            keys_file.write("\n".join([key for key in emerged_norms.keys()]))
        with open(output_file+"_merged_cooperative_keys.txt", "w") as keys_file:
            for key in emerged_norms.keys():
                if self.is_cooperative(key):
                    keys_file.write(key+"\n")
        return emerged_norms
    
    def _merge_days_held(self, merged_norm, norm_data):
        """
        Accumulates when a norm was held in an episode into its merged entry; _merge_norms turns the
        sums into means across the episodes it emerged in
        """
        if "total_days_held" not in merged_norm:
            merged_norm.update({"total_days_held": 0, "instances_held": 0, "sum_first_day_held": 0, "sum_last_day_held": 0})
        merged_norm["total_days_held"] += norm_data["days_held"]
        merged_norm["instances_held"] += 1
        merged_norm["sum_first_day_held"] += norm_data["first_day_held"]
        merged_norm["sum_last_day_held"] += norm_data["last_day_held"]

    def _calculate_norms_central_tendency(self, df, df_label):
        columns = ["total_norms", "cooperative_norms", "proportion", "reward", "numerosity", "fitness"]
        return central_tendency(df, df_label, [(column, column) for column in columns])

def central_tendency(df, df_label, metrics):
    """
    {"df_label": df_label}, then for each (name, column) of metrics the column's mean, median and standard deviation across episodes, and
    its "_summary": (mean + median) - stdev, a single composite score that rewards a metric being centrally high while penalising it being
    spread out/inconsistent across episodes, used by DataAnalysis._get_best_results to rank societies on metrics where "more consistently
    high" should beat "occasionally very high but volatile"
    """
    tendency = {"df_label": df_label}
    for name, column in metrics:
        tendency[name+"_mean"] = df[column].mean()
        tendency[name+"_median"] = df[column].median()
        tendency[name+"_stdev"] = df[column].std()
        tendency[name+"_summary"] = (df[column].mean() + df[column].median()) - df[column].std()
    return tendency
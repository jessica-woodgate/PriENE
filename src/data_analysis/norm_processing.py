import json
import pandas as pd

NAN = float("nan")
#_count_norms' table, one row per episode (<output>_emerged_norms_data.csv); every column but the counts is missing in an episode with no norm
EPISODE_COLUMNS = ["episode", "total_norms", "cooperative_norms", "cooperative_proportion", "mean_reward_per_use", "mean_adoption",
                   "mean_fitness_per_holder"]
#each merged norm's statistics (_merge_norms), and the cooperative table's columns after "norm" (_get_cooperative_norms)
MERGED_FIELDS = ["episodes_emerged", "episodes_emerged_share", "mean_reward_per_use", "mean_adoption", "mean_fitness_per_holder"]
#written only from norms files whose norms carry days_held (runs since emerged norm statistics stopped being summed every step)
DAYS_HELD_FIELDS = ["total_days_held", "mean_days_held", "mean_first_day_held", "mean_last_day_held"]
#written only from norms files whose norms carry active holding (days_active, steps_held: docs/norms_analysis.md, Step 2)
ACTIVE_FIELDS = ["mean_active_share", "mean_steps_held_per_holder"]


def _ratio(numerator, denominator):
    """numerator / denominator, missing (not 0, not an error) when there is nothing to divide by"""
    return numerator / denominator if denominator else NAN


def merge_episode_norms(data, run_episodes=None, is_ignored=lambda norm_name: False):
    """
    Each norm of a norms file's episodes ({episode: [{norm name: statistics}, ...]}) merged over the episodes it emerged in (ignored
    norms left out), sorted (merged_order), without writing anything: NormProcessing._merge_norms writes it, and the multi-seed
    analysis's norm content (norm_analysis.py) reads it per run. run_episodes is the run's number of episodes (default len(data): every
    episode is a key of the file, [] when no norm emerged). A statistic missing from a norm's entry is missing (NaN) in its means
        episodes_emerged -- the number of episodes it emerged in
        episodes_emerged_share -- that as a share of the run's episodes, all of them counted, including those with no norm
        mean_reward_per_use -- Σ reward / Σ numerosity over those episodes: each use counts once, whichever episode it was in
        mean_adoption -- its mean adoption over those episodes
        mean_fitness_per_holder -- the mean over those episodes of fitness / adoption
        total_days_held, mean_days_held, mean_first_day_held, mean_last_day_held -- when it was held (_merge_days_held), if the file says
        mean_active_share -- the mean over those episodes of days_active / days_held, how far it was kept up; mean_steps_held_per_holder
            -- of steps_held / adoption, the steps each holder actively held it (active_holding), if the file says
    """
    sums = {}
    for episode_norms in data.values():
        #key is the episode number; value is the emerged norms from that episode
        for norm in episode_norms:
            for norm_name, norm_data in norm.items():
                if is_ignored(norm_name):
                    continue
                merged = sums.setdefault(norm_name, {"episodes_emerged": 0, "reward": 0, "numerosity": 0, "adoption": 0,
                                                     "fitness_per_holder": 0})
                merged["episodes_emerged"] += 1
                for key in ["reward", "numerosity", "adoption"]:
                    merged[key] += norm_data.get(key, NAN)
                merged["fitness_per_holder"] += _ratio(norm_data.get("fitness", NAN), norm_data.get("adoption", NAN))
                #held-day fields are only written by runs after emerged norm statistics stopped being summed every step
                if "days_held" in norm_data:
                    _merge_days_held(merged, norm_data)
                if "days_active" in norm_data:
                    active = merged.setdefault("active", [])
                    active.append(active_holding(norm_data))
    run_episodes = len(data) if run_episodes is None else run_episodes
    merged_norms = {norm_name: _merged_statistics(merged, run_episodes) for norm_name, merged in sums.items()}
    return dict(sorted(merged_norms.items(), key=merged_order))


def _merged_statistics(merged, run_episodes):
    """A merged norm's entry (MERGED_FIELDS, then DAYS_HELD_FIELDS and ACTIVE_FIELDS if recorded) from its sums over its episodes"""
    episodes = merged["episodes_emerged"]
    statistics = {"episodes_emerged": episodes, "episodes_emerged_share": _ratio(episodes, run_episodes),
                  "mean_reward_per_use": _ratio(merged["reward"], merged["numerosity"]),
                  "mean_adoption": merged["adoption"] / episodes, "mean_fitness_per_holder": merged["fitness_per_holder"] / episodes}
    if "total_days_held" in merged:
        instances_held = merged["instances_held"]
        statistics["total_days_held"] = merged["total_days_held"]
        statistics["mean_days_held"] = merged["total_days_held"] / instances_held
        statistics["mean_first_day_held"] = merged["sum_first_day_held"] / instances_held
        statistics["mean_last_day_held"] = merged["sum_last_day_held"] / instances_held
    if "active" in merged:
        for i, field in enumerate(ACTIVE_FIELDS):
            statistics[field] = sum(values[i] for values in merged["active"]) / len(merged["active"])
    return statistics


def active_holding(norm_data):
    """An emerged norm's (active share, steps held per holder) in an episode: days_active / days_held, and steps_held / adoption; missing
    for a norm written before active holding was recorded"""
    return (_ratio(norm_data.get("days_active", NAN), norm_data.get("days_held", NAN)),
            _ratio(norm_data.get("steps_held", NAN), norm_data.get("adoption", NAN)))


def merged_order(item):
    """The merged norms' sort key: most episodes first, then highest reward per use (a missing one last), then the norm's name"""
    norm_name, statistics = item
    reward = statistics["mean_reward_per_use"]
    return (-statistics["episodes_emerged"], -reward if reward == reward else float("inf"), norm_name)


def _merge_days_held(merged_norm, norm_data):
    """
    Accumulates when a norm was held in an episode into its merged entry; merge_episode_norms turns the
    sums into means across the episodes it emerged in
    """
    if "total_days_held" not in merged_norm:
        merged_norm.update({"total_days_held": 0, "instances_held": 0, "sum_first_day_held": 0, "sum_last_day_held": 0})
    merged_norm["total_days_held"] += norm_data["days_held"]
    merged_norm["instances_held"] += 1
    merged_norm["sum_first_day_held"] += norm_data["first_day_held"]
    merged_norm["sum_last_day_held"] += norm_data["last_day_held"]


class NormProcessing():
    """
    NormProcessing reads the emerged-norms JSON files a run writes (one per society/agent_type; harvest's and Fruit Market's have the
    same format: {episode: [{norm name: statistics}, ...]}, every episode listed, with [] when no norm emerged), and describes them: per
    episode (_count_norms) and per norm across the run's episodes (_merge_norms), for DataAnalysis's plots of one run. Norms are described,
    not tested (docs/norms_analysis.md, Step 5), so nothing here feeds a significance test or a ranking of societies.
    A norm's statistics are the society's totals on the last step it was held: reward and numerosity summed over the agents holding it,
    fitness likewise, and adoption, how many agents held it. The sums mostly measure how many agents held a norm, so they are reported as
    per-norm means (docs/norms_analysis.md, Step 4): reward per use (reward / numerosity), and fitness per holder (fitness / adoption).
    is_cooperative(norm_name) -- whether a norm is cooperative (harvest's: one that throws a berry, HARVEST_NORMS)
    is_ignored(norm_name) -- whether a norm is left out when norms are merged (harvest's: throwing or eating with no berries)
    """
    def __init__(self, is_cooperative, is_ignored=lambda norm_name: False):
        self.is_cooperative = is_cooperative
        self.is_ignored = is_ignored

    def process_norms(self, df_labels, scenario, norms_filepath, write_filepath):
        """Each society's per-episode table and cooperative norms table (_process_society_norms), in df_labels' order"""
        episode_norm_dfs = []
        cooperative_dfs = []
        for label in df_labels:
            input_file = norms_filepath+label+"_emerged_norms.json"
            output_file = write_filepath+scenario+"_"+label+"_norms"
            episode_norm_data, cooperative_norms = self._process_society_norms(input_file, output_file)
            episode_norm_dfs.append(episode_norm_data)
            cooperative_dfs.append(cooperative_norms)
        return episode_norm_dfs, cooperative_dfs

    def _process_society_norms(self, input_file, output_file):
        with open(input_file) as file:
            norm_data = json.load(file)
        #counts total norms, cooperative norms, and proportion of cooperative norms for each episode
        episode_norm_data = self._count_norms(norm_data, output_file)
        #merges norms repeated across episodes and writes unique norms to file
        merged_norms = self._merge_norms(norm_data, output_file)
        #looks at all the merged norms and collects data for the cooperative norms
        cooperative_norms = self._get_cooperative_norms(merged_norms, output_file)
        return episode_norm_data, cooperative_norms

    def _count_norms(self, data, output_file):
        """
        One row per episode, in the file's order (EPISODE_COLUMNS), written to <output_file>_emerged_norms_data.csv:
            total_norms, cooperative_norms -- the episode's emerged norms, and how many are cooperative (every norm counts, ignored or not)
            cooperative_proportion -- cooperative_norms / total_norms, a fraction
            mean_reward_per_use -- the society's mean shaped reward per use of the episode's norms: Σ reward / Σ numerosity over them
            mean_adoption -- the mean number of agents holding a norm
            mean_fitness_per_holder -- the mean over norms of fitness / adoption
        The last four are missing in an episode in which no norm emerged: it has no proportion, so it counts neither as 0% nor as 100%
        (docs/norms_analysis.md, Step 4). A run's proportion is the ratio of its summed counts, which multiseed_analysis computes
        """
        rows = []
        for episode, rules in data.items():
            norms = [norm_value for rule in rules for norm_value in rule.values()]
            names = [norm_name for rule in rules for norm_name in rule]
            cooperative_norms = sum(1 for norm_name in names if self.is_cooperative(norm_name))
            rows.append({"episode": str(episode), "total_norms": len(norms), "cooperative_norms": cooperative_norms,
                         "cooperative_proportion": _ratio(cooperative_norms, len(norms)),
                         "mean_reward_per_use": _ratio(sum(norm["reward"] for norm in norms), sum(norm["numerosity"] for norm in norms)),
                         "mean_adoption": _ratio(sum(norm["adoption"] for norm in norms), len(norms)),
                         "mean_fitness_per_holder": _ratio(sum(norm["fitness"] / norm["adoption"] for norm in norms), len(norms))})
        #typed even when empty, so the plots and any merge see numbers
        df = pd.DataFrame(rows, columns=EPISODE_COLUMNS).astype(
            {column: float for column in EPISODE_COLUMNS[3:]} | {"total_norms": int, "cooperative_norms": int})
        df.to_csv(output_file+"_emerged_norms_data.csv", index=False)
        return df

    def _get_cooperative_norms(self, data, output_file):
        """The merged norms (_merge_norms) that are cooperative, in its order: norm, then MERGED_FIELDS and any DAYS_HELD_FIELDS
        and ACTIVE_FIELDS"""
        cooperative_norms = []
        for norm_name, norm_value in data.items():
            if self.is_cooperative(norm_name):
                norm_data = {"norm": norm_name, **{field: norm_value[field] for field in MERGED_FIELDS}}
                for held_field in DAYS_HELD_FIELDS + ACTIVE_FIELDS:
                    if held_field in norm_value:
                        norm_data[held_field] = norm_value[held_field]
                cooperative_norms.append(norm_data)
        if cooperative_norms:
            df = pd.DataFrame(cooperative_norms)
        else:
            #a society with no cooperative norms still gives a table with the expected columns
            df = pd.DataFrame(columns=["norm"] + MERGED_FIELDS)
        df.to_csv(output_file+"_cooperative_data.csv",index=False)
        return df

    def _merge_norms(self,data,output_file):
        """
        Merges each norm's episodes into one entry (merge_episode_norms: ignored norms left out), written to <output_file>_merged.json
        with its key lists. Sorted by episodes_emerged, then mean_reward_per_use, both highest first, then by name, so the order never
        depends on the file's
        Args:
            data: Norm base to remove duplicates from (dictionary).
            output_file: The path prefix the unique set of norms is written to (_merged.json and its key lists).

        Returns:
            A dictionary containing the unique set of norms.
        """
        emerged_norms = merge_episode_norms(data, is_ignored=self.is_ignored)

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

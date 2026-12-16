"""
Merging a norms file's episodes: each norm's statistics over the episodes it emerged in (merge_episode_norms), and how far it was actively
held (active_holding). The same for every environment, as their norms files have the same format; shared/norms.py reads them per run
"""
NAN = float("nan")
#written only from norms files whose norms carry active holding (days_active, steps_held: docs/norms_analysis.md, Step 2)
ACTIVE_FIELDS = ["mean_active_share", "mean_steps_held_per_holder"]


def _ratio(numerator, denominator):
    """numerator / denominator, missing (not 0, not an error) when there is nothing to divide by"""
    return numerator / denominator if denominator else NAN


def merge_episode_norms(data, run_episodes=None):
    """
    Each norm of a norms file's episodes ({episode: [{norm name: statistics}, ...]}) merged over the episodes it emerged in, sorted
    (merged_order), without writing anything: the norm analysis's content (shared/norms.py) reads it per run. run_episodes is the run's
    number of episodes (default len(data): every episode is a key of the file, [] when no norm emerged). A statistic missing from a
    norm's entry is missing (NaN) in its means. A norm's statistics are the society's totals on the last step it was held, summed over
    the agents holding it, so they mostly measure how many held it: they are reported per use and per holder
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
    """A merged norm's entry from its sums over its episodes, in merge_episode_norms' order: the days held and active holding only if
    recorded"""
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

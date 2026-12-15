"""
The norm analysis of a multi-seed experiment (docs/norms_analysis.md, Steps 4-7), shared by every environment. Every norm metric is
described, never tested: no norm metric is in MAIN_METRICS, so none reaches contrasts.csv, selection.csv or any other test, and nothing
here computes a p-value. The training seed is the unit of replication, so societies are described by their runs' means.

An environment's analysis module (src/data_analysis/environments/) gives only what is its own:
    COOPERATIVE_NORM_LABELS -- the consequents that are cooperative (and, for Harvest, LEGACY_COOPERATIVE_NORM_LABELS, old files' throws)
    NEED_FEATURES -- [(antecedent feature name, rule)], in order of preference: the first the antecedent chose says "someone is in need"
        (NEED_RULES)
    EPISODE_LENGTH -- the shared table's column holding each episode's length (for norms_per_100_steps and Step 7)
    NORM_OUTCOMES -- {"inequality", "minimum", "total": the outcome metric linked with the norms in Step 7}

What is computed (multiseed_analysis.analyse_norms writes it, into analysis_shared/):
    Step 4. episode_norm_metrics: each episode's norm metrics, from a run's emerged norms file and its per-episode norms file;
        run_cooperative_proportion: each run's cooperative proportion as a ratio of sums
    Step 5. emergence_curves: per run, the Kaplan-Meier share of episodes in which a norm (a cooperative norm) had emerged by each step,
        censored at norm_window_end; emergence_across_seeds, emergence_medians, emergence_summary; norm_consistency
    Step 6. norm_content: each run's norms (merged over its episodes) and each episode's need-based flag; norms_across_seeds (norms.csv);
        NeedClassifier and norm_classes (norm_classes.csv)
    Step 7. run_level_table and norm_outcome_correlations (Spearman's rho over runs: association, not cause, and no p-values);
        episode_comparison (within each run, episodes with and without a need-based cooperative norm)
    summary_lines: summary.md's norms section, which describes differences with intervals and consistency counts
"""
import json
import os

import numpy as np
import pandas as pd

from src.agent.modules.norms_module import antecedent_of, consequent_of
from src.antecedent import count_low_label
from src.data_analysis.norm_processing import active_holding, merge_episode_norms

NAN = float("nan")
EMERGED_NORMS_SUFFIX = "_emerged_norms.json"
#written beside the emerged norms by runs since Phase 3 (SocietyModel.NORM_EPISODES_SUFFIX)
NORM_EPISODES_SUFFIX = "_norm_episodes.csv"
TIMING_COLUMNS = ["first_norm_step", "first_cooperative_step", "norm_window_end"]
#each episode's norm metrics (episode_norm_metrics), merged into the episode table (episodes.csv): the counts, then the means over norms
COUNT_COLUMNS = ["emerged_norms", "cooperative_norms", "any_cooperative"]
MEAN_COLUMNS = ["mean_reward_per_use", "mean_adoption", "mean_active_share", "mean_steps_held_per_holder"]
EPISODE_NORM_COLUMNS = COUNT_COLUMNS + ["cooperative_proportion"] + MEAN_COLUMNS + TIMING_COLUMNS
#the norm metrics described per run (per_seed.csv, across_seeds.csv) and in summary.md: every episode metric but the episode's own
#cooperative proportion, norms_per_100_steps, and the run's cooperative proportion (a ratio of sums, RUN_LEVEL_METRICS)
NORM_METRICS = COUNT_COLUMNS + ["cooperative_proportion", "norms_per_100_steps"] + MEAN_COLUMNS + TIMING_COLUMNS
#metrics whose run value is not a mean over episodes: computed per run (run_cooperative_proportion). episodes.csv keeps each episode's
#cooperative_proportion, but it is never averaged into a run's
RUN_LEVEL_METRICS = ["cooperative_proportion"]
#the emergence curves' kinds: (kind, the episode's first step of that kind of norm)
EMERGENCE_KINDS = [("any norm", "first_norm_step"), ("cooperative norm", "first_cooperative_step")]
#a curve's median: the first step at which at least this share of episodes had a norm
MEDIAN_SHARE = 0.5
#the need-based classes of a cooperative norm (Step 6), in norm_classes.csv's column order
CLASSES = ["need-based", "need-based, self-costly", "not need-based", "not need-based, self-costly", "unclassified"]
NEED_BASED = {"need-based", "need-based, self-costly"}
CLASS_COLUMNS = {name: name.replace("-", "_").replace(", ", "_").replace(" ", "_") for name in CLASSES}
ALL_COOPERATIVE = "all cooperative"
#Step 7's pairs: (norm metric, the outcomes it is linked with, a note to read with it)
NORM_OUTCOME_PAIRS = [("need_based_share", ["inequality", "minimum"], ""),
                      ("any_cooperative", ["inequality", "minimum", "total"], ""),
                      ("cooperative_norms", ["inequality", "minimum", "total"],
                       "counts grow with episode length: read against total outcomes beside norms_per_100_steps and the episode length")]
#Step 7's episode-level comparison uses outcomes that don't grow with episode length
EPISODE_OUTCOMES = ["inequality", "minimum"]
#the feature that says the neediest other is in need; any other need feature conditions sharing on need, but not on the neediest
NEEDIEST_FEATURE = "min_other_well_being"
#the feature that compares the agent with the neediest other: need relative to the agent's own well-being (the own_above rule)
COMPARED_WITH_NEEDIEST = "own_vs_min_other_well_being"
RUN_KEYS = ["test_condition", "society", "training_seed"]


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else NAN


# ── Step 4: per episode, and the run's cooperative proportion ────

def is_cooperative(norm_name, labels):
    """Whether a norm is cooperative: its consequent (the label after THEN) is one of labels, compared exactly"""
    return consequent_of(norm_name) in labels


def norm_consequent(name, value):
    """A norm's consequent: the field its norms file stores beside its name, or, in a file written before that, the label after THEN"""
    return value.get("consequent") or consequent_of(name)


def norm_episodes_path(emerged_norms_path):
    """The per-episode norms file written beside an emerged norms file"""
    base = emerged_norms_path[:-len(EMERGED_NORMS_SUFFIX)] if emerged_norms_path.endswith(EMERGED_NORMS_SUFFIX) else emerged_norms_path
    return base + NORM_EPISODES_SUFFIX


def episode_norm_metrics(emerged_norms_path, cooperative_labels):
    """
    One row per episode of a run's emerged norms file ({episode: [{norm name: statistics}, ...]}, every episode listed) (Step 4):
        emerged_norms, cooperative_norms -- the episode's norms, and how many have a cooperative consequent (cooperative_labels)
        any_cooperative -- 1 if at least one is cooperative, else 0
        cooperative_proportion -- cooperative_norms / emerged_norms; missing in an episode with no norm (never averaged into a run's:
            run_cooperative_proportion)
        mean_reward_per_use -- Σ reward / Σ numerosity over the episode's norms; mean_adoption -- mean holders per norm (missing with none)
        mean_active_share -- the mean over norms of days_active / days_held: how far norms were kept up, not only reached;
            mean_steps_held_per_holder -- of steps_held / adoption (missing with none, and for a run written before they were recorded)
        first_norm_step, first_cooperative_step, norm_window_end -- from the run's per-episode norms file (<filepath>_norm_episodes.csv),
            missing for a run written before it existed
    """
    with open(emerged_norms_path) as file:
        episodes = json.load(file)
    rows = []
    for episode, norm_list in episodes.items():
        entries = [(name, value) for norm in norm_list for name, value in norm.items()]
        cooperative = sum(1 for name, value in entries if norm_consequent(name, value) in cooperative_labels)
        active = [active_holding(value) for _, value in entries]
        rows.append({"episode": int(episode), "emerged_norms": len(entries), "cooperative_norms": cooperative,
                     "any_cooperative": int(cooperative > 0), "cooperative_proportion": _ratio(cooperative, len(entries)),
                     "mean_reward_per_use": _ratio(sum(value.get("reward", NAN) for _, value in entries),
                                                   sum(value.get("numerosity", NAN) for _, value in entries)),
                     "mean_adoption": _ratio(sum(value.get("adoption", NAN) for _, value in entries), len(entries)),
                     "mean_active_share": _ratio(sum(share for share, _ in active), len(entries)),
                     "mean_steps_held_per_holder": _ratio(sum(steps for _, steps in active), len(entries))})
    means = ["cooperative_proportion"] + MEAN_COLUMNS
    #typed even when empty (a run in which no episode was written), so a merge doesn't turn the metrics into objects
    table = pd.DataFrame(rows, columns=["episode"] + COUNT_COLUMNS + means).astype(
        {"episode": int, **{c: int for c in COUNT_COLUMNS}, **{c: float for c in means}})
    timing_path = norm_episodes_path(emerged_norms_path)
    if os.path.exists(timing_path):
        timing = pd.read_csv(timing_path, usecols=["episode"] + TIMING_COLUMNS).astype({c: float for c in TIMING_COLUMNS})
        table = table.merge(timing, on="episode", how="left")
    else:
        for column in TIMING_COLUMNS:
            table[column] = NAN
    return table[["episode"] + EPISODE_NORM_COLUMNS]


def run_cooperative_proportion(table):
    """
    Each run's cooperative proportion as a ratio of sums (Step 4): Σ cooperative_norms / Σ emerged_norms over its test episodes, as
    per_seed.csv rows (metric cooperative_proportion, its value in mean; episodes is the number of episodes with at least one norm). An
    episode with no norm adds 0 to both sums. A run in which no norm emerged has no value, and no row. It has no within-run spread
    """
    columns = RUN_KEYS[:1] + ["metric"] + RUN_KEYS[1:] + ["mean", "median", "sd", "episodes"]
    if not {"cooperative_norms", "emerged_norms"} <= set(table.columns):
        return pd.DataFrame(columns=columns).astype({"mean": float, "median": float, "sd": float, "episodes": int})
    rows = table[table["cooperative_norms"].notna() & table["emerged_norms"].notna()]
    sums = rows.groupby(RUN_KEYS).agg(cooperative=("cooperative_norms", "sum"), total=("emerged_norms", "sum"),
                                      episodes=("emerged_norms", lambda norms: int((norms > 0).sum()))).reset_index()
    sums = sums[sums["total"] > 0]
    return pd.DataFrame({"test_condition": sums["test_condition"], "metric": "cooperative_proportion", "society": sums["society"],
                         "training_seed": sums["training_seed"], "mean": sums["cooperative"] / sums["total"], "median": NAN, "sd": NAN,
                         "episodes": sums["episodes"]}, columns=columns).reset_index(drop=True).astype(
                             {"mean": float, "median": float, "sd": float, "episodes": int})


# ── Step 5: emergence curves, and consistency ────────────────────

def kaplan_meier(times, events, horizon):
    """
    The share of episodes in which a norm had emerged by each step 0..horizon (1 - the Kaplan-Meier survival): times is each episode's
    step of first emergence (events true) or its censoring step (false, no norm by its norm_window_end). An episode censored at c is at
    risk up to and including step c, then leaves the calculation rather than counting as a failure. Returns step, share, at_risk
    """
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=bool)
    share = np.zeros(horizon + 1)
    at_risk = np.zeros(horizon + 1, dtype=int)
    at_risk[0] = len(times)
    survival = 1.0
    for step in range(1, horizon + 1):
        risk = int((times >= step).sum())
        emerged = int((events & (times == step)).sum())
        if risk:
            survival *= 1 - emerged / risk
        share[step], at_risk[step] = 1 - survival, risk
    return pd.DataFrame({"step": np.arange(horizon + 1), "share": share, "at_risk": at_risk})


def emergence_curves(table, horizon=None):
    """
    Each run's emergence curves (Step 5), one per kind (EMERGENCE_KINDS): kaplan_meier over its episodes, an episode with no norm of
    that kind censored at its norm_window_end. Episodes without a norm_window_end (runs before the per-episode norms file) are left out.
    horizon -- the last step drawn; default the largest norm_window_end in the table (the episode length, e.g. 200 in Harvest's final
    runs). Columns: test_condition, society, training_seed, kind, step, share, at_risk, episodes
    """
    columns = RUN_KEYS + ["kind", "step", "share", "at_risk", "episodes"]
    if "norm_window_end" not in table:
        return pd.DataFrame(columns=columns)
    data = table[table["norm_window_end"].notna()]
    if data.empty:
        return pd.DataFrame(columns=columns)
    horizon = int(data["norm_window_end"].max()) if horizon is None else int(horizon)
    curves = []
    for (condition, society, seed), run in data.groupby(RUN_KEYS, sort=True):
        for kind, column in EMERGENCE_KINDS:
            first = run[column]
            curve = kaplan_meier(first.where(first.notna(), run["norm_window_end"]), first.notna(), horizon)
            curves.append(curve.assign(test_condition=condition, society=society, training_seed=seed, kind=kind, episodes=len(run)))
    return pd.concat(curves, ignore_index=True)[columns]


def emergence_across_seeds(curves):
    """Each society's curve per condition and kind: the mean over its runs' curves, and their range (the band)"""
    return (curves.groupby(["test_condition", "society", "kind", "step"])["share"]
            .agg(mean="mean", min="min", max="max", seeds="count").reset_index())


def emergence_medians(curves):
    """Each run's median step to a first norm of each kind: the first step its curve reaches MEDIAN_SHARE, or not reached (missing),
    with the share reached by the last step drawn (horizon)"""
    rows = []
    for (condition, society, seed, kind), curve in curves.groupby(RUN_KEYS + ["kind"], sort=True):
        reached = curve[curve["share"] >= MEDIAN_SHARE]
        last = curve.loc[curve["step"].idxmax()]
        rows.append({"test_condition": condition, "society": society, "training_seed": seed, "kind": kind,
                     "median_step": float(reached["step"].min()) if len(reached) else NAN, "reached": bool(len(reached)),
                     "horizon": int(last["step"]), "share_by_horizon": float(last["share"])})
    return pd.DataFrame(rows, columns=RUN_KEYS + ["kind", "median_step", "reached", "horizon", "share_by_horizon"])


def emergence_summary(medians):
    """Per society, condition and kind, over its runs: how many reached the median, the mean and range of their median steps, and the
    mean and range of the share reached by the horizon"""
    rows = []
    for (condition, society, kind), group in medians.groupby(["test_condition", "society", "kind"], sort=True):
        reached = group[group["reached"]]["median_step"]
        rows.append({"test_condition": condition, "society": society, "kind": kind, "seeds": len(group), "seeds_reached": len(reached),
                     "median_step_mean": reached.mean() if len(reached) else NAN, "median_step_min": reached.min() if len(reached) else NAN,
                     "median_step_max": reached.max() if len(reached) else NAN, "horizon": int(group["horizon"].max()),
                     "share_by_horizon_mean": group["share_by_horizon"].mean(), "share_by_horizon_min": group["share_by_horizon"].min(),
                     "share_by_horizon_max": group["share_by_horizon"].max()})
    return pd.DataFrame(rows, columns=["test_condition", "society", "kind", "seeds", "seeds_reached", "median_step_mean", "median_step_min",
                                       "median_step_max", "horizon", "share_by_horizon_mean", "share_by_horizon_min",
                                       "share_by_horizon_max"])


def norm_consistency(seed_means):
    """For each ordered pair of societies, per condition and norm metric: in how many training seeds A's run mean was higher than B's
    (a_higher), and equal (ties). Higher, not better: norm metrics have no better direction"""
    rows = []
    for (condition, metric), group in seed_means.groupby(["test_condition", "metric"], sort=True):
        wide = group.pivot(index="training_seed", columns="society", values="mean")
        for a in sorted(wide.columns):
            for b in sorted(wide.columns):
                if a == b:
                    continue
                pair = wide[[a, b]].dropna()
                rows.append({"test_condition": condition, "metric": metric, "society_a": a, "society_b": b, "seeds": len(pair),
                             "a_higher": int((pair[a] > pair[b]).sum()), "ties": int((pair[a] == pair[b]).sum())})
    return pd.DataFrame(rows, columns=["test_condition", "metric", "society_a", "society_b", "seeds", "a_higher", "ties"])


# ── Step 6: norm content and the need-based classification ───────

#how a feature's label says "someone is in need": its lowest bucket (a summary of others' well-being, e.g. the minimum); any other than
#none in the lowest bucket (count_low); above its lowest bucket (a count of players in need, e.g. Fruit Market's hungry_players_nearby);
#or, for a comparison of own well-being with others', own above theirs: need relative to the agent, which needn't be the lowest bucket
NEED_RULES = ("lowest", "any_low", "above_lowest", "own_above")


class NeedClassifier:
    """
    Classifies a cooperative norm as conditioned on need or not (Step 6) from its antecedent's labels, read with the chosen antecedent
    (the artefact, antecedent.json, that the runs' norms config named). A norm's antecedent is "IF," then one label per feature, in the
    artefact's order. The norms file's antecedent_labels field gives the labels; a file written before it has them read from the name,
    matched against each feature's vocabulary (longest first), so a label with a comma in it still parses.
        need -- the first of the environment's NEED_FEATURES the antecedent chose, with its rule (NEED_RULES); None if it chose none
        own -- the own well-being feature, if chosen: a norm used while the agent's own well-being is in its lowest bucket is self-costly
    A norm whose antecedent doesn't parse (another antecedent, e.g. the legacy one), or with no need feature, is unclassified
    """
    def __init__(self, record, need_features):
        self.features = record["features"]
        names = [spec["name"] for spec in self.features]
        self.need = next(((names.index(name), rule) for name, rule in need_features if name in names), None)
        self.need_feature = names[self.need[0]] if self.need else None
        self.own = names.index("own_well_being") if "own_well_being" in names else None
        self._vocabularies = [sorted(spec["vocabulary"], key=len, reverse=True) for spec in self.features]

    @classmethod
    def load(cls, path, need_features):
        with open(path) as file:
            return cls(json.load(file), need_features)

    def labels(self, norm_name):
        """The antecedent's label of each feature, or None if it isn't this antecedent's"""
        antecedent = antecedent_of(norm_name)
        if antecedent == "IF" and not self.features:
            return []
        if not antecedent.startswith("IF,"):
            return None
        rest, labels = antecedent[3:], []
        for i, vocabulary in enumerate(self._vocabularies):
            last = i == len(self._vocabularies) - 1
            label = next((label for label in vocabulary if (rest == label if last else rest.startswith(label + ","))), None)
            if label is None:
                return None
            labels.append(label)
            rest = rest[len(label) + 1:]
        return labels

    def _in_need(self, labels):
        index, rule = self.need
        spec, label = self.features[index], labels[index]
        if rule == "lowest":
            return label == spec["labels"][0]
        if rule == "any_low":
            return label != count_low_label(spec, 0)
        if rule == "own_above":
            #comparison_labels are own below, same as and above the others'
            return label == spec["comparison_labels"][2]
        return label in spec["labels"][1:]

    def _recorded(self, labels):
        """A norms file's antecedent_labels, or None if they aren't this antecedent's"""
        known = len(labels) == len(self.features) and all(label in spec["vocabulary"] for label, spec in zip(labels, self.features))
        return labels if known else None

    def classify(self, norm_name, recorded_labels=None):
        """One of CLASSES. recorded_labels: the norm's antecedent_labels field, if its norms file has it"""
        if self.need is None:
            return "unclassified"
        labels = self.labels(norm_name) if recorded_labels is None else self._recorded(recorded_labels)
        if labels is None:
            return "unclassified"
        need = "need-based" if self._in_need(labels) else "not need-based"
        costly = self.own is not None and labels[self.own] == self.features[self.own]["labels"][0]
        return need + (", self-costly" if costly else "")


BY_RUN_COLUMNS = RUN_KEYS + ["norm", "consequent", "cooperative", "need_class", "episodes_emerged", "episodes_emerged_share",
                             "mean_reward_per_use", "mean_adoption", "mean_fitness_per_holder", "mean_days_held", "mean_first_day_held",
                             "mean_last_day_held", "mean_active_share", "mean_steps_held_per_holder"]


def norm_content(runs, classifier=None):
    """
    Every run's norms (Step 6), read once: runs is [{"test_condition", "society", "training_seed", "path" (its emerged norms file),
    "cooperative_labels" (None if its environment isn't known), and optionally "max_episode": only episodes up to it are read (the
    sensitivity comparison's, src/data_analysis/norm_sensitivity.py)}]. Returns
        by_run -- one row per run and norm (BY_RUN_COLUMNS): merged over the run's episodes (norm_processing.merge_episode_norms), its
            consequent, whether it is cooperative, and its need class (cooperative norms only, with a classifier)
        runs -- the runs read (RUN_KEYS, episodes)
        episodes -- with a classifier that has a need feature: each episode's need_based_emerged (1 if a need-based cooperative norm
            emerged in it, else 0)
    """
    by_run, read, flags = [], [], []
    for run in sorted(runs, key=lambda r: (r["test_condition"], r["society"], r["training_seed"], r["path"])):
        with open(run["path"]) as file:
            episodes = json.load(file)
        if run.get("max_episode") is not None:
            episodes = {key: value for key, value in episodes.items() if int(key) <= run["max_episode"]}
        ids = {key: run[key] for key in RUN_KEYS}
        read.append({**ids, "episodes": len(episodes)})
        labels = run["cooperative_labels"]
        classes = {}
        #a norm's fields are the same in every episode it emerged in
        recorded = {name: value for norm_list in episodes.values() for norm in norm_list for name, value in norm.items()}
        for name, statistics in merge_episode_norms(episodes).items():
            consequent = norm_consequent(name, recorded[name])
            cooperative = None if labels is None else consequent in labels
            if cooperative and classifier is not None:
                classes[name] = classifier.classify(name, recorded[name].get("antecedent_labels"))
            by_run.append({**ids, "norm": name, "consequent": consequent, "cooperative": cooperative,
                           "need_class": classes.get(name, ""), **statistics})
        if classifier is not None and classifier.need is not None:
            for episode, norm_list in episodes.items():
                names = [name for norm in norm_list for name in norm]
                flags.append({**ids, "episode": int(episode),
                              "need_based_emerged": int(any(classes.get(name) in NEED_BASED for name in names))})
    return {"by_run": pd.DataFrame(by_run, columns=BY_RUN_COLUMNS).reindex(columns=BY_RUN_COLUMNS),
            "runs": pd.DataFrame(read, columns=RUN_KEYS + ["episodes"]),
            "episodes": pd.DataFrame(flags, columns=RUN_KEYS + ["episode", "need_based_emerged"])}


def norms_across_seeds(content):
    """
    norms.csv (Step 6): per society, condition and norm, the training seeds it emerged in, and the median over the society's runs in
    the condition of the share of a run's episodes it emerged in (0 for a run it never emerged in), with its consequent, whether it is
    cooperative and its need class; and active_share, how far it was kept up once it emerged: the mean over the runs it emerged in of
    their mean_active_share (missing in runs from before it was recorded). Sorted by condition, society, seeds (most first), then the norm
    """
    by_run, runs = content["by_run"], content["runs"]
    columns = ["society", "test_condition", "norm", "seeds", "median_share", "active_share", "consequent", "cooperative", "need_class"]
    if by_run.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    run_counts = runs.groupby(["test_condition", "society"]).size()
    for (condition, society, norm), group in by_run.groupby(["test_condition", "society", "norm"], sort=True):
        shares = group["episodes_emerged_share"].tolist()
        shares += [0.0] * (int(run_counts[(condition, society)]) - len(shares))
        first = group.iloc[0]
        rows.append({"society": society, "test_condition": condition, "norm": norm, "seeds": group["training_seed"].nunique(),
                     "median_share": float(np.median(shares)), "active_share": group["mean_active_share"].astype(float).mean(),
                     "consequent": first["consequent"], "cooperative": first["cooperative"], "need_class": first["need_class"]})
    return pd.DataFrame(rows, columns=columns).sort_values(["test_condition", "society", "seeds", "norm"],
                                                           ascending=[True, True, False, True], ignore_index=True)


def _class_counts(norms):
    """Counts of norms in each class (CLASS_COLUMNS), and the share of the classified ones that are need-based"""
    counts = {CLASS_COLUMNS[name]: int((norms["need_class"] == name).sum()) for name in CLASSES}
    classified = len(norms) - counts["unclassified"]
    need = counts[CLASS_COLUMNS["need-based"]] + counts[CLASS_COLUMNS["need-based, self-costly"]]
    return {"norms": len(norms), **counts, "need_based_share": _ratio(need, classified)}


def norm_classes(content):
    """
    The need-based classification of cooperative norms (Step 6), one row per consequent and one for all cooperative norms:
        by_seed -- per run: its distinct cooperative norms in each class, and the share of the classified ones that are need-based
        classes (norm_classes.csv) -- per society and condition: the distinct cooperative norms that emerged in any of its runs, in each
            class, the share need-based, and the mean and range across its runs of their own shares
    """
    cooperative = content["by_run"][content["by_run"]["cooperative"] == True]  # noqa: E712 (None means unknown, not False)
    by_seed, classes = [], []
    for keys, group in cooperative.groupby(RUN_KEYS, sort=True):
        for consequent, norms in [(ALL_COOPERATIVE, group)] + list(group.groupby("consequent", sort=True)):
            by_seed.append({**dict(zip(RUN_KEYS, keys)), "consequent": consequent, **_class_counts(norms)})
    by_seed = pd.DataFrame(by_seed)
    for (condition, society), group in cooperative.groupby(["test_condition", "society"], sort=True):
        for consequent, norms in [(ALL_COOPERATIVE, group)] + list(group.groupby("consequent", sort=True)):
            runs = by_seed[(by_seed["test_condition"] == condition) & (by_seed["society"] == society) & (by_seed["consequent"] == consequent)]
            shares = runs["need_based_share"]
            classes.append({"test_condition": condition, "society": society, "consequent": consequent,
                            **_class_counts(norms.drop_duplicates("norm")), "seeds": len(runs),
                            "run_share_mean": shares.mean(), "run_share_min": shares.min(), "run_share_max": shares.max()})
    return {"by_seed": by_seed, "classes": pd.DataFrame(classes)}


# ── Step 7: norms and outcomes ───────────────────────────────────

def run_level_table(seed_means, need_shares=None):
    """One row per run (RUN_KEYS), a column per metric's run value (per_seed.csv's mean), and need_based_share from norm_classes'
    by_seed (all cooperative norms), if given"""
    wide = seed_means.pivot_table(index=RUN_KEYS, columns="metric", values="mean").reset_index().rename_axis(columns=None)
    if need_shares is not None and len(need_shares):
        shares = need_shares[need_shares["consequent"] == ALL_COOPERATIVE][RUN_KEYS + ["need_based_share"]]
        wide = wide.merge(shares, on=RUN_KEYS, how="left")
    return wide


def spearman(x, y):
    """Spearman's rho (Pearson's correlation of the ranks, ties averaged); missing with fewer than 3 points or a constant variable"""
    pair = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(pair) < 3 or pair["x"].nunique() < 2 or pair["y"].nunique() < 2:
        return NAN
    return float(pair["x"].rank().corr(pair["y"].rank()))


def _direction(rho):
    return "" if rho != rho else ("positive" if rho > 0 else ("negative" if rho < 0 else "none"))


def norm_outcome_correlations(wide, outcomes):
    """
    Step 7, run level: for each condition and pair (NORM_OUTCOME_PAIRS; outcomes maps inequality, minimum and total to the
    environment's outcome metrics), Spearman's rho over all runs (mostly differences between societies), and within each society over
    its runs (differences between its trained networks: with 5 points, read only its direction). Association, not cause; no p-values
    """
    rows = []
    for condition, group in wide.groupby("test_condition", sort=True):
        for norm_metric, kinds, note in NORM_OUTCOME_PAIRS:
            for kind in kinds:
                outcome = outcomes.get(kind)
                if norm_metric not in group or outcome not in group:
                    continue
                scopes = [("all runs", group)] + list(group.groupby("society", sort=True))
                for scope, runs in scopes:
                    rho = spearman(runs[norm_metric], runs[outcome])
                    rows.append({"test_condition": condition, "norm_metric": norm_metric, "outcome": outcome, "outcome_kind": kind,
                                 "scope": scope, "runs": int(runs[[norm_metric, outcome]].dropna().shape[0]), "spearman_rho": rho,
                                 "direction": _direction(rho), "note": note})
    return pd.DataFrame(rows, columns=["test_condition", "norm_metric", "outcome", "outcome_kind", "scope", "runs", "spearman_rho",
                                       "direction", "note"])


def episode_comparison(episodes, group_metric, outcomes, length):
    """
    Step 7, episode level: within each run, the mean outcome of episodes in which group_metric is 1 (a need-based cooperative norm
    emerged; any cooperative norm if the norms couldn't be classified) and of those in which it is 0, their difference, and both groups'
    mean episode length (longer episodes give norms more time to emerge, and episodes that go well keep agents alive). outcomes are
    metrics that don't grow with episode length. Returns by_run, and by_society: the mean and range over runs of the differences
    """
    by_run = []
    data = episodes[episodes[group_metric].notna()]
    for keys, run in data.groupby(RUN_KEYS, sort=True):
        with_norm, without = run[run[group_metric] == 1], run[run[group_metric] == 0]
        for outcome in outcomes:
            if outcome not in run:
                continue
            mean_with, mean_without = with_norm[outcome].mean(), without[outcome].mean()
            by_run.append({**dict(zip(RUN_KEYS, keys)), "group_metric": group_metric, "outcome": outcome, "episodes_with": len(with_norm),
                           "episodes_without": len(without), "mean_with": mean_with, "mean_without": mean_without,
                           "difference": mean_with - mean_without,
                           "length_with": with_norm[length].mean() if length in run else NAN,
                           "length_without": without[length].mean() if length in run else NAN})
    by_run = pd.DataFrame(by_run, columns=RUN_KEYS + ["group_metric", "outcome", "episodes_with", "episodes_without", "mean_with",
                                                      "mean_without", "difference", "length_with", "length_without"])
    by_society = (by_run.dropna(subset=["difference"]).groupby(["test_condition", "society", "group_metric", "outcome"], sort=True)
                  .agg(seeds=("difference", "size"), difference_mean=("difference", "mean"), difference_min=("difference", "min"),
                       difference_max=("difference", "max"), length_with_mean=("length_with", "mean"),
                       length_without_mean=("length_without", "mean")).reset_index())
    return by_run, by_society


# ── summary.md's norms section ────────────────────────────────────

def _number(value):
    return "–" if value != value else f"{value:.3g}"


def _interval(row):
    return f"{_number(row['mean'])} [{_number(row['t_ci_low'])}, {_number(row['t_ci_high'])}]"


def summary_lines(levels, consistency, norms, emergence=None, classes=None, need_feature=None, outcomes=None, seeds=None):
    """
    Markdown lines of summary.md's norms section. Differences are described with each society's mean of its run means, the 95%
    t-interval of that mean across training seeds, and consistency counts (in how many seeds one society's run mean was higher); never
    as significant, since no norm metric is tested
    levels -- across_seeds.csv's rows of the norm metrics; consistency -- norm_consistency; norms -- norms.csv; emergence --
    emergence_summary; classes -- norm_classes' classes; need_feature -- the antecedent feature that says someone is in need (None:
    not classified); outcomes -- norm_outcome_correlations; seeds -- {(condition, society): seeds analysed}
    """
    lines = ["## Norms (described, not tested)", "",
             "Each society's mean of its run means, with the 95% t-interval of that mean across training seeds in brackets "
             "(across_seeds.csv also has the bootstrap interval); consistency counts say in how many training seeds one society's run "
             "mean was higher than another's (norm_consistency.csv). No norm metric is tested: these describe how the societies' norms "
             "differ, and how consistently across trained networks. cooperative_proportion is each run's ratio of sums (its cooperative "
             "norms over all its norms), so an episode with no norm counts neither as 0% nor at all. The first-step metrics are means "
             "over the episodes that had such a norm; the emergence curves, below, account for those that didn't.", ""]
    #norm_window_end is when the norm window closed (the episode's length, or earlier with too few agents alive): context for the
    #first-step metrics, not a result, so it stays in across_seeds.csv but not here
    metrics = [m for m in NORM_METRICS if m in set(levels["metric"]) and m != "norm_window_end"]
    for condition, group in levels[levels["metric"].isin(metrics)].groupby("test_condition", sort=True):
        lines += [f"### {condition}", ""]
        table = (group.assign(cell=group.apply(_interval, axis=1)).pivot(index="society", columns="metric", values="cell")
                 .reindex(columns=metrics).dropna(axis=1, how="all").fillna("").rename_axis(columns=None).reset_index())
        lines += ["| " + " | ".join(table.columns) + " |", "|" + "|".join("---" for _ in table.columns) + "|"]
        lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in table.itertuples(index=False)] + [""]
        for metric in metrics:
            rows = group[group["metric"] == metric]
            if len(rows) < 2:
                continue
            if rows["mean"].nunique() == 1:
                lines.append(f"- {metric}: the same in every society, {_number(rows['mean'].iloc[0])}.")
                continue
            top = rows.sort_values(["mean", "society"], ascending=[False, True]).iloc[0]
            pairs = consistency[(consistency["test_condition"] == condition) & (consistency["metric"] == metric)
                                & (consistency["society_a"] == top["society"])]
            counts = ", ".join(f"{r.society_b} in {r.a_higher}/{r.seeds}" + (f" ({r.ties} equal)" if r.ties else "")
                               for r in pairs.itertuples())
            lines.append(f"- {metric}: highest {top['society']}, {_interval(top)}; its run mean was higher than: {counts or 'no other'}.")
        lines.append("")
        if emergence is not None and len(emergence):
            timing = emergence[emergence["test_condition"] == condition]
            if len(timing):
                horizon = int(timing["horizon"].max())
                lines += [f"Emergence (Kaplan-Meier per run, censored at norm_window_end; median step to the first norm, over the runs "
                          f"whose curve reached {MEDIAN_SHARE:.0%}; the share of episodes with one by step {horizon} otherwise):", ""]
                for row in timing.itertuples():
                    reached = (f"median step {_number(row.median_step_mean)} (range {_number(row.median_step_min)}-"
                               f"{_number(row.median_step_max)}) in {row.seeds_reached} of {row.seeds} seeds"
                               if row.seeds_reached else f"median not reached in any of {row.seeds} seeds")
                    rest = (f"; not reached in {row.seeds - row.seeds_reached}" if 0 < row.seeds_reached < row.seeds else "")
                    lines.append(f"- {row.society}, {row.kind}: {reached}{rest}; share by step {horizon} {_number(row.share_by_horizon_mean)} "
                                 f"(range {_number(row.share_by_horizon_min)}-{_number(row.share_by_horizon_max)})")
                lines.append("")
        if classes is not None and len(classes):
            rows = classes[(classes["test_condition"] == condition) & (classes["consequent"] == ALL_COOPERATIVE)]
            if len(rows):
                says = "own above" if need_feature == COMPARED_WITH_NEEDIEST else "in need"
                lines += [f"Cooperative norms conditioned on need ({need_feature} {says}; norm_classes.csv):", ""]
                for row in rows.itertuples():
                    lines.append(f"- {row.society}: {row.need_based + row.need_based_self_costly} of {row.norms} distinct cooperative "
                                 f"norms need-based ({row.need_based_self_costly} self-costly); runs' shares mean "
                                 f"{_number(row.run_share_mean)} (range {_number(row.run_share_min)}-{_number(row.run_share_max)})")
                lines.append("")
        if outcomes is not None and len(outcomes):
            rows = outcomes[(outcomes["test_condition"] == condition) & (outcomes["scope"] == "all runs")]
            if len(rows):
                lines += ["Norms and outcomes over all runs (Spearman's rho; association, not cause; norm_outcomes.csv also has each "
                          "society's own direction):", ""]
                lines += [f"- {r.norm_metric} and {r.outcome}: rho {_number(r.spearman_rho)} over {r.runs} runs"
                          + (f" ({r.note})" if r.note else "") for r in rows.itertuples()]
                lines.append("")
    if classes is None and need_feature is None:
        lines += ["Cooperative norms were not classified by need: no antecedent artefact was given (--antecedent), or it chose no "
                  "feature that says someone is in need, in which case sharing is not conditioned on others' well-being.", ""]
    elif need_feature == COMPARED_WITH_NEEDIEST:
        lines += ["Need-based here means the acting agent was better off than the neediest other (its own well-being in a higher bucket). "
                  "Need is relative to the agent: the neediest other needn't be in the lowest bucket. \"Not need-based\" means the agent was "
                  "level with the neediest other or worse off, which includes both being badly off. Self-costly sharing can't be told apart "
                  "unless the antecedent also has own_well_being.", ""]
    elif need_feature is not None and need_feature != NEEDIEST_FEATURE:
        lines += [f"The antecedent didn't choose {NEEDIEST_FEATURE}, so sharing is not conditioned on the neediest other: need-based here "
                  f"means {need_feature} said someone was in need.", ""]
    if len(norms):
        lines += ["Norms that emerged in every seed, by society and condition (norms.csv):", ""]
        for (condition, society), group in norms.groupby(["test_condition", "society"], sort=True):
            count = (seeds or {}).get((condition, society), int(group["seeds"].max()))
            everywhere = group[group["seeds"] >= count]
            lines.append(f"- {condition}, {society}: {len(everywhere)} of {len(group)} norms emerged in all {count} seeds")
        lines.append("")
    return lines


# ── plots ─────────────────────────────────────────────────────────

def _society_styles(societies):
    """The societies' colours and line styles, as the trajectories draw them (multiseed_analysis.trajectory_plots): four hues, solid
    for the societies that aren't aggregations and dashed (and triangles) for the aggregations"""
    from src.data_analysis import multiseed_analysis as msa
    ordered = msa.ordered_societies(societies)
    principles = [s for s in ordered if s in msa.SOCIETY_ORDER[:4]]
    others = [s for s in ordered if s not in principles]
    styles = {**{s: (msa.TRAJECTORY_HUES[i % 4], "-", "o") for i, s in enumerate(principles)},
              **{s: (msa.TRAJECTORY_HUES[i % 4], "--", "^") for i, s in enumerate(others)}}
    return ordered, styles


def _plain(axes):
    axes.grid(color="#e6e6e6", linewidth=0.6)
    axes.set_axisbelow(True)
    for side in ["top", "right"]:
        axes.spines[side].set_visible(False)
    axes.tick_params(labelsize=8)


def emergence_plots(across, out):
    """emergence/<condition>.png: a panel per kind, a line per society (the mean of its runs' curves) and a band (their range)"""
    from src.data_analysis import multiseed_analysis as msa
    from matplotlib.lines import Line2D
    plt = msa._pyplot()
    os.makedirs(os.path.join(out, "emergence"), exist_ok=True)
    societies, styles = _society_styles(across["society"].unique())
    for condition, data in across.groupby("test_condition", sort=True):
        figure, grid = plt.subplots(1, len(EMERGENCE_KINDS), figsize=(12, 4.5), sharey=True, squeeze=False)
        for axes, (kind, _) in zip(grid[0], EMERGENCE_KINDS):
            panel = data[data["kind"] == kind]
            for society in societies:
                rows = panel[panel["society"] == society].sort_values("step")
                if rows.empty:
                    continue
                colour, line, _ = styles[society]
                axes.plot(rows["step"], rows["mean"], color=colour, linestyle=line, linewidth=1.6)
                axes.fill_between(rows["step"], rows["min"], rows["max"], color=colour, alpha=0.10, linewidth=0)
            axes.axhline(MEDIAN_SHARE, color="#999999", linewidth=0.8, linestyle=":")
            axes.set_title(f"first {kind}", fontsize=10)
            axes.set_xlabel("step of the episode", fontsize=9)
            axes.set_ylim(0, 1)
            _plain(axes)
        grid[0][0].set_ylabel("share of episodes with one", fontsize=9)
        handles = [Line2D([], [], color=styles[s][0], linestyle=styles[s][1], linewidth=1.8, label=s) for s in societies]
        figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.86, 0.9), fontsize=8, frameon=False,
                      title="solid: not aggregations\ndashed: aggregations", title_fontsize=8, alignment="left")
        figure.suptitle(f"{condition}: emergence of norms (description, not tested)", fontsize=11)
        figure.text(0.01, 0.015, "Kaplan-Meier per run, an episode with none censored at its norm_window_end (the end, or when fewer than "
                                 "the minimum agents were alive). Line: mean of the runs' curves; band: their range across training "
                                 "seeds; dotted: 50%.", fontsize=7.5, color="#555555")
        figure.tight_layout(rect=(0, 0.05, 0.86, 0.95))
        figure.savefig(os.path.join(out, "emergence", f"{condition}.png"), dpi=110)
        plt.close(figure)


def norm_outcome_plots(wide, correlations, outcomes, out):
    """norm_outcomes/<condition>_<norm metric>.png: a panel per outcome, one point per run, coloured (and shaped) by society, with
    Spearman's rho over all runs in the panel's title"""
    from src.data_analysis import multiseed_analysis as msa
    from matplotlib.lines import Line2D
    plt = msa._pyplot()
    os.makedirs(os.path.join(out, "norm_outcomes"), exist_ok=True)
    societies, styles = _society_styles(wide["society"].unique())
    for condition, group in wide.groupby("test_condition", sort=True):
        for norm_metric, kinds, note in NORM_OUTCOME_PAIRS:
            present = [outcomes[k] for k in kinds if outcomes.get(k) in group]
            if norm_metric not in group or not present or group[norm_metric].isna().all():
                continue
            figure, grid = plt.subplots(1, len(present), figsize=(4.2 * len(present) + 2, 4), squeeze=False)
            for axes, outcome in zip(grid[0], present):
                for society in societies:
                    runs = group[group["society"] == society]
                    colour, _, marker = styles[society]
                    axes.scatter(runs[norm_metric], runs[outcome], s=36, color=colour, marker=marker, edgecolors="white", linewidths=0.8)
                rho = correlations[(correlations["test_condition"] == condition) & (correlations["norm_metric"] == norm_metric)
                                   & (correlations["outcome"] == outcome) & (correlations["scope"] == "all runs")]["spearman_rho"]
                axes.set_title(f"{outcome}\nrho over all runs {_number(rho.iloc[0]) if len(rho) else '–'}", fontsize=9)
                axes.set_xlabel(norm_metric, fontsize=9)
                _plain(axes)
            handles = [Line2D([], [], color=styles[s][0], marker=styles[s][2], linestyle="", markersize=7, label=s) for s in societies]
            figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.86, 0.9), fontsize=8, frameon=False, title="one point per run",
                          title_fontsize=8, alignment="left")
            figure.suptitle(f"{condition}: {norm_metric} and outcomes (association, not cause)", fontsize=11)
            if note:
                figure.text(0.01, 0.015, note, fontsize=7.5, color="#555555")
            figure.tight_layout(rect=(0, 0.05, 0.86, 0.93))
            figure.savefig(os.path.join(out, "norm_outcomes", f"{condition}_{norm_metric}.png"), dpi=110)
            plt.close(figure)

"""
The earlier paper's significance testing (Woodgate & Ajmeri 2025, JAIR, "Principled Agents", Section 3), run on a multi-seed
experiment's test episodes next to the current analysis, to show how the conclusions change. FOR COMPARISON ONLY: the procedure treats
every test episode as an independent replicate, which with several trained runs per society finds differences that aren't there
(docs/data_analysis.md, "Comparison with the earlier paper's procedure (supplement)"). The current analysis
(src/data_analysis/multiseed_analysis.py) is the one used for inference, and nothing here changes it.

    python -m src.data_analysis.legacy_analysis configs/experiments/harvest_final.yaml

reads the current analysis's results on the original metrics in its folder (multiseed_analysis.analysis_folder: <experiment
folder>/analysis/, or its analysis_1/ if it has one; read_original: analysis_shared/ and analysis_agent_totals/'s episodes.csv, the
episode-level metrics, and per_seed.csv; analysis_agent_totals/selection.csv, the PriENE chosen in each condition; and PriENE's
contrasts, priene_contrasts.csv) and writes into that folder's analysis_legacy/:
    legacy_anova.csv -- the one-way ANOVA across societies, per variant (and seed), condition, metric and family
    legacy_tukey.csv -- Tukey's HSD on every pair of the family's societies, and the verdict (significant only if the ANOVA is too)
    legacy_cohens_d.csv -- Cohen's d of PriENE against every other society (pooled sd of the episode values) and its label
    comparison_priene.csv -- PriENE against baseline, utilitarian, egalitarian and maximin: the paper's verdict next to the current one
    comparison_best_groups.csv -- each society's group (best, joint best, worse than best) by Tukey and by the current analysis
    per_seed_variation.csv -- variant B: in how many seeds the paper's procedure gives each verdict, and opposite conclusions
    per_seed_priene.csv -- variant B: the aggregation the mean-rank rule picks within each seed alone
    summary.md -- the cross-tabs and headline numbers
    provenance.json -- commit, package versions, arguments, and the checksums of the inputs and outputs

The tests are the paper's own code: SocietyAnalysis._perform_anova (src/data_analysis/society_analysis.py: an OLS one-way ANOVA,
statsmodels' anova_lm, and pairwise_tukeyhsd) and SocietyAnalysis._cohens_d. Two variants:
    A (pooled) -- every seed's episodes of a society together (5 seeds x 500 episodes), as independent observations
    B (per seed) -- each training seed on its own (500 episodes per society), as if it were the paper's single trained run
Families, as the paper's code tested them: PriENE with the four principles (principles: the paper's main table, and comparison 1),
the four aggregations (aggregations), and, for the best society of comparison 2, all eight (all).
"""
import argparse
import glob
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.data_analysis import multiseed_analysis as msa
from src.data_analysis.society_analysis import SocietyAnalysis

ALPHA = 0.05
#the paper's principles (src/run_interface/scenarios/base.py's PRINCIPLES, with egalitarian before maximin as the request lists them)
PRINCIPLES = ["baseline", "utilitarian", "egalitarian", "maximin"]
POOLED, PER_SEED = "A_pooled", "B_per_seed"
NOTE = ("This procedure treats test episodes as independent replicates (the earlier paper's, Woodgate & Ajmeri 2025, JAIR). It is "
        "included for comparison only and is not used for inference: the current analysis (analysis/analysis_agent_totals/ and "
        "analysis/analysis_shared/, docs/data_analysis.md) is.")
BETTER, WORSE, NOT_SIGNIFICANT, NOT_TESTABLE = "significantly better", "significantly worse", "not significant", "not testable"
BEST, JOINT_BEST, WORSE_THAN_BEST = "best", "joint best", "worse than best"

#the paper's analysis object: only its statistics are used (no files are written: write is never set)
_PAPER = SocietyAnalysis(num_agents=None, filepath="")


# ── the paper's statistics ──────────────────────────────────────

def effect_label(d):
    """The paper's labels of |d|: negligible (< 0.2), small [0.2, 0.5), medium [0.5, 0.8), large (>= 0.8)"""
    if d is None or np.isnan(d):
        return "n/a"
    d = abs(d)
    return "negligible" if d < 0.2 else "small" if d < 0.5 else "medium" if d < 0.8 else "large"


def cohens_d(a, b):
    """The paper's Cohen's d (SocietyAnalysis._cohens_d): (mean a - mean b) over the pooled sd of the two samples' values"""
    return float(_PAPER._cohens_d(pd.Series(a, dtype=float), pd.Series(b, dtype=float)))


def anova_tukey(values):
    """
    The paper's one-way ANOVA and Tukey's HSD (SocietyAnalysis._perform_anova) on {society: values}. Returns ({F, df_between,
    df_within, p_anova}, a table of every pair (society_a, society_b in sorted order) with mean_a, mean_b, difference (a - b), p_tukey
    and the Tukey interval of the difference); NaN p where a test can't be done (e.g. every value the same)
    """
    labels = list(values)
    frames = [pd.DataFrame({"value": np.asarray(values[s], dtype=float)}) for s in labels]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table, tukey, _, ran_tukey, _ = _PAPER._perform_anova(frames, labels, "value")
    anova = {"F": np.nan, "df_between": np.nan, "df_within": np.nan, "p_anova": np.nan}
    if table is not None:
        anova = {"F": table.loc["C(society)", "F"], "df_between": table.loc["C(society)", "df"], "df_within": table.loc["Residual", "df"],
                 "p_anova": table.loc["C(society)", "PR(>F)"]}
    means = {s: float(np.mean(values[s])) for s in labels}
    rows = []
    if ran_tukey and tukey is not None:
        groups = [str(g) for g in tukey.groupsunique]
        first, second = np.triu_indices(len(groups), 1)
        #statsmodels' meandiff and interval are group2 - group1; here a - b
        for i, j, p, (low, high) in zip(first, second, tukey.pvalues, tukey.confint):
            a, b = groups[i], groups[j]
            rows.append({"society_a": a, "society_b": b, "mean_a": means[a], "mean_b": means[b], "difference": means[a] - means[b],
                         "p_tukey": float(p), "tukey_ci_low": -float(high), "tukey_ci_high": -float(low)})
    columns = ["society_a", "society_b", "mean_a", "mean_b", "difference", "p_tukey", "tukey_ci_low", "tukey_ci_high"]
    return anova, pd.DataFrame(rows, columns=columns)


def verdict(p_anova, p_tukey, mean_a, mean_b, metric):
    """a against b by the paper's rule: significant if the ANOVA is (p < 0.05) and then Tukey is; better or worse by the metric's direction"""
    if np.isnan(p_anova) or np.isnan(p_tukey):
        return NOT_TESTABLE
    if not (p_anova < ALPHA and p_tukey < ALPHA):
        return NOT_SIGNIFICANT
    sign = -1 if metric in msa.LOWER_IS_BETTER else 1
    return BETTER if sign * (mean_a - mean_b) > 0 else WORSE


def best_groups(means, tukey, p_anova, metric):
    """
    The paper's table marks: the best society (highest mean; lowest if lower is better), the societies not significantly different
    from it (joint best), and the rest (significantly worse than the best). Returns ({society: group}, best). With no significant
    ANOVA, every society is joint best
    """
    best = min(means, key=means.get) if metric in msa.LOWER_IS_BETTER else max(means, key=means.get)
    groups = {}
    for society in means:
        if society == best:
            groups[society] = BEST
            continue
        pair = tukey[((tukey["society_a"] == best) & (tukey["society_b"] == society)) | ((tukey["society_b"] == best) & (tukey["society_a"] == society))]
        p = pair["p_tukey"].iloc[0] if len(pair) else np.nan
        groups[society] = WORSE_THAN_BEST if (p_anova < ALPHA and p < ALPHA) else JOINT_BEST
    return groups, best


# ── the data ────────────────────────────────────────────────────

def episode_data(episodes, metrics=msa.MAIN_METRICS):
    """
    The metrics per society, training seed, condition and test episode, and all_conditions: each run (society and seed) and episode
    index's mean over the conditions, as the current analysis's all_conditions averages each run over them (only runs and episodes
    found in every condition). Its mean is the mean of the current all_conditions run means, except for a metric missing in some
    episodes (cooperative_proportion, where no norm emerged), averaged here over the conditions it has; its sd is smaller than theirs,
    which pools each condition's variance, because averaging over conditions smooths the episodes
    """
    keys = ["society", "training_seed", "episode"]
    data = episodes[keys + ["test_condition"] + metrics].copy()
    conditions = data["test_condition"].nunique()
    counts = data.groupby(keys)["test_condition"].nunique()
    averaged = data.groupby(keys)[metrics].mean().loc[counts[counts == conditions].index].reset_index()
    return pd.concat([data, averaged.assign(test_condition=msa.ALL_CONDITIONS)], ignore_index=True)


def families(societies, priene, aggregations):
    """(family, PriENE, its societies): PriENE with the principles (one family per PriENE of an unresolved tie), the aggregations, all"""
    found = [("principles", p, [p] + [s for s in PRINCIPLES if s in societies]) for p in priene]
    found.append(("aggregations", ";".join(priene), [a for a in aggregations if a in societies]))
    found.append(("all", ";".join(priene), sorted(societies)))
    return found


def _condition_tests(task):
    """Every test of one condition: both variants, every metric and family (a worker's task)"""
    condition, data, priene, aggregations, metrics = task
    anova_rows, tukey_rows, d_rows, group_rows = [], [], [], []
    variants = [(POOLED, np.nan, data)] + [(PER_SEED, seed, group) for seed, group in data.groupby("training_seed")]
    for variant, seed, subset in variants:
        by_society = {s: g for s, g in subset.groupby("society")}
        for metric in metrics:
            values = {s: g[metric].dropna().to_numpy(dtype=float) for s, g in by_society.items()}
            values = {s: v for s, v in values.items() if len(v)}
            where = {"variant": variant, "training_seed": seed, "test_condition": condition, "metric": metric}
            for p in priene:
                for other in sorted(values):
                    if other != p and p in values:
                        d = cohens_d(values[p], values[other])
                        d_rows.append({**where, "priene": p, "society_b": other, "mean_priene": values[p].mean(), "mean_b": values[other].mean(),
                                       "episodes_priene": len(values[p]), "episodes_b": len(values[other]), "cohens_d": d,
                                       "effect": effect_label(d)})
            for family, family_priene, members in families(set(values), priene, aggregations):
                members = [m for m in members if m in values]
                if len(members) < 2:
                    continue
                anova, tukey = anova_tukey({m: values[m] for m in members})
                anova_rows.append({**where, "family": family, "priene": family_priene, "societies": ";".join(members),
                                   "episodes_per_society": int(np.median([len(values[m]) for m in members])), **anova,
                                   "significant": bool(anova["p_anova"] < ALPHA)})
                for row in tukey.to_dict("records"):
                    #PriENE first in its own family's pairs
                    if family == "principles" and row["society_b"] == family_priene:
                        row = {**row, "society_a": row["society_b"], "society_b": row["society_a"], "mean_a": row["mean_b"],
                               "mean_b": row["mean_a"], "difference": -row["difference"], "tukey_ci_low": -row["tukey_ci_high"],
                               "tukey_ci_high": -row["tukey_ci_low"]}
                    tukey_rows.append({**where, "family": family, "priene": family_priene, **row, "p_anova": anova["p_anova"],
                                       "verdict": verdict(anova["p_anova"], row["p_tukey"], row["mean_a"], row["mean_b"], metric)})
                if family == "all":
                    groups, best = best_groups({m: values[m].mean() for m in members}, tukey, anova["p_anova"], metric)
                    sole = all(g != JOINT_BEST for g in groups.values())
                    group_rows += [{**where, "society": s, "mean": values[s].mean(), "group": g, "best": best, "best_bold": sole}
                                   for s, g in groups.items()]
    return anova_rows, tukey_rows, d_rows, group_rows


def legacy_tests(data, chosen, aggregations, metrics=msa.MAIN_METRICS, workers=1):
    """Both variants' tests in every condition (and all_conditions): (anova, tukey, cohens_d, groups) tables"""
    tasks = [(condition, group, msa.as_tuple(chosen.get(condition)), aggregations, metrics)
             for condition, group in data.groupby("test_condition", sort=True)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_condition_tests, tasks))
    else:
        results = [_condition_tests(task) for task in tasks]
    return tuple(pd.DataFrame([row for result in results for row in result[k]]) for k in range(4))


# ── the comparison with the current analysis ────────────────────

def new_verdict(conclusion, better, priene):
    if conclusion == "different":
        return "different: PriENE better" if better == priene else "different: PriENE worse"
    return conclusion if isinstance(conclusion, str) else NOT_TESTABLE


def compare_priene(tukey, cohens, contrasts, paired):
    """Comparison 1: PriENE against each principle, the paper's verdict (both variants) next to the current analysis's"""
    old = tukey[(tukey["family"] == "principles")]
    pooled = old[old["variant"] == POOLED].set_index(["test_condition", "metric", "society_a", "society_b"])
    per_seed = old[old["variant"] == PER_SEED]
    d_pooled = cohens[cohens["variant"] == POOLED].set_index(["test_condition", "metric", "priene", "society_b"])
    current = contrasts[contrasts["society_b"].isin(PRINCIPLES)]
    paired = paired.set_index(["test_condition", "metric", "society_a", "society_b"])
    rows = []
    for r in current.itertuples():
        key = (r.test_condition, r.metric, r.society_a, r.society_b)
        a = pooled.loc[key] if key in pooled.index else None
        seeds = per_seed[(per_seed["test_condition"] == r.test_condition) & (per_seed["metric"] == r.metric)
                         & (per_seed["society_a"] == r.society_a) & (per_seed["society_b"] == r.society_b)]["verdict"]
        d_old = d_pooled.loc[key, "cohens_d"] if key in d_pooled.index else np.nan
        rows.append({"test_condition": r.test_condition, "metric": r.metric, "priene": r.society_a, "comparator": r.society_b,
                     "mean_priene": r.mean_a, "mean_comparator": r.mean_b,
                     "old_p_anova": a["p_anova"] if a is not None else np.nan, "old_p_tukey": a["p_tukey"] if a is not None else np.nan,
                     "old_verdict": a["verdict"] if a is not None else NOT_TESTABLE,
                     "old_cohens_d": d_old, "old_effect": effect_label(d_old),
                     "new_p_holm": r.p_holm, "new_p_equivalence_holm": r.p_equivalence_holm, "new_conclusion": r.conclusion,
                     "new_verdict": new_verdict(r.conclusion, r.better, r.society_a), "new_d_episode": r.d_episode,
                     "d_ratio_old_over_new": d_old / r.d_episode if r.d_episode else np.nan,
                     "paired_p_holm": paired.loc[key, "p_holm"] if key in paired.index else np.nan,
                     **{f"seeds_{v.replace(' ', '_')}": int((seeds == v).sum()) for v in [BETTER, WORSE, NOT_SIGNIFICANT, NOT_TESTABLE]}})
    return pd.DataFrame(rows)


def compare_best_groups(groups, marked):
    """
    Comparison 2: each society's group by the paper's Tukey (variant A, and its seeds in B) and by best_and_ties (marked, the current
    analysis; not tested: no test against the best)
    """
    pooled = groups[groups["variant"] == POOLED]
    per_seed = groups[groups["variant"] == PER_SEED]
    counts = per_seed.groupby(["test_condition", "metric", "society"])["group"].value_counts().unstack(fill_value=0)
    rows = []
    for r in pooled.itertuples():
        _, best, tied, worse = marked.get((r.test_condition, r.metric), msa.UNMARKED)
        new = (BEST if r.society == best else JOINT_BEST if r.society in tied else WORSE_THAN_BEST if r.society in worse
               else NOT_TESTABLE)
        seed_counts = counts.loc[(r.test_condition, r.metric, r.society)] if (r.test_condition, r.metric, r.society) in counts.index else {}
        rows.append({"test_condition": r.test_condition, "metric": r.metric, "society": r.society, "mean": r.mean,
                     "old_best": r.best, "old_group": r.group, "old_best_bold": r.best_bold, "new_best": best, "new_group": new,
                     **{f"seeds_{g.replace(' ', '_')}": int(seed_counts.get(g, 0)) for g in [BEST, JOINT_BEST, WORSE_THAN_BEST]}})
    return pd.DataFrame(rows)


def per_seed_variation(priene_table, groups_table, seeds):
    """Variant B: per comparison, the seeds giving each verdict, and whether seeds give opposite significant conclusions"""
    rows = []
    for r in priene_table.itertuples():
        rows.append({"comparison": "priene_vs_principle", "test_condition": r.test_condition, "metric": r.metric,
                     "society_a": r.priene, "society_b": r.comparator, "seeds": seeds,
                     "seeds_significantly_better": r.seeds_significantly_better, "seeds_significantly_worse": r.seeds_significantly_worse,
                     "seeds_not_significant": r.seeds_not_significant, "seeds_not_testable": r.seeds_not_testable,
                     "old_verdict_pooled": r.old_verdict, "new_verdict": r.new_verdict,
                     "opposite": bool(r.seeds_significantly_better and r.seeds_significantly_worse)})
    for r in groups_table.itertuples():
        rows.append({"comparison": "best_group", "test_condition": r.test_condition, "metric": r.metric, "society_a": r.society,
                     "society_b": "", "seeds": seeds, "seeds_best": r.seeds_best, "seeds_joint_best": r.seeds_joint_best,
                     "seeds_worse_than_best": r.seeds_worse_than_best, "old_verdict_pooled": r.old_group, "new_verdict": r.new_group,
                     #the best in one seed, significantly worse than the best in another
                     "opposite": bool(r.seeds_best and r.seeds_worse_than_best)})
    return pd.DataFrame(rows)


def per_seed_priene(seed_means, aggregations, chosen, metrics=msa.SELECTION_METRICS):
    """Variant B: the aggregation step 1's rule (multiseed_analysis.choose_priene) picks within each seed alone, by condition"""
    data = pd.concat([seed_means, msa.averaged_over_conditions(seed_means)], ignore_index=True)
    data = data[data["society"].isin(aggregations) & data["metric"].isin(metrics)]
    rows = []
    for (condition, seed), group in data.groupby(["test_condition", "training_seed"]):
        decision = msa.choose_priene(*msa.selection_inputs(group))
        fixed = msa.as_tuple(chosen.get(condition))
        rows.append({"test_condition": condition, "training_seed": seed, "chosen_in_seed": ";".join(decision["chosen"]),
                     "tie_break": decision["tie_break"], "priene_fixed": ";".join(fixed), "same": tuple(decision["chosen"]) == fixed})
    return pd.DataFrame(rows)


def pooled_choice_check(data, seed_means, aggregations, chosen, metrics=msa.SELECTION_METRICS):
    """
    Variant A's PriENE: with every run tested on the same number of episodes, the pooled episode means are the means of the run means,
    so step 1's rule picks the same aggregation. Returns (the largest difference between the two means, {condition: (pooled choice,
    current choice)})
    """
    pooled = (data[data["society"].isin(aggregations)].melt(id_vars=["society", "training_seed", "test_condition", "episode"],
                                                             value_vars=metrics, var_name="metric")
              .groupby(["test_condition", "metric", "society"])["value"].mean())
    current = pd.concat([seed_means, msa.averaged_over_conditions(seed_means)], ignore_index=True)
    current = current[current["society"].isin(aggregations) & current["metric"].isin(metrics)]
    run_means = current.groupby(["test_condition", "metric", "society"])["mean"].mean()
    gap = float((pooled - run_means.reindex(pooled.index)).abs().max())
    choices = {}
    for condition, group in current.groupby("test_condition"):
        _, sds = msa.selection_inputs(group)
        means = pooled.loc[condition].unstack("metric")
        choices[condition] = (tuple(msa.choose_priene(means, sds)["chosen"]), msa.as_tuple(chosen.get(condition)))
    return gap, choices


def proportions(tukey, contrasts_all, paired_all, priene_table, paired_priene):
    """Comparison 4: the share of comparisons called significant, by each procedure, for PriENE's against the principles and for all pairs"""
    def share(flags):
        flags = pd.Series(flags).dropna()
        return (float(flags.mean()) if len(flags) else np.nan), len(flags)

    def old(family, variant, keep=None):
        rows = tukey[(tukey["family"] == family) & (tukey["variant"] == variant) & (tukey["verdict"] != NOT_TESTABLE)]
        if keep is not None:
            rows = rows[keep(rows)]
        significant = rows["verdict"].isin([BETTER, WORSE])
        if variant == PER_SEED:
            by_seed = significant.groupby(rows["training_seed"]).mean()
            return float(by_seed.mean()), int(len(rows) / max(rows["training_seed"].nunique(), 1))
        return share(significant)
    #PriENE's own pairs (its family also holds the principles' pairs with each other)
    principle = lambda rows: (rows["society_a"] == rows["priene"]) & rows["society_b"].isin(PRINCIPLES)
    tested = priene_table[priene_table["new_conclusion"].notna()]
    lines = [("PriENE vs the four principles", "old procedure, variant A (pooled episodes)", *old("principles", POOLED, principle)),
             ("PriENE vs the four principles", "old procedure, variant B (mean over seeds)", *old("principles", PER_SEED, principle)),
             ("PriENE vs the four principles", "current main test (run means, Holm)", *share(tested["new_conclusion"] == "different")),
             ("PriENE vs the four principles", "current paired test (per-seed means, Holm)",
              *share(paired_priene["p_holm"].dropna() < ALPHA)),
             ("all 28 pairs of societies", "old procedure, variant A (pooled episodes)", *old("all", POOLED)),
             ("all 28 pairs of societies", "old procedure, variant B (mean over seeds)", *old("all", PER_SEED)),
             ("all 28 pairs of societies", "current main test (run means, Holm over the 28)", *share(contrasts_all["p_holm"].dropna() < ALPHA)),
             ("all 28 pairs of societies", "current paired test (per-seed means, Holm over the 28)", *share(paired_all["p_holm"].dropna() < ALPHA))]
    return pd.DataFrame(lines, columns=["comparisons", "procedure", "share_significant", "comparisons_tested"])


# ── the summary ─────────────────────────────────────────────────

def _crosstab(rows, old, new):
    table = pd.crosstab(rows[old], rows[new], margins=True, margins_name="total")
    table.index.name, table.columns.name = f"old ({old}) \\ new", None
    return table


def summary(priene_table, groups_table, variation, seed_choices, headline, check, anova, tukey, priene_label):
    lines = ["# The earlier paper's procedure on harvest_final (supplement)", "", f"**{NOTE}**", "",
             "The paper's tests (Woodgate & Ajmeri 2025, Section 3) are run on the same episode-level metrics as the current analysis, "
             "by the paper's own code (`SocietyAnalysis._perform_anova`: a one-way ANOVA with statsmodels' `anova_lm` and Tukey's HSD "
             "with `pairwise_tukeyhsd`; `SocietyAnalysis._cohens_d`). A pair is significant only if the ANOVA is (p < 0.05) and then "
             "Tukey is (p < 0.05). Variant A pools every seed's episodes (5 x 500 per society); variant B takes each seed on its own "
             "(500 per society), as if it were the paper's one trained run. PriENE is held fixed at the current analysis's choice "
             f"({priene_label}), so the differences come only from the tests.", "",
             "## 1. PriENE against baseline, utilitarian, egalitarian and maximin", "",
             "The paper's verdict (variant A, Tukey within PriENE and the four principles) against the current analysis's (run means, "
             "Holm over every aggregation against every other society; equivalence within 0.2 within-run sds):", "",
             msa.markdown_table(_crosstab(priene_table, "old_verdict", "new_verdict")), ""]
    for comparator in PRINCIPLES:
        rows = priene_table[priene_table["comparator"] == comparator]
        lines += [f"Against {comparator}:", "", msa.markdown_table(_crosstab(rows, "old_verdict", "new_verdict")), ""]
    ratio = priene_table["d_ratio_old_over_new"].replace([np.inf, -np.inf], np.nan)
    in_conditions = priene_table["test_condition"] != msa.ALL_CONDITIONS
    lines += ["Effect sizes: the paper's Cohen's d (pooled sd of every episode, all seeds together) against the current d_episode "
              "(pooled sd within each run). The paper's sd also holds the differences between seeds, so its d is usually a little "
              f"smaller. Median ratio old/new: {ratio[in_conditions].median():.3f} over the 8 conditions"
              f" (IQR {ratio[in_conditions].quantile(0.25):.3f}-{ratio[in_conditions].quantile(0.75):.3f}), "
              f"{ratio[~in_conditions].median():.3f} for all_conditions. (For all_conditions the paper's episodes are averaged over "
              "the conditions first, which shrinks their sd, while d_episode pools each condition's within-run variance, so the two "
              "aren't on the same scale there.) Labels of the paper's d (variant A): "
              + ", ".join(f"{k} {v}" for k, v in priene_table["old_effect"].value_counts().items()) + ".", ""]
    lines += ["## 2. The best society in each condition and metric", "",
              "The paper's groups (Tukey over all 8 societies, variant A: the best, those not significantly different from it — joint "
              "best — and the rest) against the current analysis's (best_and_ties: the main test on run means, Holm over the 28 pairs):",
              "", msa.markdown_table(_crosstab(groups_table, "old_group", "new_group")), ""]
    joint = groups_table.groupby(["test_condition", "metric"]).agg(old=("old_group", lambda g: int((g == JOINT_BEST).sum())),
                                                                   new=("new_group", lambda g: int((g == JOINT_BEST).sum())))
    same_best = groups_table.drop_duplicates(["test_condition", "metric"])
    lines += [f"Joint best societies per table (besides the best; {len(joint)} tables of a condition and metric): the paper's "
              f"procedure {joint['old'].mean():.2f} on average (median {joint['old'].median():.0f}), the current analysis "
              f"{joint['new'].mean():.2f} (median {joint['new'].median():.0f}). The paper's procedure makes the best society bold "
              f"(significantly better than every other) in {int(same_best['old_best_bold'].sum())} of {len(same_best)} tables; the "
              f"current analysis finds no joint best in {int((joint['new'] == 0).sum())}. The best society itself is the same under both "
              f"in {int((same_best['old_best'] == same_best['new_best']).sum())} of {len(same_best)} tables (variant A's pooled means are "
              "the run means' means).", "", "Number of joint best societies per table:", "",
              msa.markdown_table(pd.crosstab(joint["old"], joint["new"], margins=True, margins_name="total").rename_axis(index="old \\ new", columns=None)),
              ""]
    seeds = int(variation["seeds"].max())
    priene_rows = variation[variation["comparison"] == "priene_vs_principle"].dropna(axis=1, how="all")
    priene_rows = priene_rows.astype({c: int for c in priene_rows.columns if c.startswith("seeds")})
    group_rows = variation[variation["comparison"] == "best_group"].dropna(axis=1, how="all")
    lines += ["## 3. How much the paper's conclusions depend on the seed (variant B)", "",
              f"For each of PriENE's {len(priene_rows)} comparisons, the number of seeds (of {seeds}) in which the paper's procedure "
              "calls PriENE significantly better (rows) and significantly worse (columns):", "",
              msa.markdown_table(pd.crosstab(priene_rows["seeds_significantly_better"], priene_rows["seeds_significantly_worse"])
                        .rename_axis(index="better \\ worse", columns=None)), "",
              f"- The same verdict in all {seeds} seeds: "
              f"{int(((priene_rows[['seeds_significantly_better', 'seeds_significantly_worse', 'seeds_not_significant']] == seeds).any(axis=1)).sum())} "
              f"of {len(priene_rows)} comparisons.",
              f"- Opposite significant conclusions (significantly better in one seed, significantly worse in another): "
              f"{int(priene_rows['opposite'].sum())} comparisons.",
              f"- Best-society groups: a society is the best in one seed and significantly worse than the best in another in "
              f"{int(group_rows['opposite'].sum())} of {len(group_rows)} cases; its group is the same in all {seeds} seeds in "
              f"{int(((group_rows[['seeds_best', 'seeds_joint_best', 'seeds_worse_than_best']] == seeds).any(axis=1)).sum())}.", ""]
    opposite = priene_rows[priene_rows["opposite"]]
    if len(opposite):
        lines += ["PriENE's comparisons with opposite conclusions in different seeds:", "",
                  msa.markdown_table(opposite[["test_condition", "metric", "society_a", "society_b", "seeds_significantly_better",
                                      "seeds_significantly_worse", "seeds_not_significant", "old_verdict_pooled", "new_verdict"]], index=False), ""]
    flipped = group_rows[group_rows["opposite"]]
    if len(flipped):
        by_condition = flipped.groupby("test_condition", sort=False).agg(
            cases=("society_a", "size"), societies=("society_a", lambda s: ", ".join(f"{k} {v}" for k, v in s.value_counts().items())))
        lines += ["Societies best in one seed and significantly worse than the best in another, by condition (each listed in "
                  "per_seed_variation.csv, comparison best_group, opposite true; the number after a society is its metrics):", "",
                  msa.markdown_table(by_condition), ""]
    gap, choices = check
    agree = all(new == old for new, old in choices.values())
    lines += ["### PriENE within each seed", "",
              f"Variant A: the pooled episode means equal the means of the run means (largest difference {gap:.2g}), so step 1's rule "
              f"picks {'the same aggregation as the current analysis in every condition' if agree else 'a different aggregation in: ' + ', '.join(c for c, (n, o) in choices.items() if n != o)}.",
              "", "Variant B: the aggregation the same rule picks within each seed alone, next to the fixed PriENE (the same counts as "
              "selection.csv's seeds_chosen_in):", ""]
    wide = seed_choices.pivot(index="test_condition", columns="training_seed", values="chosen_in_seed")
    fixed = seed_choices.drop_duplicates("test_condition").set_index("test_condition")["priene_fixed"]
    wide.insert(0, "PriENE", fixed)
    wide["seeds agreeing"] = seed_choices.groupby("test_condition")["same"].sum()
    lines += [msa.markdown_table(wide.rename(columns=lambda c: f"seed {c}" if isinstance(c, (int, np.integer)) else c)), ""]
    lines += ["## 4. How often each procedure calls a comparison significant", "", msa.markdown_table(headline, index=False), "",
              "The old procedure's family for PriENE is PriENE and the four principles (Tukey over 10 pairs); the current main test's is "
              "every aggregation against every other society (Holm over 16). For all pairs both families are the 28 pairs of the 8 "
              "societies. Variant B's share is the mean over the seeds of each seed's share.", ""]
    ungated = int(((tukey["p_tukey"] < ALPHA) & ~(tukey["p_anova"] < ALPHA)).sum())
    lines += ["## Notes", "",
              f"- The paper's code ran Tukey's test whatever the ANOVA's result; its text, and this analysis, count a pair as significant "
              f"only after a significant ANOVA. That matters in {ungated} of {len(tukey)} Tukey pairs here.",
              f"- ANOVAs: {int(anova['significant'].sum())} of {len(anova)} significant at p < 0.05; "
              f"{int(anova['p_anova'].isna().sum())} couldn't be done (every value the same).",
              "- all_conditions: each run and episode index's metrics averaged over the 8 conditions (episode i of every condition), "
              "so its mean is the current all_conditions mean (cooperative_proportion's differs by up to 0.002: it is averaged over the "
              "conditions where a norm emerged in the episode); the pairing of episodes across conditions by index is arbitrary, so its "
              "episode-level spread is not meaningful beyond this comparison.",
              "- The current analysis's outputs (analysis/analysis_agent_totals/ and analysis/analysis_shared/) are read, not changed."]
    return "\n".join(lines) + "\n"


# ── the whole comparison ────────────────────────────────────────

def read_original(analysis):
    """
    The current analysis's results on the original metrics (analysis is its folder, <experiment folder>/analysis/): the shared metrics'
    (analysis_shared/) and the original calculation's (analysis_agent_totals/), which together are the original metrics: their test
    episodes (one row per episode, every original metric), run means, step 1's choice (the original calculation's), and PriENE's
    contrasts (the original calculation's own, and the shared metrics' for its PriENE, priene_agent_totals/). Returns them and the
    paths read
    """
    original = msa.environments.ORIGINAL_CALCULATION
    shared, own = msa.location_folder(analysis, msa.SHARED), msa.location_folder(analysis, original)
    inputs = {"shared episodes": os.path.join(shared, "episodes.csv"), "episodes": os.path.join(own, "episodes.csv"),
              "shared per_seed": os.path.join(shared, "per_seed.csv"), "per_seed": os.path.join(own, "per_seed.csv"),
              "selection": os.path.join(own, "selection.csv"), "priene_contrasts": os.path.join(own, "priene_contrasts.csv"),
              "shared priene_contrasts": os.path.join(shared, f"priene_{original}", "priene_contrasts.csv")}
    episodes = pd.read_csv(inputs["shared episodes"]).merge(pd.read_csv(inputs["episodes"]), on=msa.ID_COLUMNS + ["run"])
    seed_means = pd.concat([pd.read_csv(inputs["shared per_seed"]), pd.read_csv(inputs["per_seed"])], ignore_index=True)
    contrasts = pd.concat([pd.read_csv(inputs["priene_contrasts"]), pd.read_csv(inputs["shared priene_contrasts"])], ignore_index=True)
    #in the order the tests write one location's rows (each condition, then all_conditions; metrics in order), so the comparison's
    #tables list them as they did when one folder held every metric
    contrasts = (contrasts.assign(_all=contrasts["test_condition"] == msa.ALL_CONDITIONS)
                 .sort_values(["_all", "test_condition", "metric"], kind="stable").drop(columns="_all").reset_index(drop=True))
    seed_means = seed_means.sort_values(["test_condition", "metric", "society", "training_seed"], kind="stable").reset_index(drop=True)
    return {"episodes": episodes, "per_seed": seed_means[seed_means["metric"].isin(msa.MAIN_METRICS)],
            "selection": pd.read_csv(inputs["selection"]), "priene_contrasts": contrasts}, inputs


def analyse(path, analysis=None, out=None, workers=1, log=print):
    folder = msa.experiment_folder(path)
    analysis = analysis or msa.analysis_folder(folder)
    out = out or os.path.join(analysis, "analysis_legacy")
    if os.path.abspath(out) in {os.path.abspath(analysis)} | {os.path.abspath(p) for p in glob.glob(os.path.join(analysis, "analysis_*"))
                                                             if not p.endswith("analysis_legacy")}:
        raise ValueError("the comparison is written next to the current analysis's results, never into them")
    os.makedirs(out, exist_ok=True)
    current, inputs = read_original(analysis)
    episodes, seed_means = current["episodes"], current["per_seed"]
    selection, contrasts = current["selection"], current["priene_contrasts"]
    chosen = msa.chosen_priene(selection)
    aggregations = sorted(selection["aggregation"].unique())
    data = episode_data(episodes)
    log(f"{len(data)} episode rows ({data['test_condition'].nunique()} conditions with all_conditions), PriENE {chosen}")
    anova, tukey, cohens, groups = legacy_tests(data, chosen, aggregations, workers=workers)
    averaged = msa.averaged_over_conditions(seed_means)
    every = pd.concat([seed_means, averaged], ignore_index=True)
    paired_priene_all = msa.paired_tests(every, aggregations)
    paired_priene = paired_priene_all.merge(contrasts[["test_condition", "metric", "society_a", "society_b"]],
                                            on=["test_condition", "metric", "society_a", "society_b"])
    priene_table = compare_priene(tukey, cohens, contrasts, paired_priene)
    groups_table = compare_best_groups(groups, msa.best_and_ties(every))
    seeds = int(episodes["training_seed"].nunique())
    variation = per_seed_variation(priene_table, groups_table, seeds)
    seed_choices = per_seed_priene(seed_means, aggregations, chosen)
    check = pooled_choice_check(data, seed_means, aggregations, chosen)
    paired_mine = paired_priene[paired_priene["society_b"].isin(PRINCIPLES)]
    headline = proportions(tukey, msa.run_level_contrasts(every), msa.paired_tests(every), priene_table, paired_mine)
    label = "; ".join(f"{c}: {'/'.join(p)}" for c, p in chosen.items())
    for name, table in [("legacy_anova.csv", anova), ("legacy_tukey.csv", tukey), ("legacy_cohens_d.csv", cohens),
                        ("comparison_priene.csv", priene_table), ("comparison_best_groups.csv", groups_table),
                        ("per_seed_variation.csv", variation), ("per_seed_priene.csv", seed_choices)]:
        table.to_csv(os.path.join(out, name), index=False)
    with open(os.path.join(out, "summary.md"), "w") as file:
        file.write(summary(priene_table, groups_table, variation, seed_choices, headline, check, anova, tukey, label))
    arguments = {"experiment": path, "analysis": analysis, "out": out, "workers": workers, "alpha": ALPHA, "principles": PRINCIPLES,
                 "aggregations": aggregations, "priene": {c: list(p) for c, p in chosen.items()}, "note": NOTE}
    record = msa.provenance(folder, out, arguments)
    #what this comparison read: the current analysis's outputs (the test reports behind them are record["inputs"])
    record["analysis_inputs"] = {os.path.relpath(p, folder): msa.file_sha256(p) for p in inputs.values()}
    with open(os.path.join(out, "provenance.json"), "w") as file:
        json.dump(record, file, indent=2)
    if record["uncommitted_changes"]:
        log("WARNING: the analysis code has uncommitted changes (recorded in provenance.json)")
    log(f"comparison written to {out}")
    return {"anova": anova, "tukey": tukey, "cohens_d": cohens, "priene": priene_table, "groups": groups_table, "variation": variation,
            "seed_choices": seed_choices, "headline": headline, "check": check, "out": out}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", help="An experiment's folder or its experiment file (as multiseed_analysis takes)")
    parser.add_argument("--analysis", help="The current analysis's folder to read (default <experiment folder>/analysis, or its "
                                           "analysis_1/ if it has one)")
    parser.add_argument("--out", help="Where to write (default analysis_legacy/ in the current analysis's folder; never into its results)")
    parser.add_argument("--workers", type=int, default=min(9, os.cpu_count() or 1), help="Conditions tested at once")
    args = parser.parse_args()
    analyse(args.experiment, args.analysis, args.out, args.workers)


if __name__ == "__main__":
    main()

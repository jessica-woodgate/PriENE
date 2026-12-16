"""
Run means, intervals and tests (docs/data_analysis.md). Each trained run is one observation: its test episodes share one network, so they
are averaged first, and every test is on the runs' means.
"""
import itertools

import numpy as np
import pandas as pd
from scipy import stats

from src.data_analysis.environments import LOWER_IS_BETTER
from src.data_analysis.shared.loading import ID_COLUMNS

ALPHA = 0.05
#two societies are equivalent if their difference is within +/- this many within-run sds of a single test episode
EQUIVALENCE_MARGIN = 0.2
#a difference smaller than this is floating-point noise: neither society is called better
TIE = 1e-12
#the 'condition' that is each run's mean over every test condition
ALL_CONDITIONS = "all_conditions"


# ── run means ───────────────────────────────────────────────────

def long_table(table, metrics):
    """One row per episode and metric (value), of the metrics the table has"""
    return (table.melt(id_vars=ID_COLUMNS, value_vars=[m for m in metrics if m in table], var_name="metric", value_name="value")
            .dropna(subset=["value"]).astype({"value": float}))


def per_seed(long):
    """Level 1: each society x seed x condition x metric, the mean and median over the test episodes"""
    return (long.groupby(["test_condition", "metric", "society", "training_seed"])["value"]
            .agg(mean="mean", median="median", sd="std", episodes="count").reset_index())


def bootstrap_interval(values, reps=10000, seed=0):
    """Percentile 95% interval of the mean, resampling the seeds"""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(reps, len(values)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def across_seeds(seed_means, reps=10000):
    """Level 2: each society x condition x metric, over its per-seed means: mean, sd, 95% t-interval and bootstrap interval"""
    rows = []
    for (condition, metric, society), group in seed_means.groupby(["test_condition", "metric", "society"]):
        values = group["mean"].to_numpy(dtype=float)
        n, mean = len(values), values.mean()
        sd = values.std(ddof=1) if n > 1 else np.nan
        half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
        low, high = bootstrap_interval(values, reps)
        rows.append({"test_condition": condition, "metric": metric, "society": society, "seeds": n, "mean": mean,
                     "median_of_seed_means": float(np.median(values)), "sd": sd, "t_ci_low": mean - half, "t_ci_high": mean + half,
                     "bootstrap_ci_low": low, "bootstrap_ci_high": high})
    return pd.DataFrame(rows)


def averaged_over_conditions(seed_means):
    """Each run's mean over all conditions, as one more 'condition' (all_conditions) for run_level_contrasts"""
    data = seed_means.assign(variance=seed_means["sd"] ** 2) if "sd" in seed_means else seed_means.assign(variance=np.nan)
    averaged = (data.groupby(["metric", "society", "training_seed"])
                .agg(mean=("mean", "mean"), median=("median", "mean"), variance=("variance", "mean"), episodes=("episodes", "sum"),
                     conditions=("test_condition", "nunique")).reset_index())
    averaged["sd"] = np.sqrt(averaged.pop("variance"))
    #a run tested in fewer conditions than the others would be averaged over different conditions: left out
    averaged = averaged[averaged["conditions"] == averaged["conditions"].max()].drop(columns="conditions")
    return averaged.assign(test_condition=ALL_CONDITIONS)


# ── tests between societies ─────────────────────────────────────

def holm(p_values):
    """Holm-adjusted p-values, in the order given"""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[index]))
        adjusted[index] = running
    return adjusted


def cohens_d(a, b):
    """Cohen's d of two societies' per-seed means (pooled sd)"""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2)) if len(a) + len(b) > 2 else np.nan
    return (a.mean() - b.mean()) / pooled if pooled and pooled > 0 else np.nan


def planned_pairs(societies, focal=None):
    """
    The pairs of societies tested (docs/data_analysis.md): with focal societies (e.g. the PriENE aggregations), each focal society
    against each society that isn't focal, written (focal, other); without, every pair. A focal society with no runs here (e.g. no value
    of a metric in one condition) has no pairs
    """
    societies = sorted(societies)
    if not focal:
        return list(itertools.combinations(societies, 2))
    return [(f, other) for f in focal if f in societies for other in societies if other not in focal]


CONTRAST_COLUMNS = ["test_condition", "metric", "society_a", "society_b", "seeds_a", "seeds_b", "mean_a", "mean_b", "difference", "se",
                    "ci_low", "ci_high", "ci_low_family", "ci_high_family", "df", "t", "p", "p_holm", "better", "d_episode", "d_seed_means",
                    "margin", "p_equivalence", "p_equivalence_holm", "conclusion"]


def run_level_contrasts(seed_means, focal=None, pairs=None, margin=EQUIVALENCE_MARGIN):
    """
    For each condition and metric, an OLS fit of the runs' means, mean ~ society + training_seed (each trained run is one observation;
    seed is a block shared by every society), and for each pair of societies (pairs(societies) if pairs is given, else
    planned_pairs(societies, focal)):
      difference a - b, its standard error, 95% CI, and a t-test on the residual df, Holm-corrected within the condition and metric
        (the family); ci_low_family/ci_high_family: Bonferroni intervals at 1 - ALPHA/(family size), which hold for every pair in the
        family together, so they stay valid for a pair picked out of it afterwards (e.g. PriENE's)
      equivalence (TOST): whether the difference lies within +/- margin within-run episode sds, Holm-corrected in the family;
        conclusion: "different" (p_holm < ALPHA), "equivalent" (p_equivalence_holm < ALPHA) or "inconclusive" (neither: too few seeds to say)
      effect sizes: d_episode, the difference over the pooled within-run sd of test episodes; d_seed_means, Cohen's d of the run means
    """
    tables = []
    for (condition, metric), group in seed_means.groupby(["test_condition", "metric"]):
        group = group.assign(society=group["society"].astype(str), training_seed=group["training_seed"].astype(str))
        societies = sorted(group["society"].unique())
        if len(societies) < 2:
            continue
        society_dummies = pd.get_dummies(group["society"]).reindex(columns=societies).astype(float)
        seed_dummies = pd.get_dummies(group["training_seed"]).astype(float)
        #full-rank coding: one column per society (no intercept) and every seed but the first
        design = pd.concat([society_dummies, seed_dummies.iloc[:, 1:]], axis=1).to_numpy()
        y = group["mean"].to_numpy(dtype=float)
        df_resid = len(y) - np.linalg.matrix_rank(design)
        if df_resid < 1:
            continue
        xtx_inv = np.linalg.pinv(design.T @ design)
        beta = xtx_inv @ design.T @ y
        residual_variance = float(((y - design @ beta) ** 2).sum() / df_resid)
        covariance = residual_variance * xtx_inv
        t_critical = stats.t.ppf(1 - ALPHA / 2, df_resid)
        family = pairs(societies) if pairs is not None else planned_pairs(societies, focal)
        if not family:
            continue
        t_family = stats.t.ppf(1 - ALPHA / 2 / len(family), df_resid)
        rows = []
        for a, b in family:
            c = np.zeros(design.shape[1])
            c[societies.index(a)], c[societies.index(b)] = 1.0, -1.0
            estimate = float(c @ beta)
            se = float(np.sqrt(c @ covariance @ c))
            t = estimate / se if se > 0 else np.nan
            runs_a, runs_b = group[group["society"] == a], group[group["society"] == b]
            #within-run variance of single test episodes, pooled over each society's runs, then over the two societies
            within_sd = np.sqrt((runs_a["sd"].pow(2).mean() + runs_b["sd"].pow(2).mean()) / 2) if "sd" in group else np.nan
            sign = -1 if metric in LOWER_IS_BETTER else 1
            #TOST: the difference is above -margin and below +margin (margin in the metric's units)
            raw_margin = margin * within_sd if within_sd and within_sd > 0 else np.nan
            p_equivalence = (max(stats.t.sf((estimate + raw_margin) / se, df_resid), stats.t.cdf((estimate - raw_margin) / se, df_resid))
                             if se > 0 and not np.isnan(raw_margin) else np.nan)
            rows.append({"test_condition": condition, "metric": metric, "society_a": a, "society_b": b, "seeds_a": len(runs_a),
                         "seeds_b": len(runs_b), "mean_a": runs_a["mean"].mean(), "mean_b": runs_b["mean"].mean(),
                         "difference": estimate, "se": se, "ci_low": estimate - t_critical * se, "ci_high": estimate + t_critical * se,
                         "ci_low_family": estimate - t_family * se, "ci_high_family": estimate + t_family * se,
                         "df": df_resid, "t": t, "p": 2 * stats.t.sf(abs(t), df_resid) if se > 0 else np.nan,
                         "better": "tie" if abs(estimate) < TIE else (a if sign * estimate > 0 else b),
                         "d_episode": estimate / within_sd if within_sd and within_sd > 0 else np.nan,
                         "d_seed_means": cohens_d(runs_a["mean"], runs_b["mean"]), "margin": raw_margin, "p_equivalence": p_equivalence})
        table = pd.DataFrame(rows)
        for p, adjusted in [("p", "p_holm"), ("p_equivalence", "p_equivalence_holm")]:
            table[adjusted] = np.nan
            tested = table[p].notna()
            if tested.any():
                table.loc[tested, adjusted] = holm(table.loc[tested, p])
        table["conclusion"] = np.where(table["p_holm"] < ALPHA, "different",
                                       np.where(table["p_equivalence_holm"] < ALPHA, "equivalent", "inconclusive"))
        tables.append(table)
    return pd.concat(tables, ignore_index=True)[CONTRAST_COLUMNS] if tables else pd.DataFrame(columns=CONTRAST_COLUMNS)


def society_tests(seed_means, aggregations, margin=EQUIVALENCE_MARGIN):
    """
    Every test of the metrics' run means, in each condition and over all of them (averaged_over_conditions):
        contrasts -- every aggregation against every society that isn't one, one family per condition and metric. The tests don't depend
            on which aggregation is PriENE, and its rows are picked out afterwards (selection.mark_priene): testing only the best of four
            would favour it by chance, as each has a shot at looking best
        aggregation_contrasts -- the aggregations against each other, a family of their own
        across_conditions -- all the conditions together (the function below)
    """
    averaged = averaged_over_conditions(seed_means)
    among = lambda societies: list(itertools.combinations(sorted(a for a in aggregations if a in societies), 2))
    both = lambda **kw: pd.concat([run_level_contrasts(means, margin=margin, **kw) for means in (seed_means, averaged)], ignore_index=True)
    return {"contrasts": both(focal=aggregations), "aggregation_contrasts": both(pairs=among),
            "across_conditions": across_conditions(seed_means, aggregations)}


def best_and_ties(seed_means, alpha=ALPHA):
    """
    For each condition and metric: each society's mean of its run means, the best society (the highest; the lowest if lower is better),
    and the societies not significantly different from it. Every pair is tested (run_level_contrasts, Holm over all the pairs), so
    picking out the best afterwards needs no further correction; with more pairs in the family than the main test's, it finds fewer
    differences. Returns {(condition, metric): (means, best, ties, worse)}: ties not significantly different from the best, worse
    significantly worse than it (a society in neither has no test against the best)
    """
    contrasts = run_level_contrasts(seed_means)
    result = {}
    for (condition, metric), group in seed_means.groupby(["test_condition", "metric"]):
        means = group.groupby("society")["mean"].mean()
        best = means.idxmin() if metric in LOWER_IS_BETTER else means.idxmax()
        family = contrasts[(contrasts["test_condition"] == condition) & (contrasts["metric"] == metric)
                           & ((contrasts["society_a"] == best) | (contrasts["society_b"] == best))]
        #a society with no test against the best (too few runs, or no p: no variation) isn't marked either way
        other = lambda rows: {b if a == best else a for a, b in zip(rows["society_a"], rows["society_b"])}
        result[(condition, metric)] = (means, best, other(family[family["p_holm"] >= alpha]), other(family[family["p_holm"] < alpha]))
    return result


# ── all the conditions together ─────────────────────────────────

def across_conditions(seed_means, aggregations=None):
    """
    One analysis per metric over all conditions at once. Every run was tested in every condition, so condition is a repeated
    measure of the run: a split-plot design, run_mean ~ seed + society + society:seed (the run) + condition + society:condition, with
    society tested against the run-to-run variation (society:seed) and condition and society:condition against the residual, their df
    corrected for non-sphericity (Greenhouse-Geisser). Tests, per metric:
      society -- do the societies differ, averaged over the conditions?
      condition -- do the conditions differ?
      society:condition -- does the gap between societies depend on the condition?
      aggregation:condition (with aggregations) -- the same among the aggregations only: does which aggregation does best depend on
        the condition? This is what justifies choosing PriENE per condition
    """
    rows = []
    for metric, data in seed_means.groupby("metric"):
        #a run without this metric in a condition unbalances the design: the metric isn't tested here, and the row says why, rather than
        #leaving it out silently
        problem = _unbalanced(data)
        if problem:
            rows.append({"metric": metric, "effect": "not tested", "note": problem})
            continue
        tests = _split_plot(data)
        if aggregations:
            among = _split_plot(data[data["society"].isin(aggregations)])
            tests += [{**t, "effect": "aggregation:condition"} for t in among if t["effect"] == "society:condition"]
        rows += [{"metric": metric, **t} for t in tests]
    return pd.DataFrame(rows, columns=["metric", "effect", "df_effect", "df_error", "F", "epsilon", "p", "error_term", "note"])


def _unbalanced(data):
    """Why one metric's run means can't go into the split-plot ANOVA (missing runs, too few societies or conditions), or None"""
    wide = data.pivot_table(index=["society", "training_seed"], columns="test_condition", values="mean")
    societies, seeds = wide.index.get_level_values(0).nunique(), wide.index.get_level_values(1).nunique()
    if societies < 2 or wide.shape[1] < 2:
        return "fewer than 2 societies or conditions"
    missing = int(wide.isna().sum().sum()) + (societies * seeds - len(wide)) * wide.shape[1]
    if missing:
        return f"{missing} run means missing (a run with no value of the metric in a condition)"
    return None


def _split_plot(data):
    """The split-plot ANOVA of across_conditions on one metric's run means (one row per society x seed x condition); [] if unbalanced"""
    if _unbalanced(data):
        return []
    wide = data.pivot_table(index=["society", "training_seed"], columns="test_condition", values="mean")
    societies = wide.index.get_level_values(0).nunique()
    seeds = wide.index.get_level_values(1).nunique()
    conditions = wide.shape[1]
    y = wide.to_numpy(dtype=float)
    society_of = wide.index.get_level_values(0).to_numpy()
    seed_of = wide.index.get_level_values(1).to_numpy()
    grand = y.mean()
    run_mean = y.mean(axis=1)
    society_mean = pd.Series(run_mean).groupby(society_of).transform("mean").to_numpy()
    seed_mean = pd.Series(run_mean).groupby(seed_of).transform("mean").to_numpy()
    condition_mean = y.mean(axis=0)
    cell = pd.DataFrame(y).groupby(society_of).transform("mean").to_numpy()  # society x condition means
    ss_society = conditions * ((society_mean - grand) ** 2).sum()
    ss_run_error = conditions * ((run_mean - society_mean - seed_mean + grand) ** 2).sum()  # society:seed
    ss_condition = len(y) * ((condition_mean - grand) ** 2).sum()
    ss_interaction = ((cell - society_mean[:, None] - condition_mean[None, :] + grand) ** 2).sum()
    #within-run residual: what's left once each run's mean and each society x condition cell are taken out
    ss_within_error = ((y - cell - run_mean[:, None] + society_mean[:, None]) ** 2).sum()
    df_society, df_run_error = societies - 1, (societies - 1) * (seeds - 1)
    df_condition, df_interaction = conditions - 1, (societies - 1) * (conditions - 1)
    df_within_error = societies * (seeds - 1) * (conditions - 1)
    #Greenhouse-Geisser epsilon, from the conditions' covariance within societies
    residual = y - cell
    covariance = residual.T @ residual / (len(y) - societies)
    basis = np.linalg.qr(np.vstack([np.ones(conditions), np.eye(conditions)[:-1]]).T)[0][:, 1:]
    m = basis.T @ covariance @ basis
    epsilon = float(min(1.0, max(1 / (conditions - 1), np.trace(m) ** 2 / ((conditions - 1) * np.trace(m @ m))))) if np.trace(m) > 0 else 1.0

    def test(effect, ss, df, ss_error, df_error, eps, error_term):
        if df_error < 1 or ss_error <= 0:
            return {"effect": effect, "df_effect": df, "df_error": df_error, "F": np.nan, "epsilon": eps, "p": np.nan, "error_term": error_term}
        f = (ss / df) / (ss_error / df_error)
        return {"effect": effect, "df_effect": df * eps, "df_error": df_error * eps, "F": f, "epsilon": eps,
                "p": float(stats.f.sf(f, df * eps, df_error * eps)), "error_term": error_term}
    #the seed (block) has its own sum of squares, which no test uses: it is taken out of the run-to-run error
    return [test("society", ss_society, df_society, ss_run_error, df_run_error, 1.0, "society:seed (between runs)"),
            test("condition", ss_condition, df_condition, ss_within_error, df_within_error, epsilon, "within runs"),
            test("society:condition", ss_interaction, df_interaction, ss_within_error, df_within_error, epsilon, "within runs")]

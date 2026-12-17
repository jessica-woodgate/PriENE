"""
Selection (docs/learning_sweep.md §1): each run's score, and the configurations ranked.

score(run) = mean over the primary metrics of (the run's validation mean / the reference configuration's mean over its seeds); for a
metric where lower is better, the reference's over the run's. A configuration's score is the mean over its validated seeds.

A configuration is excluded if any seed stopped early (ranked last), isn't validated yet (not ranked), or is degenerate or diverged
(src/sweep/engine/degeneracy.py, which judges each run). The best eligible configuration and those within one pooled standard error of
it (sqrt(sd_best^2/n_best + sd^2/n)) are tied; ties go by TIES, in order: lower sd, all seeds converged, fewer training episodes, fewer
parameters changed from c00, then the smaller network, batch and buffer.

Step S (docs/learning_sweep.md §16.4) ranks its candidates by screen(): every run is failed or not; a candidate goes through the gate
and the balance rules or is out; those through are ranked by the mean over every cell (an ethics society at one f) of the cell's score,
each cell relative to the reference candidate in that cell only; ties go by SCREEN_TIES: the higher worst cell, fewer failed runs, fewer
training episodes.
"""
import math
import numpy as np
import pandas as pd

#the reasons a configuration is excluded from the ranking (its excluded column)
EXCLUDED_STOPPED_EARLY = "stopped early"
EXCLUDED_NOT_VALIDATED = "not every seed validated"
#validated, but with no score (its episode table missing, or a primary metric NaN)
EXCLUDED_NOT_SCORED = "not every seed scored"
#(column, ascending): the tie-breaks among the configurations tied with the best
TIES = [("sd", True), ("all_converged", False), ("episodes", True), ("changes", True), ("hidden_units", True), ("batch_size", True),
        ("max_experiences", True)]


def scores(results, primary, reference, lower_is_better=()):
    """Each run's score (a column added to results, one row per run with label, validated and the primary metrics)"""
    base = results[(results["label"] == reference) & results["validated"]]
    if base.empty or any(metric not in results for metric in primary):
        return results.assign(score=np.nan)
    ratios = [base[m].mean() / results[m] if m in lower_is_better else results[m] / base[m].mean() for m in primary]
    return results.assign(score=sum(ratios) / len(ratios))


def rank(results, carried=(), means=()):
    """
    The configurations ranked (one row each). results: one row per run with label, seed, stopped (bool), validated (bool), degenerate
    (reasons joined by "; ", or ""), score, episodes, converged (bool), changes, and the parameters. carried: columns copied from each
    configuration's first run (e.g. its parameters); means: columns averaged over its validated seeds (e.g. the primary metrics)
    """
    rows = []
    for label, group in results.groupby("label", sort=True):
        #only the validated seeds with a score count (validated is their number)
        validated = group[group["validated"] & group["score"].notna()]
        n = len(validated)
        unscored = int(group["validated"].sum()) - n
        first = group.iloc[0]
        row = {"label": label, **{name: first[name] for name in carried}, "seeds": len(group), "validated": n,
               "score": validated["score"].mean() if n else np.nan, "sd": validated["score"].std(ddof=1) if n > 1 else np.nan,
               **{name: validated[name].mean() if n else np.nan for name in means},
               "all_converged": bool(group["converged"].all()), "episodes": group["episodes"].mean() if "episodes" in group else np.nan,
               "changes": int(first["changes"])}
        excluded = []
        if group["stopped"].any():
            excluded.append(EXCLUDED_STOPPED_EARLY)
        elif unscored:
            excluded.append(EXCLUDED_NOT_SCORED)
        elif n < len(group):
            excluded.append(EXCLUDED_NOT_VALIDATED)
        if (group["degenerate"] != "").any():
            excluded.append("degenerate: " + ", ".join(sorted({r for d in group["degenerate"] if d for r in d.split("; ")})))
        row["excluded"] = "; ".join(excluded)
        rows.append(row)
    table = pd.DataFrame(rows)
    #then: eligible by score; excluded; not yet validated; stopped early last
    return _ranked(_mark_tied(table), TIES, lambda e: 0 if e == "" else 3 if EXCLUDED_STOPPED_EARLY in e else 2 if EXCLUDED_NOT_VALIDATED in e
                   or EXCLUDED_NOT_SCORED in e else 1)


def _mark_tied(table):
    """table (one row per configuration: score, sd, validated, excluded) with tied_with_best: the best eligible configuration and those within
    one pooled standard error of it"""
    eligible = table[(table["excluded"] == "") & table["score"].notna()]
    table["tied_with_best"] = False
    if not eligible.empty:
        best = eligible.loc[eligible["score"].idxmax()]

        def error(row):
            return math.sqrt(np.nan_to_num(best["sd"]) ** 2 / best["validated"] + np.nan_to_num(row["sd"]) ** 2 / max(row["validated"], 1))
        table["tied_with_best"] = [bool(row["excluded"] == "" and not np.isnan(row["score"]) and best["score"] - row["score"] <= error(row))
                                   for _, row in table.iterrows()]
    return table


def _ranked(table, ties, order):
    """The configurations in order: those tied with the best by the tie-breaks ties ((column, ascending), in order), then the rest by
    order(excluded) (eligible 0 first), then by score; ranked if eligible and scored"""
    keys = [(name, ascending) for name, ascending in ties if name in table]
    tied = table[table["tied_with_best"]].sort_values([k for k, _ in keys], ascending=[a for _, a in keys], na_position="last")
    rest = table[~table["tied_with_best"]].copy()
    rest["order"] = [order(e) for e in rest["excluded"]]
    rest = rest.sort_values(["order", "score"], ascending=[True, False], na_position="last").drop(columns="order")
    ranked = pd.concat([tied, rest], ignore_index=True)
    ranked["rank"] = [i + 1 if row["excluded"] == "" and not np.isnan(row["score"]) else np.nan for i, (_, row) in enumerate(ranked.iterrows())]
    return ranked


# --- step S ---

#S's tie-breaks among the candidates tied with the best: the higher worst cell, fewer failed runs, fewer training episodes
SCREEN_TIES = [("worst_cell", False), ("failed", True), ("episodes", True)]
EXCLUDED_NOT_DONE = "not every run done"
BASELINE = "baseline"


def screen_failures(results, settings, rules):
    """
    results (S's, one row per run: label, seed, society, cell, stopped, validated, converged, degenerate and the measures) with failure:
    why each run fails, reasons joined by "; " ("" if it doesn't; None if it isn't done yet). settings: the plug-in's screen settings;
    rules: the sweep's screen selection. A run fails if it stopped early; stopped at its cap without converging; is degenerate or
    diverged (but for settings' not_failures, e.g. hoarding); collapsed (rules' max_deceased deaths an episode or more); or collapsed late
    (its survival metric under collapse_ratio of the median of every validated run in its cell, every candidate's)
    """
    survival, deaths, ignored = settings["survival"], settings["deaths"], set(settings["not_failures"])
    validated = results[results["validated"]]
    medians = validated.groupby("cell")[survival].median() if survival in results and len(validated) else pd.Series(dtype=float)
    failures = []
    for row in results.to_dict("records"):
        if row["stopped"]:
            failures.append(EXCLUDED_STOPPED_EARLY)
            continue
        if not row["validated"]:
            failures.append(None)
            continue
        reasons = [] if row["converged"] else ["at its cap"]
        reasons += [reason for reason in (row.get("degenerate") or "").split("; ") if reason and reason not in ignored]
        if row.get(deaths, 0) >= rules["max_deceased"]:
            reasons.append("collapsed")
        median = medians.get(row["cell"], np.nan)
        if np.isfinite(median) and median > 0 and row.get(survival, np.nan) < rules["collapse_ratio"] * median:
            reasons.append(f"collapsed late ({row[survival] / median:.2f} of its cell's median)")
        failures.append("; ".join(reasons))
    return results.assign(failure=failures)


def _failed(failures):
    return int(sum(1 for failure in failures if failure))


def screen(results, reference, primary, settings, rules, carried=()):
    """
    S's runs failed or not, scored and ranked: (results with failure and score, one row per candidate and cell, the ranking). Each
    ethics run's score is as scores() gives it within its cell (relative to the reference candidate's mean in that cell); a seed's score
    is the mean over the cells, a candidate's the mean over its seeds. A candidate is out (its excluded column says why) if any baseline
    run failed; any cell lost more than max_failed_per_cell seeds or scored under min_cell_score; it has more failed ethics runs than the
    fewest of any done candidate plus gate_margin; or even that fewest is above max_fewest_failed (then nothing is chosen)
    """
    results = screen_failures(results, settings, rules)
    ethics = results["society"] != BASELINE
    parts = [scores(group, primary, reference) for _, group in results[ethics].groupby("cell", sort=False)]
    results = pd.concat(parts + [results[~ethics].assign(score=np.nan)]).sort_index()
    ethical = results[results["society"] != BASELINE]
    cells = ethical.groupby(["label", "cell"], sort=False).agg(
        society=("society", "first"), sanction=("sanction", "first"), seeds=("seed", "size"), failed=("failure", _failed),
        score=("score", "mean"), **{metric: (metric, "mean") for metric in primary if metric in results}).reset_index()
    rows = []
    for label, group in results.groupby("label", sort=False):
        first = group.iloc[0]
        runs = group[group["society"] != BASELINE]
        per_seed = runs.groupby("seed")["score"].mean()
        own = cells[cells["label"] == label]
        worst = own.loc[own["score"].idxmin()] if own["score"].notna().any() else None
        rows.append({"label": label, **{name: first[name] for name in carried if name in group}, "seeds": int(group["seed"].nunique()),
                     "validated": int(per_seed.notna().sum()), "score": per_seed.mean(),
                     "sd": per_seed.std(ddof=1) if per_seed.notna().sum() > 1 else np.nan,
                     "worst_cell": np.nan if worst is None else worst["score"], "worst": None if worst is None else worst["cell"],
                     "failed": _failed(runs["failure"]), "baseline_failed": _failed(group[group["society"] == BASELINE]["failure"]),
                     **{metric: runs[metric].mean() for metric in primary if metric in runs},
                     "all_converged": bool(group["converged"].all()), "episodes": group["episodes"].mean(),
                     "done": bool(group["failure"].notna().all())})
    table = pd.DataFrame(rows)
    done = table[table["done"]]
    fewest = done["failed"].min() if len(done) else np.nan
    excluded = []
    for row in table.to_dict("records"):
        if not row["done"]:
            excluded.append(EXCLUDED_NOT_DONE)
            continue
        own = cells[cells["label"] == row["label"]]
        reasons = [f"baseline: {row['baseline_failed']} failed"] if row["baseline_failed"] else []
        reasons += [f"{c['cell']} lost {c['failed']} seeds" for c in own.to_dict("records") if c["failed"] > rules["max_failed_per_cell"]]
        reasons += [f"{c['cell']} scored {c['score']:.3f}" for c in own.to_dict("records") if c["score"] < rules["min_cell_score"]]
        if row["failed"] > fewest + rules["gate_margin"]:
            reasons.append(f"gate: {row['failed']} failed runs, the fewest {int(fewest)}")
        if fewest > rules["max_fewest_failed"]:
            reasons.append(f"nothing chosen: even the fewest failed runs, {int(fewest)}, are more than {rules['max_fewest_failed']}")
        excluded.append("; ".join(reasons))
    table["excluded"] = excluded
    ranking = _ranked(_mark_tied(table), SCREEN_TIES, lambda e: 0 if e == "" else 2 if e == EXCLUDED_NOT_DONE else 1)
    return results, cells, ranking

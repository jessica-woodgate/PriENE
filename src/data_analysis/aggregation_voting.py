"""
Choosing among the aggregations by voting, next to the current rule (step 1 of docs/data_analysis.md, multiseed_analysis.selection),
which stays as it is and still decides which aggregation the tests and tables call PriENE. Descriptive ranking only: nothing is tested.

    python -m src.data_analysis.aggregation_voting configs/experiments/harvest_final.yaml

The candidates are the aggregations. Each (metric, training seed) is one voter with one vote: it ranks the candidates by their run means
of that metric at that seed, best first in the metric's own direction. Two ways of counting the same ballots:
    Borda count -- with n candidates, a ballot gives its first n - 1 points and its last 0; tied candidates share their positions' points
    Condorcet -- the candidates head to head, by how many ballots rank one strictly above the other. The Condorcet winner beats every
        other; there may be none (a cycle, or a drawn pair), so the Schulze method (strongest paths) gives the full ranking, and the
        Copeland score (pairwise wins minus losses) is a cross-check

Reads the analysis's results on the original metrics in <experiment folder>/analysis/ (analysis_shared/ and analysis_agent_totals/'s
per_seed.csv, and the latter's selection.csv: the current rule's choice) and writes into <experiment folder>/analysis/analysis_voting/:
    ranking.csv -- per condition, a row per aggregation: Borda total, mean and rank, Copeland score, Schulze rank, the current rule's rank
    condorcet.csv -- per condition: the ballots used and dropped, the Condorcet winner (if any), the cycles, and each method's winner
    ballots.csv -- every ballot: each aggregation's rank on it (1 = best; tied ones share the mean of their positions)
    pairwise/<condition>.csv -- the ballots ranking the row's aggregation strictly above the column's
    pairwise.png -- the same as heatmaps, a panel per condition
    summary.md -- whether the methods agree on the winner, and where they don't, the head-to-heads behind it
    provenance.json -- commit, package versions, arguments, and the checksums of the inputs and outputs
Conditions as the current rule's: each test condition on its own, and all_conditions (each run's mean over them). One experiment is one
environment; environments are never pooled.
"""
import argparse
import json
import logging
import os

import numpy as np
import pandas as pd

from src.data_analysis import multiseed_analysis as msa

LOGGER = logging.getLogger(__name__)
FOLDER = "analysis_voting"
#what to do with a ballot on which a candidate has no value
DROP, WORST, ERROR = "drop", "worst", "error"
#the pairwise heatmap: the share of ballots the row wins, from the column's side through an even split (neutral) to the row's
HEATMAP_COLOURS = ["#ec4647", "#efefef", "#257de0"]


# ── ballots ─────────────────────────────────────────────────────

def rank_values(values, lower_is_better=False, atol=0.0, rtol=0.0):
    """
    One ballot: each candidate's rank by its value (a Series with no missing value), 1 = best, tied candidates sharing the mean of the
    positions they cover. Two values are tied if they differ by at most atol + rtol x the larger of their sizes (default: only if equal).
    Candidates next to each other in order are compared, so ties chain: if a ties b and b ties c, all three are tied (otherwise "tied"
    wouldn't give a ranking)
    """
    ordered = values.sort_values(ascending=lower_is_better, kind="stable")
    numbers = ordered.to_numpy(dtype=float)
    gaps, sizes = np.abs(np.diff(numbers)), np.maximum(np.abs(numbers[1:]), np.abs(numbers[:-1]))
    groups = np.concatenate([[0], np.cumsum(gaps > atol + rtol * sizes)])
    positions = pd.Series(np.arange(1, len(ordered) + 1, dtype=float), index=ordered.index)
    return positions.groupby(groups).transform("mean").reindex(values.index)


def build_ballots(run_means, candidates, metrics, lower_is_better, atol=0.0, rtol=0.0, missing=DROP):
    """
    Every (metric, training seed)'s ballot, from one condition's run means (per_seed.csv's rows: metric, society, training_seed, mean).
    missing: a ballot on which a candidate has no value is dropped with a warning (drop), kept with those candidates tied last (worst;
    still dropped if no candidate has a value), or refused (error).
    Returns (ballots: a row per metric and training_seed, a column per candidate, its rank), [the (metric, seed) dropped]
    """
    if missing not in (DROP, WORST, ERROR):
        raise ValueError(f"missing must be {DROP}, {WORST} or {ERROR}, not {missing!r}")
    candidates, metrics = list(candidates), list(metrics)
    data = run_means[run_means["society"].isin(candidates) & run_means["metric"].isin(metrics)]
    for name, wanted, found in [("candidates", candidates, set(data["society"])), ("metrics", metrics, set(data["metric"]))]:
        if set(wanted) - found:
            raise ValueError(f"{name} with no results: {sorted(set(wanted) - found)}")
    repeated = data.duplicated(["metric", "training_seed", "society"])
    if repeated.any():
        raise ValueError(f"{int(repeated.sum())} repeated values of a candidate's metric at a seed (more than one condition's?)")
    #every metric at every seed, so one that no candidate has is noticed too
    voters = pd.MultiIndex.from_product([metrics, sorted(data["training_seed"].unique())], names=["metric", "training_seed"])
    values = data.pivot(index=["metric", "training_seed"], columns="society", values="mean").reindex(index=voters, columns=candidates)
    rows, dropped = {}, []
    for voter, row in values.iterrows():
        lower = voter[0] in lower_is_better
        absent = row.index[row.isna()]
        if len(absent):
            problem = f"ballot {voter[0]}, seed {voter[1]}: no value for {', '.join(absent)}"
            if missing == ERROR:
                raise ValueError(problem)
            if missing == DROP or len(absent) == len(row):
                LOGGER.warning("%s; dropped", problem)
                dropped.append(voter)
                continue
            LOGGER.warning("%s; ranked last", problem)
        ranks = rank_values(row.dropna(), lower, atol, rtol).reindex(row.index)
        rows[voter] = ranks.fillna(len(row) - (len(absent) - 1) / 2)
    ballots = pd.DataFrame.from_dict(rows, orient="index", columns=candidates, dtype=float)
    if rows:
        ballots.index = pd.MultiIndex.from_tuples(list(rows), names=voters.names)
    return ballots, dropped


def standing(scores):
    """Ranks from scores where higher is better, 1 = best; equal scores share the better rank (1, 1, 3), but for float noise"""
    return scores.round(9).rank(ascending=False, method="min").astype(int)


# ── Borda ───────────────────────────────────────────────────────

def borda(ballots):
    """Each candidate's Borda total and mean over the ballots, and its rank by them. A ballot gives a candidate n - its rank points:
    n - 1 for first, 0 for last, and, as tied candidates' rank is the mean of their positions, the mean of those positions' points"""
    points = ballots.shape[1] - ballots
    return pd.DataFrame({"borda_total": points.sum(), "borda_mean": points.mean(), "borda_rank": standing(points.sum())})


# ── Condorcet, Copeland and Schulze ─────────────────────────────

def pairwise_matrix(ballots):
    """d[i][j]: the number of ballots ranking i strictly above j (a tie counts for neither)"""
    ranks = ballots.to_numpy()
    counts = (ranks[:, :, None] < ranks[:, None, :]).sum(axis=0)
    return pd.DataFrame(counts, index=list(ballots.columns), columns=list(ballots.columns))


def condorcet_winner(pairwise):
    """The candidate that beats every other head to head, or None"""
    beats = pairwise.to_numpy() > pairwise.to_numpy().T
    winners = np.flatnonzero(beats.sum(axis=1) == len(pairwise) - 1)
    return pairwise.index[winners[0]] if len(winners) else None


def majority_cycles(pairwise):
    """Every cycle of head-to-head wins, each once, as a list of candidates: each beats the next, and the last beats the first. (Their
    number can grow exponentially with the candidates: meant for a handful)"""
    beats = pairwise.to_numpy() > pairwise.to_numpy().T
    cycles = []

    def extend(path):
        for following in np.flatnonzero(beats[path[-1]]):
            if following == path[0]:
                cycles.append([pairwise.index[i] for i in path])
            elif following > path[0] and following not in path:
                extend(path + [following])
    for start in range(len(pairwise)):
        extend([start])
    return cycles


def copeland(pairwise):
    """Each candidate's head-to-head wins minus its losses"""
    beats = pairwise.to_numpy() > pairwise.to_numpy().T
    return pd.Series(beats.sum(axis=1) - beats.sum(axis=0), index=pairwise.index)


def strongest_paths(pairwise):
    """Schulze's p[i][j]: over the paths from i to j along head-to-head wins, the largest strength, a path's strength being its weakest
    win's number of ballots ("winning votes"); 0 without a path"""
    d = pairwise.to_numpy()
    p = np.where(d > d.T, d, 0)
    for k in range(len(p)):
        p = np.maximum(p, np.minimum(p[:, [k]], p[[k], :]))
    np.fill_diagonal(p, 0)
    return pd.DataFrame(p, index=pairwise.index, columns=pairwise.columns)


def schulze_ranks(pairwise):
    """
    The Schulze ranking, 1 = best: i is above j if the strongest path from i to j is stronger than from j to i. A candidate's rank is 1 +
    the number above it. "Above" is transitive, so this always respects it; candidates with equally many above them share a rank
    """
    p = strongest_paths(pairwise).to_numpy()
    return pd.Series(1 + (p.T > p).sum(axis=1), index=pairwise.index)


# ── every method on one condition, and on all ───────────────────

def current_ranks(chosen_table):
    """Each aggregation's rank by the current rule, from one condition's rows of selection.csv: the chosen (after any tie-break) first,
    the others by their mean rank over the metrics"""
    table = chosen_table.set_index("aggregation")
    return standing(-table["mean_rank"].where(~table["selected"].astype(bool), 0.0))


def vote(ballots):
    """Every voting method on one condition's ballots: {"ranking": a row per candidate, "pairwise", "condorcet_winner", "cycles"}"""
    if ballots.empty:
        raise ValueError("no ballots to count")
    pairwise = pairwise_matrix(ballots)
    ranking = borda(ballots).assign(copeland_score=copeland(pairwise), schulze_rank=schulze_ranks(pairwise))
    return {"ranking": ranking, "pairwise": pairwise, "condorcet_winner": condorcet_winner(pairwise), "cycles": majority_cycles(pairwise)}


def vote_by_condition(seed_means, chosen_table, candidates, metrics, lower_is_better, atol=0.0, rtol=0.0, missing=DROP):
    """
    Every condition's vote, and all_conditions' (each run's mean over the conditions), as the current rule groups them. seed_means:
    per_seed.csv's rows; chosen_table: selection.csv. Returns {condition: vote's results, with "ballots", "dropped", "current_rank" in
    the ranking, and "means" (the candidates' means over seeds, metrics x candidates: what the current rule ranks)}
    """
    every = pd.concat([seed_means, msa.averaged_over_conditions(seed_means)], ignore_index=True)
    results = {}
    for condition in sorted(seed_means["test_condition"].unique()) + [msa.ALL_CONDITIONS]:
        group = every[every["test_condition"] == condition]
        ballots, dropped = build_ballots(group, candidates, metrics, lower_is_better, atol, rtol, missing)
        result = vote(ballots)
        result["ranking"]["current_rank"] = current_ranks(chosen_table[chosen_table["test_condition"] == condition])
        means = group.pivot_table(index="metric", columns="society", values="mean", aggfunc="mean").reindex(index=metrics, columns=candidates)
        results[condition] = {**result, "ballots": ballots, "dropped": dropped, "means": means}
    return results


def winners(ranking, column):
    """The candidates ranked first by a method (several if tied)"""
    return sorted(ranking.index[ranking[column] == 1])


METHODS = {"current": "current_rank", "borda": "borda_rank", "schulze": "schulze_rank"}


def condorcet_table(results):
    """condorcet.csv: one row per condition"""
    rows = []
    for condition, result in results.items():
        first = {name: winners(result["ranking"], column) for name, column in METHODS.items()}
        rows.append({"test_condition": condition, "ballots": len(result["ballots"]), "ballots_dropped": len(result["dropped"]),
                     "ballots_with_ties": int((result["ballots"].nunique(axis=1) < result["ballots"].shape[1]).sum()),
                     "condorcet_winner": result["condorcet_winner"] or "none",
                     "cycles": "; ".join(" > ".join(c + c[:1]) for c in result["cycles"]) or "none",
                     **{f"{name}_winner": "/".join(w) for name, w in first.items()},
                     "all_agree": len({tuple(w) for w in first.values()}) == 1})
    return pd.DataFrame(rows)


def ranking_table(results):
    """ranking.csv: a row per condition and aggregation, in Schulze's order"""
    tables = [result["ranking"].rename_axis("aggregation").reset_index().sort_values(["schulze_rank", "borda_rank", "aggregation"])
              .assign(test_condition=condition) for condition, result in results.items()]
    table = pd.concat(tables, ignore_index=True)
    return table[["test_condition", "aggregation", "borda_total", "borda_mean", "borda_rank", "copeland_score", "schulze_rank", "current_rank"]]


# ── writing ─────────────────────────────────────────────────────

def pairwise_plot(results, path):
    """pairwise.png: a panel per condition; each cell the number of ballots ranking its row above its column, coloured by the share"""
    plt = msa._pyplot()
    from matplotlib.colors import LinearSegmentedColormap
    colours = LinearSegmentedColormap.from_list("head_to_head", HEATMAP_COLOURS)
    columns = 3
    rows = -(-len(results) // columns)
    figure, grid = plt.subplots(rows, columns, figsize=(3.7 * columns, 3.3 * rows + 0.8), squeeze=False, layout="constrained")
    image = None
    for axes in grid.flat[len(results):]:
        axes.set_visible(False)
    for axes, (condition, result) in zip(grid.flat, results.items()):
        pairwise, names = result["pairwise"], list(result["pairwise"].index)
        share = pairwise.to_numpy(dtype=float) / len(result["ballots"])
        np.fill_diagonal(share, np.nan)
        image = axes.imshow(share, cmap=colours, vmin=0, vmax=1)
        for i in range(len(names)):
            for j in range(len(names)):
                if i != j:
                    axes.text(j, i, str(pairwise.iat[i, j]), ha="center", va="center", fontsize=10,
                              color="white" if abs(share[i, j] - 0.5) > 0.35 else "#191919")
        axes.set_xticks(range(len(names)), names, fontsize=8)
        axes.set_yticks(range(len(names)), names, fontsize=8)
        axes.set_xticks(np.arange(-0.5, len(names)), minor=True)
        axes.set_yticks(np.arange(-0.5, len(names)), minor=True)
        axes.grid(which="minor", color="white", linewidth=2)
        axes.tick_params(which="both", length=0)
        for side in axes.spines.values():
            side.set_visible(False)
        axes.set_title(f"{condition}\n({len(result['ballots'])} ballots; Condorcet winner: {result['condorcet_winner'] or 'none'})", fontsize=9)
    bar = figure.colorbar(image, ax=grid, shrink=0.5, ticks=[0, 0.5, 1], format=lambda v, _: f"{v:.0%}")
    bar.set_label("share of ballots ranking the row above the column", fontsize=9)
    bar.outline.set_visible(False)
    figure.suptitle("Aggregations head to head: ballots ranking the row above the column", fontsize=11)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def head_to_head(result, a, b, lower_is_better):
    """How a and b compare as the vote sees them (ballots, and each seed's) and as the current rule does (metrics of the seeds' means)"""
    ballots, means = result["ballots"], result["means"]
    above = ballots[a] < ballots[b]
    below = ballots[a] > ballots[b]
    by_seed = pd.DataFrame({"above": above, "below": below}).groupby(level="training_seed").sum()
    sign = np.array([-1 if metric in lower_is_better else 1 for metric in means.index])
    difference = (means[a] - means[b]) * sign
    seeds = ", ".join(f"seed {seed} {row.above}–{row.below}" for seed, row in by_seed.iterrows())
    return (f"{a} against {b}: {int(above.sum())}–{int(below.sum())} on ballots ({seeds}); on the metrics' means over the seeds, "
            f"{int((difference > 0).sum())}–{int((difference < 0).sum())}")


EXPLANATION = """## How to read this

**Candidates and voters.** The candidates are the aggregations ({candidates}). Each (metric, training seed) is one voter with one equal
vote, ranking the candidates by their run means: {metrics} metrics × {seeds} seeds = {ballots} ballots per condition. Lower is better
on {lower}; higher is better on the rest. No norm metric votes.

**How the current rule differs from the vote.** The current rule averages each metric over the seeds first, then ranks the candidates
once per metric and averages those ranks. That is a Borda count with one ballot per metric ({metrics}) instead of one per metric and
seed ({ballots}). So:
- in the current rule, the *size* of a seed's result counts: one run that is far worse (or better) than the others can move a
  candidate's mean, and so its rank, on many metrics at once;
- in the vote, each seed only says who did better, not by how much: a very bad run costs a candidate no more than a narrow last place.
Neither is more correct. The current rule asks which aggregation has the best average outcome; the vote asks which is most often
ahead of the others.

**Borda and Condorcet.** Borda counts positions, so it rewards a candidate that is rarely last. Condorcet counts only who wins each
pair, so it rewards one that beats each other candidate on more ballots, however badly it does on the rest.

**The grouping.** As the current rule's:
- *each test condition* votes on its own, so its result says which aggregation is preferred in that condition;
- *{all}* is not those votes added up. Each run's metrics are first averaged over the {conditions} conditions, then vote once:
  {ballots} ballots, not {pooled}. Conditions where a metric takes larger values or varies more therefore weigh more on it, and an
  aggregation's good and bad conditions offset each other by size. Pooling the {pooled} ballots instead would give every condition an
  equal say, but count each trained network {conditions} times. It isn't done here.

The ballots aren't independent: the metrics are related, and one seed's {metrics} ballots come from the same trained networks. A large
lead in ballots is not a measure of certainty. This is a description; nothing is tested."""


def summary(results, lower_is_better):
    """summary.md"""
    table = condorcet_table(results)
    first = next(iter(results.values()))
    metrics = len(first["means"])
    seeds = first["ballots"].index.get_level_values("training_seed").nunique()
    conditions = len(results) - 1
    disagree = table[~table["all_agree"]]
    cell = lambda row, name: row[f"{name}_winner"]
    lines = ["# Choosing among the aggregations by voting", "",
             "Borda count and Condorcet (with Schulze's ranking) next to the current rule (docs/data_analysis.md, step 1), which still "
             "decides which aggregation the tests and tables call PriENE.", "",
             f"**All three methods agree on the winner in {len(table) - len(disagree)} of {len(table)} condition sets.** "
             f"Borda and Schulze agree in {int((table['borda_winner'] == table['schulze_winner']).sum())}, the current rule and Borda in "
             f"{int((table['current_winner'] == table['borda_winner']).sum())}, the current rule and Schulze in "
             f"{int((table['current_winner'] == table['schulze_winner']).sum())}.", "",
             "| condition | current rule | Borda | Schulze | Condorcet winner | cycles | all agree |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['test_condition']} | {cell(r, 'current')} | {cell(r, 'borda')} | {cell(r, 'schulze')} | {r['condorcet_winner']} | "
              f"{r['cycles']} | {'yes' if r['all_agree'] else 'no'} |" for _, r in table.iterrows()]
    if table["ballots_dropped"].sum():
        lines += ["", "**Ballots dropped (a candidate had no value):** " + "; ".join(
            f"{c}: " + ", ".join(f"{m} seed {s}" for m, s in r["dropped"]) for c, r in results.items() if r["dropped"]) + "."]
    else:
        lines += ["", "No ballot was dropped."]
    lines += ["", EXPLANATION.format(candidates=", ".join(first["ballots"].columns), metrics=metrics, seeds=seeds, ballots=metrics * seeds,
                                     lower=", ".join(m for m in first["means"].index if m in lower_is_better) or "none of them",
                                     all=msa.ALL_CONDITIONS, conditions=conditions, pooled=metrics * seeds * conditions)]
    lines += ["", "## Where the methods differ", ""]
    for _, r in disagree.iterrows():
        result = results[r["test_condition"]]
        groups = {name: cell(r, name).split("/") for name in METHODS}
        pairs = {tuple(sorted((a, b))) for one in groups.values() for other in groups.values() for a in one for b in other if a != b}
        lines.append(f"- **{r['test_condition']}**: current rule {cell(r, 'current')}, Borda {cell(r, 'borda')}, Schulze {cell(r, 'schulze')}.")
        lines += [f"  - {head_to_head(result, a, b, lower_is_better)}." for a, b in sorted(pairs)]
    if disagree.empty:
        lines.append("Nowhere: every method has the same winner in every condition set.")
    lines += ["", "## Rankings", ""]
    for condition, result in results.items():
        ranking = result["ranking"].sort_values(["schulze_rank", "borda_rank"])
        lines += [f"### {condition}", "", "| aggregation | Borda total | Borda mean | Borda rank | Copeland | Schulze rank | current rank |",
                  "|---|---|---|---|---|---|---|"]
        lines += [f"| {name} | {row.borda_total:g} | {row.borda_mean:.2f} | {row.borda_rank:g} | {row.copeland_score:+g} | "
                  f"{row.schulze_rank:g} | {row.current_rank:g} |" for name, row in ranking.iterrows()] + [""]
    return "\n".join(lines)


def read_inputs(analysis):
    """The original metrics' run means (analysis_shared/ and the original calculation's per_seed.csv, the selection metrics only), the
    current rule's choices (the original calculation's selection.csv), and the paths read"""
    original = msa.location_folder(analysis, msa.environments.ORIGINAL_CALCULATION)
    paths = [os.path.join(msa.location_folder(analysis, msa.SHARED), "per_seed.csv"), os.path.join(original, "per_seed.csv"),
             os.path.join(original, "selection.csv")]
    absent = [p for p in paths if not os.path.exists(p)]
    if absent:
        raise FileNotFoundError(f"{', '.join(absent)}: run multiseed_analysis with --aggregations first")
    seed_means = pd.concat([pd.read_csv(p) for p in paths[:2]], ignore_index=True)
    return seed_means[seed_means["metric"].isin(msa.SELECTION_METRICS)], pd.read_csv(paths[2]), paths


def analyse(path, analysis=None, out=None, atol=0.0, rtol=0.0, missing=DROP, plots=True, log=print):
    folder = msa.experiment_folder(path)
    analysis = analysis or os.path.join(folder, "analysis")
    out = out or os.path.join(analysis, FOLDER)
    seed_means, chosen_table, inputs = read_inputs(analysis)
    if os.path.abspath(out) in {os.path.abspath(analysis)} | {os.path.abspath(os.path.dirname(p)) for p in inputs}:
        raise ValueError("the vote is written next to the current analysis's results, never into them")
    candidates = sorted(chosen_table["aggregation"].unique())
    metrics = [m for m in msa.SELECTION_METRICS if m in set(seed_means["metric"])]
    results = vote_by_condition(seed_means, chosen_table, candidates, metrics, msa.LOWER_IS_BETTER, atol, rtol, missing)
    os.makedirs(os.path.join(out, "pairwise"), exist_ok=True)
    ranking, condorcet = ranking_table(results), condorcet_table(results)
    ranking.to_csv(os.path.join(out, "ranking.csv"), index=False)
    condorcet.to_csv(os.path.join(out, "condorcet.csv"), index=False)
    pd.concat({c: r["ballots"] for c, r in results.items()}, names=["test_condition"]).to_csv(os.path.join(out, "ballots.csv"))
    for condition, result in results.items():
        result["pairwise"].to_csv(os.path.join(out, "pairwise", f"{condition}.csv"), index_label="ranked_above")
    if plots:
        pairwise_plot(results, os.path.join(out, "pairwise.png"))
    with open(os.path.join(out, "summary.md"), "w") as file:
        file.write(summary(results, msa.LOWER_IS_BETTER))
    arguments = {"experiment": path, "analysis": analysis, "out": out, "atol": atol, "rtol": rtol, "missing": missing,
                 "candidates": candidates, "metrics": metrics, "lower_is_better": sorted(set(metrics) & msa.LOWER_IS_BETTER)}
    record = msa.provenance(folder, out, arguments, ["pairwise"])
    #what the vote read: the current analysis's outputs (the test reports behind them are record["inputs"])
    record["analysis_inputs"] = {os.path.relpath(p, folder): msa.file_sha256(p) for p in inputs}
    with open(os.path.join(out, "provenance.json"), "w") as file:
        json.dump(record, file, indent=2)
    if record["uncommitted_changes"]:
        log("WARNING: the analysis code has uncommitted changes (recorded in provenance.json)")
    log(f"vote written to {out}")
    return {"results": results, "ranking": ranking, "condorcet": condorcet, "out": out}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", help="An experiment's folder or its experiment file (as multiseed_analysis takes)")
    parser.add_argument("--analysis", help="The current analysis's folder to read (default <experiment folder>/analysis)")
    parser.add_argument("--out", help=f"Where to write (default <experiment folder>/analysis/{FOLDER})")
    parser.add_argument("--atol", type=float, default=0.0, help="Values within atol + rtol x their size are tied (default: only if equal)")
    parser.add_argument("--rtol", type=float, default=0.0)
    parser.add_argument("--missing", choices=[DROP, WORST, ERROR], default=DROP,
                        help="A ballot with a value missing: dropped with a warning, kept with those candidates last, or an error")
    args = parser.parse_args()
    analyse(args.experiment, args.analysis, args.out, args.atol, args.rtol, args.missing)


if __name__ == "__main__":
    main()

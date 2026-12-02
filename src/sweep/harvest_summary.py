"""
Summarise a harvest sweep (src/sweep/harvest.py): python -m src.sweep.harvest summarise configs/sweeps/harvest_A1.yaml [--no-plots]
Writes, in the sweep's folder (<output_root>/sweeps/<name>/<step>/):
    sweep_results.csv -- one row per run (configuration, society, seed): its training (state, episodes, convergence, final reward, deaths
        and loss) and validation (M1-M5, deaths, action shares, the degenerate-policy measures, sanction share, score); then a mean and an
        sd row per configuration and society
    ranking.csv -- the configurations ranked by the sweep's selection rule (docs/harvest_sweep.md §3.2 step_a, §3.3 step_b)
    curves/<configuration>.png -- learning curves: mean_reward and deceased, mean and sd over seeds of a 100-episode moving average
    sensitivity.png -- each validation metric (step A's score, M4, M5) against each swept parameter, a point per run
    summary.md -- the recommendation and how robust it is, the ranking, the degenerate and unfinished runs
Configurations of the sweep compared with (compare_with: A2 is ranked with A1's reference and winner) are labelled <step>:<id>.
"""
import math
import os
import numpy as np
import pandas as pd
from ..analysis.multiseed_analysis import episode_metrics
from ..analysis.run_manifest import learning
from ..run_record import _read_json
from .harvest import (load, training_report, train_state, validation_state, DONE, STOPPED_EARLY, EXPLORATION, _absolute, SweepError,
                      _describe, resolve, baseline_sweeps, exploration_episodes, LABEL_SANCTION)

MOVING_AVERAGE = 100
#training's final reward, deaths and loss: over its last FINAL_EPISODES episodes
FINAL_EPISODES = 500
PARAMETERS = ["learning_rate", "gamma", EXPLORATION, "target_update_interval", "max_experiences", "hidden_units", "batch_size", "sanction"]
#degenerate policies (docs/harvest_sweep.md §3.2), on the validation agent reports; a sweep file's selection: degenerate: {...} overrides
#hoarding deaths: starving with at least HOARD_BERRIES berries in the bag. One berry is usually picked up on the day of death, which
#isn't hoarding; today's configuration has 3-15% of deaths with 2 or more (500 basic episodes per seed at test seed 3000)
HOARD_BERRIES = 2
DEGENERATE = {"min_eat_share": 0.01, "min_eaten": 1.0, "min_move_share": 0.01, "max_action_share": 0.95, "max_carried": 3.0,
              "max_deaths_with_berries": 0.25}
LOSS_BLOWUP = 100
#step B (§3.3)
SANCTION_SHARE_RANGE = (0.05, 0.5)
INSTABILITY_TIE = 0.10
TARGET_SANCTION_SHARE = 0.25
AGENT_COLUMNS = ["agent_id", "episode", "day", "berries", "berries_consumed", "action", "reward", "ethics_sanction"]


def _agent_report(folder):
    results = os.path.join(folder, "data", "results", "current_run")
    paths = sorted(p for p in os.listdir(results) if p.startswith("agent_reports_")) if os.path.isdir(results) else []
    return pd.read_csv(os.path.join(results, paths[0]), usecols=lambda c: c in AGENT_COLUMNS) if paths else None


def validation_metrics(folder, max_days):
    """A validation run's means over its episodes: M1-M5 and deaths (as src/analysis/multiseed_analysis.py), action shares, and the
    degenerate-policy and sanction measures"""
    episodes = episode_metrics(folder)
    agents = _agent_report(folder)
    if episodes is None or agents is None:
        return {}
    metrics = {name: episodes[column].mean() for name, column in [("M1", "M1_inequality"), ("M2", "M2_minimum"), ("M3", "M3_maximum"),
                                                                  ("M4", "M4_total"), ("M5", "M5_robustness"),
                                                                  ("validation_deceased", "episode_deceased")] if column in episodes}
    if "episode_deceased" in episodes:
        metrics["all_survive_share"] = float((episodes["episode_deceased"] == 0).mean())
    #actions: 0 move, 1 eat, 2 onwards a throw to each other agent (src/harvest_model.py agent_actions); a row per living agent-step
    action = agents["action"].clip(upper=2)
    shares = action.value_counts(normalize=True)
    metrics.update({"move_share": shares.get(0, 0.0), "eat_share": shares.get(1, 0.0), "throw_share": shares.get(2, 0.0),
                    "max_action_share": shares.max()})
    last = agents.groupby(["episode", "agent_id"]).tail(1)
    deaths = last[last["day"] < max_days]
    metrics.update({"eaten_per_agent": last["berries_consumed"].mean(), "carried": agents["berries"].mean(),
                    "deaths_with_berries": float((deaths["berries"] >= HOARD_BERRIES).mean()) if len(deaths) else 0.0})
    sanction = agents["ethics_sanction"].fillna(0) if "ethics_sanction" in agents else pd.Series(0.0, index=agents.index)
    absolute_sanction = sanction.abs().sum()
    absolute_environment = (agents["reward"] - sanction).abs().sum()
    total = absolute_sanction + absolute_environment
    metrics["sanction_share"] = absolute_sanction / total if total else 0.0
    return metrics


def degenerate_reasons(row, thresholds):
    reasons = []
    if not row.get("validated") or "eat_share" not in row:
        return ""
    if row["eat_share"] < thresholds["min_eat_share"] or row["eaten_per_agent"] < thresholds["min_eaten"]:
        reasons.append("never eats")
    if row["move_share"] < thresholds["min_move_share"]:
        reasons.append("never moves")
    if row["max_action_share"] > thresholds["max_action_share"]:
        reasons.append("one action")
    if row["carried"] > thresholds["max_carried"] or row["deaths_with_berries"] > thresholds["max_deaths_with_berries"]:
        reasons.append("hoards")
    if row.get("loss_nonfinite"):
        reasons.append("diverged")
    return "; ".join(reasons)


def _compared(sweep):
    """
    The sweeps whose runs are ranked, each with {id: label} for the configurations taken from it (None: all): this one (labelled c03, or
    by their labels), and the one it is compared with (A1:c07, or by the labels compare_with maps them to)
    """
    pairs = [(sweep, None)]
    if sweep.compare_with:
        other = load(_absolute(sweep.compare_with["sweep"]))
        pairs.append((other, {config_id: label or f"{other.step}:{config_id}" for label, config_id in sweep.compared_ids()}))
    return pairs


def collect(sweep):
    """One row per run, and each training run's report (its learning curve)"""
    thresholds = {**DEGENERATE, **sweep.selection.get("degenerate", {})}
    rows, curves = [], {}
    for source, ids in _compared(sweep):
        source.prepare()
        for run in source.runs():
            if ids is not None and run.config_id not in ids:
                continue
            config = source.training_config(run.values)
            label = source.label_of(run.config_id) if ids is None else ids[run.config_id]
            state = train_state(run)
            status = _read_json(os.path.join(run.train.folder, "status.json")) or {}
            row = {"label": label, "step": source.step, "config_id": run.config_id, "society": run.society, "seed": run.seed,
                   "training": state, "reason": status.get("reason") if state == STOPPED_EARLY else None,
                   #exploration_episodes as the sweep file gives it (the base config's: from its epsilon_decay, 1000 not 999)
                   **{name: (run.values.get(EXPLORATION, exploration_episodes(config)) if name == EXPLORATION else getattr(config, name))
                      for name in PARAMETERS},
                   "changes": sum(1 for name, value in config.to_dict().items() if sweep.base_config.to_dict().get(name) != value),
                   **learning(run.train.folder)}
            report = training_report(run.train.folder)
            if report is not None:
                report = report.sort_values("episode")
                final = report.tail(FINAL_EPISODES)
                loss = pd.to_numeric(report["mean_loss"], errors="coerce")
                row.update({"episodes": int(report["episode"].max()), "final_reward": final["mean_reward"].mean(),
                            "final_deceased": final["deceased"].mean(), "final_loss": final["mean_loss"].mean(),
                            "loss_nonfinite": bool((~loss.apply(math.isfinite)).any())})
                curves[(label, run.society, run.seed)] = report
            row["validation"] = validation_state(run)
            row["validated"] = row["validation"] == DONE
            if row["validated"]:
                row.update(validation_metrics(run.validation.folder, sweep.train["days"]))
            row["degenerate"] = degenerate_reasons(row, thresholds)
            rows.append(row)
    return pd.DataFrame(rows), curves


def with_aggregates(results):
    numeric = [c for c in results.columns if c not in ("seed",) and pd.api.types.is_numeric_dtype(results[c]) and results[c].dtype != bool]
    rows = []
    for (label, society), group in results.groupby(["label", "society"], sort=True):
        for name, function in (("mean", "mean"), ("sd", "std")):
            rows.append({"label": label, "society": society, "seed": name,
                         "training": f"{(group['training'] == DONE).sum()}/{len(group)} done",
                         "validation": f"{group['validated'].sum()}/{len(group)} validated", **getattr(group[numeric], function)().to_dict()})
    return pd.concat([results, pd.DataFrame(rows)], ignore_index=True)


def reference_label(sweep):
    if "reference" in sweep.selection:
        return sweep.selection["reference"]
    if sweep.compare_with:
        return f"{load(_absolute(sweep.compare_with['sweep'])).step}:{sweep.compare_with['configurations'][0]}"
    return "c00"


def add_scores(sweep, results):
    """Step A's score per run (§3.2): half M4 and half M5, each relative to the reference configuration's mean over its seeds"""
    reference = results[(results["label"] == reference_label(sweep)) & results["validated"]]
    if reference.empty or "M4" not in results:
        results["score"] = np.nan
        return results
    results["score"] = 0.5 * results["M4"] / reference["M4"].mean() + 0.5 * results["M5"] / reference["M5"].mean()
    return results


def rank_step_a(sweep, results):
    """
    docs/harvest_sweep.md §3.2: the mean score over seeds; excluded if any seed is degenerate or the loss blew up; ties within one pooled
    standard error of the best, decided by stability, convergence, episodes, final training reward, fewer changes, then size; a
    configuration with a seed stopped early is ranked last, one not yet validated in every seed isn't ranked
    """
    median_loss = results.groupby("label")["final_loss"].mean().median() if "final_loss" in results else np.nan
    rows = []
    for label, group in results.groupby("label", sort=True):
        validated = group[group["validated"]]
        n = len(validated)
        first = group.iloc[0]
        row = {"label": label, **{name: first[name] for name in PARAMETERS}, "seeds": len(group), "validated": n,
               "score": validated["score"].mean() if n else np.nan, "sd": validated["score"].std(ddof=1) if n > 1 else np.nan,
               "M4": validated["M4"].mean() if n else np.nan, "M5": validated["M5"].mean() if n else np.nan,
               "all_converged": bool((group["learning"] == "converged").all()), "episodes": group.get("episodes", pd.Series(dtype=float)).mean(),
               "final_reward": group.get("final_reward", pd.Series(dtype=float)).mean(), "changes": int(first["changes"])}
        excluded = []
        if (group["training"] == STOPPED_EARLY).any():
            excluded.append("stopped early")
        elif n < len(group):
            excluded.append("not every seed validated")
        if (group["degenerate"] != "").any():
            excluded.append("degenerate: " + ", ".join(sorted({r for d in group["degenerate"] if d for r in d.split("; ")})))
        if not np.isnan(median_loss) and group["final_loss"].mean() > LOSS_BLOWUP * abs(median_loss):
            excluded.append("loss blew up")
        row["excluded"] = "; ".join(excluded)
        rows.append(row)
    table = pd.DataFrame(rows)
    eligible = table[(table["excluded"] == "") & table["score"].notna()]
    table["tied_with_best"] = False
    if not eligible.empty:
        best = eligible.loc[eligible["score"].idxmax()]

        def error(row):
            return math.sqrt(np.nan_to_num(best["sd"]) ** 2 / best["validated"] + np.nan_to_num(row["sd"]) ** 2 / max(row["validated"], 1))
        table["tied_with_best"] = [bool(row["excluded"] == "" and not np.isnan(row["score"]) and best["score"] - row["score"] <= error(row))
                                   for _, row in table.iterrows()]
    tied = table[table["tied_with_best"]].sort_values(
        ["sd", "all_converged", "episodes", "final_reward", "changes", "hidden_units", "batch_size", "max_experiences"],
        ascending=[True, False, True, False, True, True, True, True], na_position="last")
    rest = table[~table["tied_with_best"]].copy()
    #then: eligible by score; excluded; not yet validated; stopped early last
    rest["order"] = [0 if e == "" else 3 if "stopped early" in e else 2 if "not every seed validated" in e else 1 for e in rest["excluded"]]
    rest = rest.sort_values(["order", "score"], ascending=[True, False], na_position="last").drop(columns="order")
    ranked = pd.concat([tied, rest], ignore_index=True)
    ranked["rank"] = [i + 1 if row["excluded"] == "" and not np.isnan(row["score"]) else np.nan for i, (_, row) in enumerate(ranked.iterrows())]
    return ranked


def rank_step_b(sweep, results):
    """
    docs/harvest_sweep.md §3.3: an f is eligible only if, for every society type, the sanction share S is within SANCTION_SHARE_RANGE, no
    seed failed other than by convergence (D: diverged, degenerate other than by hoarding, or collapsed; step S's run_failures, §7.5) and
    every seed converged (K: not stopped early or at the cap); the chosen f has the lowest instability C (the mean of M4's and M5's
    coefficients of variation over seeds) averaged over the types with equal weight; ties within INSTABILITY_TIE go to the mean S closest
    to TARGET_SANCTION_SHARE, then to the f closest to the base config's. Hoarding is reported, not excluding; it counts through C.
    Nothing compares one type's levels with another's
    """
    median_loss = loss_median(sweep, results)
    max_deceased = sweep.early_stopping["max_deceased"]
    rows = []
    for label, group in results.groupby("label", sort=True):
        failures, instabilities, shares = [], [], []
        for society, runs in group.groupby("society"):
            validated = runs[runs["validated"]]
            if len(validated) < len(runs):
                failures.append(f"{society}: not every seed validated")
                continue
            share = validated["sanction_share"].mean()
            cv = [validated[m].std(ddof=1) / validated[m].mean() if validated[m].mean() else math.inf for m in ("M4", "M5")]
            shares.append(share)
            instabilities.append(float(np.mean(cv)))
            if not SANCTION_SHARE_RANGE[0] <= share <= SANCTION_SHARE_RANGE[1]:
                failures.append(f"{society}: sanction share {share:.2f}")
            failed = sorted({r for row in validated.to_dict("records") for r in run_failures(row, median_loss, max_deceased)
                             if r not in CONVERGENCE_FAILURES})
            if failed:
                failures.append(f"{society}: {', '.join(failed)}")
            if (runs["training"] == STOPPED_EARLY).any() or (runs["learning"] != "converged").any():
                failures.append(f"{society}: not converged")
        rows.append({"label": label, "sanction": group["sanction"].iloc[0],
                     "mean_instability": float(np.mean(instabilities)) if instabilities else math.inf,
                     "mean_sanction_share": float(np.mean(shares)) if shares else np.nan, "failures": len(failures),
                     "failed": "; ".join(failures), "eligible": not failures})
    table = pd.DataFrame(rows)
    pool = table[table["eligible"]] if table["eligible"].any() else table[table["failures"] == table["failures"].min()]
    tied = pool[pool["mean_instability"] <= pool["mean_instability"].min() * (1 + INSTABILITY_TIE)].copy()
    tied["share_distance"] = (tied["mean_sanction_share"] - TARGET_SANCTION_SHARE).abs()
    tied["base_distance"] = (tied["sanction"] - sweep.base_config.sanction).abs()
    order = list(tied.sort_values(["share_distance", "base_distance"])["label"])
    order += list(table[~table["label"].isin(order)].sort_values(["eligible", "failures", "mean_instability"], ascending=[False, True, True])["label"])
    ranked = table.set_index("label").loc[order].reset_index()
    ranked["tied_with_best"] = ranked["label"].isin(tied["label"])
    ranked["rank"] = range(1, len(ranked) + 1)
    ranked["chosen_from"] = "eligible" if table["eligible"].any() else "fewest failures (no f eligible)"
    return ranked


#step S (§7): the learning parameters that make a candidate; it is trained at each of the sweep's sanctions
LEARNING = [p for p in PARAMETERS if p != "sanction"]
GATE = {"gate_margin": 2, "gate_max_min_failures": 4}
#step S's table by candidate x type x f (§7.7): reported, never ranked on
REPORTED = ["M1", "M2", "M3", "M4", "M5", "validation_deceased", "all_survive_share", "throw_share", "sanction_share", "carried",
            "deaths_with_berries", "episodes"]


def _learning_key(row):
    return tuple(round(float(row[p]), 12) for p in LEARNING)


def baseline_scores(sweep):
    """Step S: step A's ranking of every configuration of the sweeps named in baseline_scores_from, labelled <step>:<id>"""
    rows = []
    for source in baseline_sweeps(sweep):
        results, _ = collect(source)
        for row in rank_step_a(source, add_scores(source, results)).to_dict("records"):
            rows.append({**row, "label": row["label"] if ":" in row["label"] else f"{source.step}:{row['label']}"})
    if not rows:
        return pd.DataFrame(columns=["label", "score", "key"])
    table = pd.DataFrame(rows).drop_duplicates("label")
    table["key"] = table.apply(_learning_key, axis=1)
    return table


def run_failures(row, median_loss, max_deceased):
    """
    Why a step S run failed (docs/harvest_sweep.md §7.4 step 1), or []: it stopped at the cap or early; it diverged (a non-finite loss, or
    a final loss over LOSS_BLOWUP times median_loss, step S's pooled median); it is degenerate other than by hoarding; or it collapsed
    (max_deceased or more deaths per validation episode: the early-stopping threshold). Hoarding is not a failure
    """
    reasons = []
    if row["training"] == STOPPED_EARLY:
        reasons.append("stopped early")
    elif row["training"] == DONE and row.get("learning") != "converged":
        reasons.append("at the cap")
    final_loss = row.get("final_loss")
    if row.get("loss_nonfinite") is True or (pd.notna(final_loss) and pd.notna(median_loss) and final_loss > LOSS_BLOWUP * abs(median_loss)):
        reasons.append("diverged")
    degenerate = [r for r in str(row.get("degenerate") or "").split("; ") if r and r not in ("hoards", "diverged")]
    reasons += degenerate
    if row.get("validated") is True and pd.notna(row.get("validation_deceased")) and row["validation_deceased"] >= max_deceased:
        reasons.append("collapsed")
    return reasons


def step_s_runs(sweep, results):
    """
    Step S's runs with their candidate (the label before its last _f, else the first label with its learning parameters), failures, whether
    they are finished (trained, or stopped early, and validated) and each run's cell score: ½ M4 / M4(ref, t, f) + ½ M5 / M5(ref, t, f),
    the reference candidate's means over its seeds for the same type t and sanction f
    """
    runs = results.copy()
    runs["key"] = runs.apply(_learning_key, axis=1)
    names = {}
    for key, group in runs.groupby("key", sort=False):
        stems = [label.rsplit(LABEL_SANCTION, 1)[0] for label in group["label"] if LABEL_SANCTION in label]
        names[key] = stems[0] if stems else sorted(group["label"])[0]
    runs["candidate"] = runs["key"].map(names)
    median_loss = pd.to_numeric(runs["final_loss"], errors="coerce").median() if "final_loss" in runs else np.nan
    max_deceased = sweep.early_stopping["max_deceased"]
    runs["failed"] = ["; ".join(run_failures(row, median_loss, max_deceased)) for row in runs.to_dict("records")]
    runs["finished"] = runs["training"].isin([DONE, STOPPED_EARLY]) & runs["validated"]
    reference = runs[(runs["candidate"] == sweep.selection.get("reference", "ref")) & runs["validated"]]
    if reference.empty or "M4" not in runs:
        runs["cell_score"] = np.nan
    else:
        means = reference.groupby(["society", "sanction"])[["M4", "M5"]].mean()
        ref = runs.join(means, on=["society", "sanction"], rsuffix="_ref")
        runs["cell_score"] = 0.5 * ref["M4"] / ref["M4_ref"] + 0.5 * ref["M5"] / ref["M5_ref"]
    return runs, median_loss


def rank_step_s(sweep, results):
    """
    docs/harvest_sweep.md §7.4. N(k): candidate k's failed runs (run_failures). Gate: with N_min the lowest N(k), candidates with
    N(k) > N_min + gate_margin are out; if N_min > gate_max_min_failures nothing is chosen. Score: per seed, the mean over the (type, f)
    cells of each run's cell score (relative to the reference candidate's means for the same type and f), then the mean over seeds; failed
    runs stay in it. Candidates through the gate within one pooled standard error of the best are tied; ties go to the higher worst cell
    (the lowest of the cells' means over seeds), the lower N(k), fewer training episodes, then the higher step A baseline score. Nothing
    compares one type with another
    """
    gate = {**GATE, **{k: sweep.selection[k] for k in GATE if k in sweep.selection}}
    runs, median_loss = step_s_runs(sweep, results)
    baseline = baseline_scores(sweep)
    expected = len(sweep.societies) * runs["sanction"].nunique() * len(sweep.seeds)
    rows = []
    for candidate, group in runs.groupby("candidate", sort=False):
        first = group.iloc[0]
        cells = group.groupby(["society", "sanction"])["cell_score"]
        seeds = group.groupby("seed")["cell_score"].agg(["mean", "count"])
        complete = bool(group["finished"].all()) and len(group) == expected and group["cell_score"].notna().all()
        match = baseline[baseline["key"] == first["key"]] if len(baseline) else baseline
        reasons = pd.Series([r for f in group["failed"] if f for r in f.split("; ")]).value_counts()
        rows.append({"label": candidate, **{p: first[p] for p in LEARNING}, "runs": ", ".join(sorted(set(group["label"]))),
                     "finished": complete, "failures": int((group["failed"] != "").sum()), "of": len(group),
                     "failure_reasons": ", ".join(f"{n} {r}" for r, n in reasons.items()),
                     "score": seeds["mean"].mean() if complete else np.nan, "sd": seeds["mean"].std(ddof=1) if complete else np.nan,
                     "seeds": len(seeds), "worst_cell": cells.mean().min() if complete else np.nan,
                     "episodes": group["episodes"].mean() if "episodes" in group else np.nan,
                     "baseline_label": match.iloc[0]["label"] if len(match) else None,
                     "baseline_score": match.iloc[0]["score"] if len(match) else np.nan})
    table = pd.DataFrame(rows)
    table["through_gate"], table["tied_with_best"] = False, False
    if not table["finished"].all():
        ranked = table.sort_values(["failures", "label"]).reset_index(drop=True)
        ranked["rank"], ranked["chosen_from"] = np.nan, "not finished"
    else:
        n_min = table["failures"].min()
        table["through_gate"] = table["failures"] <= n_min + gate["gate_margin"]
        if n_min > gate["gate_max_min_failures"]:
            ranked = table.sort_values(["failures", "score"], ascending=[True, False]).reset_index(drop=True)
            ranked["rank"] = np.nan
            ranked["chosen_from"] = f"nothing chosen: the fewest failures, {n_min}, is over {gate['gate_max_min_failures']}"
        else:
            through = table[table["through_gate"]]
            best = through.loc[through["score"].idxmax()]

            def error(row):
                return math.sqrt(np.nan_to_num(best["sd"]) ** 2 / best["seeds"] + np.nan_to_num(row["sd"]) ** 2 / row["seeds"])
            table["tied_with_best"] = [bool(row["through_gate"] and best["score"] - row["score"] <= error(row)) for _, row in table.iterrows()]
            tied = table[table["tied_with_best"]].sort_values(["worst_cell", "failures", "episodes", "baseline_score"],
                                                              ascending=[False, True, True, False], na_position="last")
            rest = table[~table["tied_with_best"]].sort_values(["through_gate", "score", "failures"], ascending=[False, False, True])
            ranked = pd.concat([tied, rest], ignore_index=True)
            ranked["rank"] = [i + 1 if row["through_gate"] else np.nan for i, (_, row) in enumerate(ranked.iterrows())]
            ranked["chosen_from"] = "chosen"
    reported = [c for c in REPORTED if c in runs]
    by_cell = runs.groupby(["candidate", "society", "sanction"]).agg(
        **{c: (c, "mean") for c in reported}, failed_runs=("failed", lambda f: int((f != "").sum())),
        failures=("failed", lambda f: "; ".join(sorted({r for x in f if x for r in x.split("; ")}))), cell_score=("cell_score", "mean")).reset_index()
    ranked.attrs.update({"cells": by_cell, "median_loss": median_loss, "gate": gate})
    return ranked


def step_s_lines(sweep, ranking):
    """step S's part of summary.md: the choice, the gate and score, and the table by candidate x type x f"""
    top, gate = ranking.iloc[0], ranking.attrs["gate"]
    lines = []
    if top["chosen_from"] == "chosen":
        source, config_id = resolve(sweep, top["label"])
        lines += [f"**Chosen: {top['label']}** ({_describe({p: top[p] for p in LEARNING})}): score {top['score']:.4f} "
                  f"(sd {top['sd']:.4f}), {top['failures']} failed runs of {top['of']}.", "",
                  f"Write it as the final training config with `python -m src.sweep.harvest write-final {os.path.relpath(sweep.path)} "
                  f"--config {top['label']}`, then rerun step B with it (§7.5).", ""]
    elif top["chosen_from"] == "not finished":
        lines += ["Not finished: no candidate is chosen until every candidate's runs are trained and validated.", ""]
    else:
        lines += [f"**Nothing chosen** ({top['chosen_from']}): stop and decide before step B (§7.4).", ""]
    lines += [f"Gate: out if failed runs > the fewest + {gate['gate_margin']}; nothing chosen if the fewest > {gate['gate_max_min_failures']}. "
              f"A run fails if it stopped at the cap or early, diverged (final loss over {LOSS_BLOWUP} x the pooled median, "
              f"{ranking.attrs['median_loss']:.4g}), is degenerate other than by hoarding, or collapsed (validation deaths per episode at "
              f"least {sweep.early_stopping['max_deceased']}). Scores are relative to {sweep.selection.get('reference', 'ref')}, type by type.", "",
              "## Gate and score", "",
              markdown_table(ranking[["label", "failures", "of", "failure_reasons", "through_gate", "score", "sd", "worst_cell", "tied_with_best",
                                      "episodes", "baseline_label", "baseline_score", "rank"]]), "",
              "## By candidate, type and f (reported, not ranked)", "", markdown_table(ranking.attrs["cells"]), ""]
    return lines


#K's conditions, which step B checks apart from D
CONVERGENCE_FAILURES = ("at the cap", "stopped early")


def loss_median(sweep, results):
    """
    The median final loss a run's divergence is judged against: step S's pooled median over all its runs (§7.4) if the sweep names step
    S's file (selection: loss_median_from, step B's rerun), otherwise the median over this sweep's runs
    """
    source = sweep.selection.get("loss_median_from")
    if source:
        other = load(_absolute(source))
        results, _ = collect(other)
    return pd.to_numeric(results["final_loss"], errors="coerce").median() if "final_loss" in results else np.nan


RANKINGS = {"step_a": rank_step_a, "step_b": rank_step_b, "step_s": rank_step_s}


def ranking_of(sweep, results):
    return RANKINGS[sweep.rule](sweep, results) if len(results) else pd.DataFrame()


def best(sweep):
    """The label of the configuration the selection rule chooses"""
    results, _ = collect(sweep)
    ranking = ranking_of(sweep, add_scores(sweep, results))
    if sweep.rule == "step_s" and not ranking.empty and ranking.iloc[0]["chosen_from"] != "chosen":
        raise SweepError(f"{sweep.path}: step S chose nothing ({ranking.iloc[0]['chosen_from']}; docs/harvest_sweep.md §7.4)")
    if ranking.empty or ranking["rank"].isna().all():
        raise SweepError(f"{sweep.path}: no configuration can be ranked yet")
    return ranking.iloc[0]["label"]


def plot_curves(sweep, curves, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(folder, exist_ok=True)
    for label, society in sorted({key[:2] for key in curves}):
        figure, axes = plt.subplots(1, 2, figsize=(11, 4))
        for axis, column in zip(axes, ["mean_reward", "deceased"]):
            smoothed = pd.concat({seed: frame.set_index("episode")[column].rolling(MOVING_AVERAGE, min_periods=1).mean()
                                  for (l, s, seed), frame in curves.items() if (l, s) == (label, society)}, axis=1)
            mean, sd = smoothed.mean(axis=1), smoothed.std(axis=1).fillna(0)
            axis.plot(mean.index, mean, label=f"mean of {smoothed.shape[1]} seeds")
            axis.fill_between(mean.index, mean - sd, mean + sd, alpha=0.3, label="± sd")
            axis.set_xlabel("episode")
            axis.set_ylabel(f"{column} ({MOVING_AVERAGE}-episode moving average)")
            axis.legend(fontsize=7)
        figure.suptitle(f"{sweep.name} {sweep.step} {label} ({society})")
        figure.tight_layout()
        figure.savefig(os.path.join(folder, f"{label.replace(':', '_')}_{society}.png"), dpi=100)
        plt.close(figure)


def plot_sensitivity(sweep, results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = [m for m in (["score"] if sweep.rule == "step_a" else []) + ["M4", "M5"] if m in results and results[m].notna().any()]
    parameters = [p for p in PARAMETERS if results[p].nunique() > 1]
    if not metrics or not parameters:
        return
    figure, axes = plt.subplots(len(metrics), len(parameters), figsize=(3.2 * len(parameters), 2.8 * len(metrics)), squeeze=False)
    validated = results[results["validated"]]
    for i, metric in enumerate(metrics):
        for j, parameter in enumerate(parameters):
            axis = axes[i][j]
            axis.scatter(validated[parameter], validated[metric], s=14, alpha=0.7)
            if parameter == "learning_rate":
                axis.set_xscale("log")
            axis.set_xlabel(parameter)
            axis.set_ylabel(metric)
    figure.suptitle(f"{sweep.name} {sweep.step}: validation metrics against each swept parameter (a point per run)")
    figure.tight_layout()
    figure.savefig(path, dpi=100)
    plt.close(figure)


def _cell(value):
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.4g}"
    return str(value).replace("|", "/")


def markdown_table(frame):
    lines = ["| " + " | ".join(str(c) for c in frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    return "\n".join(lines + ["| " + " | ".join(_cell(v) for v in row) + " |" for row in frame.itertuples(index=False)])


def robustness(ranking):
    """How many configurations are tied with the best, and which parameters differ between them"""
    tied = ranking[ranking["tied_with_best"]]
    differing = [p for p in PARAMETERS if p in tied and tied[p].nunique() > 1]
    if len(tied) <= 1:
        return "No other configuration is within one pooled standard error of it."
    return (f"{len(tied) - 1} other configuration(s) are tied with it ({', '.join(tied['label'].iloc[1:])}); they differ in "
            f"{', '.join(differing) or 'nothing swept'}.")


def write_markdown(sweep, results, ranking):
    counts = results["training"].value_counts().to_dict()
    lines = [f"# Harvest sweep {sweep.name}, step {sweep.step}", "",
             f"{len(results)} runs: training " + ", ".join(f"{n} {s}" for s, n in counts.items()) +
             f"; {int(results['validated'].sum())} validated (test seed {sweep.validation['test_seed']}, {sweep.validation['episodes']} episodes).",
             f"Selection rule `{sweep.rule}` (docs/harvest_sweep.md §3)" + (f", relative to {reference_label(sweep)}." if sweep.rule == "step_a" else "."), ""]
    if sweep.rule == "step_s" and not ranking.empty:
        lines += step_s_lines(sweep, ranking)
    elif ranking.empty or ranking["rank"].isna().all():
        lines += ["No configuration can be ranked yet.", ""]
    else:
        top = ranking.iloc[0]
        #the winner may be a configuration of the sweep this one is compared with (A1:c13)
        source, config_id = resolve(sweep, top["label"])
        values = source.values(config_id)
        lines += [f"**Recommended: {top['label']}** ({_describe(values)}).", "", robustness(ranking) if sweep.rule == "step_a" else
                  f"Chosen from: {top['chosen_from']}.", "",
                  f"Write it as the final training config with `python -m src.sweep.harvest write-final {os.path.relpath(sweep.path)} "
                  f"--config {top['label']}`.", ""]
    if not ranking.empty:
        lines += ["## Ranking", "", markdown_table(ranking), ""]
    degenerate = results[results["degenerate"] != ""]
    if len(degenerate):
        lines += ["## Degenerate runs", ""] + [f"- {r.label}/{r.society}/seed_{r.seed}: {r.degenerate}" for r in degenerate.itertuples()] + [""]
    unfinished = results[(results["training"] != DONE) | ~results["validated"]]
    if len(unfinished):
        lines += ["## Runs not finished", ""] + [f"- {r.label}/{r.society}/seed_{r.seed}: training {r.training}"
                                                  + (f" ({r.reason})" if r.reason else "") + f", validation {r.validation}"
                                                  for r in unfinished.itertuples()] + [""]
    with open(os.path.join(sweep.folder, "summary.md"), "w") as file:
        file.write("\n".join(lines) + "\n")


def summarise(sweep, plots=True):
    results, curves = collect(sweep)
    results = add_scores(sweep, results)
    os.makedirs(sweep.folder, exist_ok=True)
    with_aggregates(results).to_csv(os.path.join(sweep.folder, "sweep_results.csv"), index=False)
    ranking = ranking_of(sweep, results)
    ranking.to_csv(os.path.join(sweep.folder, "ranking.csv"), index=False)
    if sweep.rule == "step_s" and "cells" in ranking.attrs:
        ranking.attrs["cells"].to_csv(os.path.join(sweep.folder, "by_candidate_type_f.csv"), index=False)
        step_s_runs(sweep, results)[0].drop(columns="key").to_csv(os.path.join(sweep.folder, "step_s_runs.csv"), index=False)
    if plots and curves:
        plot_curves(sweep, curves, os.path.join(sweep.folder, "curves"))
        plot_sensitivity(sweep, results, os.path.join(sweep.folder, "sensitivity.png"))
    write_markdown(sweep, results, ranking)
    return results, ranking

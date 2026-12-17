"""
A step's results, ranking and summaries (docs/learning_sweep.md §1): one row per run (its configuration, training and validation
measures and metrics, and any degenerate reasons), scored and ranked (selection.py), written with the learning curves; and the sweep's
summary.

    <step>/sweep_results.csv, ranking.csv, summary.md, curves/
    S/cells.csv                           step S's: one row per candidate and cell (an ethics society at one f)
    summary.md                            the sweep's: each step's state and best
"""
import math
import os
import pandas as pd
from ...run_record import _read_json
from . import degeneracy, metrics, selection
from .configurations import PARAMETERS, SCREEN, changes, describe, step_folder, sweep_steps
from .report import markdown_table
from .runs import runs_of, train_state, validation_state
from .states import DONE, STOPPED_EARLY

#training's final loss: over its last FINAL_EPISODES episodes (or the last fifth of a budgeted run, if shorter)
FINAL_EPISODES = 500


def collect(spec, step, configurations):
    """One row per run: its configuration, training, validation measures and metrics; with each run's degenerate reasons"""
    environment = spec["environment"]
    rows = []
    for run in runs_of(spec, step, configurations):
        budget = run.budget
        state = train_state(run)
        status = _read_json(os.path.join(run.train_folder, "status.json")) or {}
        final = FINAL_EPISODES if budget.get("until_converged") else max(1, budget["episodes"] // 5)
        #a budgeted run stops at its budget, never by converging
        converged = metrics.learning(run.train_folder) == metrics.CONVERGED if budget.get("until_converged") else False
        #step S's runs: which society, at which f
        cell = {"society": run.agent_type, "sanction": run.sanction, "cell": run.cell} if step == SCREEN else {}
        row = {"label": run.label, "config_id": run.config_id, "step": run.step, **cell, "seed": run.seed, "training": state,
               "reason": status.get("reason") if state == STOPPED_EARLY else None, **describe(environment, run.values),
               "changes": changes(environment, run.values), "stopped": state == STOPPED_EARLY,
               **metrics.training_measures(run.train_folder, final, converged, environment.report_prefix)}
        row["episodes"] = row.pop("training_episodes")
        row["validation"] = validation_state(run)
        #a validation counts only of training that is done (not of a run short of its budget, before it trains on)
        row["validated"] = row["validation"] == DONE and state == DONE
        if row["validated"]:
            table = environment.episode_table(run.validate_folder)
            if table is not None:
                #every primary metric must be there, or the score would quietly be NaN
                row.update(metrics.check_episode_table(table, environment.primary_metrics).drop(columns="episode").mean().to_dict())
            row.update(environment.measures(run.validate_folder))
        rows.append(row)
    results = pd.DataFrame(rows)
    median_loss = results["final_loss"].median() if "final_loss" in results else math.nan
    results["degenerate"] = ["; ".join(degeneracy.reasons(environment, row, median_loss)) if row["validated"] or row.get("loss_nonfinite")
                             else "" for row in results.to_dict("records")]
    return results


def rank_step(spec, results, reference):
    environment = spec["environment"]
    scored = selection.scores(results, environment.primary_metrics, reference)
    return scored, selection.rank(scored, carried=PARAMETERS, means=environment.primary_metrics)


def summarise_step(spec, step, configurations, reference, plots=True):
    results = collect(spec, step, configurations)
    folder = step_folder(spec, step)
    if step == SCREEN:
        environment = spec["environment"]
        scored, cells, ranking = selection.screen(results, reference, environment.primary_metrics, environment.screen,
                                                  spec["screen"]["selection"], carried=PARAMETERS)
        cells.to_csv(os.path.join(folder, "cells.csv"), index=False)
    else:
        scored, ranking = rank_step(spec, results, reference)
        cells = None
    scored.to_csv(os.path.join(folder, "sweep_results.csv"), index=False)
    ranking.to_csv(os.path.join(folder, "ranking.csv"), index=False)
    if step == SCREEN:
        write_screen_summary(spec, scored, cells, ranking, reference)
    else:
        write_step_summary(spec, step, scored, ranking, reference)
    if plots:
        plot_curves(spec, step, configurations)
    return scored, ranking


def finished(results):
    return bool(len(results)) and all(results["stopped"] | results["validated"])


def winner(ranking):
    eligible = ranking[ranking["rank"].notna()]
    return None if eligible.empty else eligible.iloc[0]["label"]


def write_step_summary(spec, step, results, ranking, reference):
    environment = spec["environment"]
    best = winner(ranking)
    lines = [f"# {environment.name} learning-parameter sweep {spec['name']}, step {step}", "",
             f"{len(results)} runs: {int((results['training'] == DONE).sum())} trained, {int(results['stopped'].sum())} stopped early, "
             f"{int(results['validated'].sum())} validated ({environment.validation_episodes} episodes at validation seed "
             f"{spec['validation_base_seed']}).", "",
             f"Score: the mean of {', '.join(environment.primary_metrics)}, each relative to {reference}'s mean over its seeds; a "
             "configuration's score is the mean over its seeds (docs/learning_sweep.md §1).", ""]
    #A3's configurations are A2's best, trained again: which each is
    sources = [f"{r['id']} = {r['from']}" for r in _read_json(os.path.join(step_folder(spec, step), "configurations.json")) or [] if r.get("from")]
    if sources:
        lines += [f"Confirmation: A2's best configurations trained again ({', '.join(sources)}); episodes is training's length, until "
                  "converged or the cap (all_converged says which).", ""]
    lines += [f"**{'Best: ' + best if best else 'No configuration can be ranked yet'}.**", "", "## Ranking", "", markdown_table(ranking)]
    degenerate = results[results["degenerate"] != ""]
    if len(degenerate):
        lines += ["", "## Degenerate or diverged runs", ""] + [f"- {r['label']}/seed_{r['seed']}: {r['degenerate']}" for _, r in degenerate.iterrows()]
    stopped = results[results["stopped"]]
    if len(stopped):
        lines += ["", "## Stopped early", ""] + [f"- {r['label']}/seed_{r['seed']}: {r['reason']}" for _, r in stopped.iterrows()]
    with open(os.path.join(step_folder(spec, step), "summary.md"), "w") as file:
        file.write("\n".join(lines) + "\n")


def write_screen_summary(spec, results, cells, ranking, reference):
    """Step S's summary: the ranking, each candidate's score by cell, and every failed run"""
    environment, screen = spec["environment"], spec["screen"]
    rules = screen["selection"]
    best = winner(ranking)
    sources = [f"{r['id']} = {r['from']}" + (" (its baseline runs reused)" if r.get("baseline_from") else "")
               for r in _read_json(os.path.join(step_folder(spec, SCREEN), "configurations.json")) or []]
    lines = [f"# {environment.name} learning-parameter sweep {spec['name']}, step {SCREEN} (the screen)", "",
             f"Candidates ({', '.join(sources)}), each trained on {', '.join(screen['societies'])} at f = "
             f"{', '.join(f'{value:g}' for value in screen['sanctions'])}, and on the baseline society; seeds {spec['seeds']}. "
             f"{len(results)} runs: {int((results['training'] == DONE).sum())} trained, {int(results['stopped'].sum())} stopped early, "
             f"{int(results['validated'].sum())} validated ({environment.validation_episodes} episodes at validation seed "
             f"{spec['validation_base_seed']}).", "",
             f"Score (docs/learning_sweep.md §16.4): in each cell (a society at one f), the mean of {', '.join(environment.primary_metrics)}, "
             f"each relative to {reference}'s mean in that cell; a seed's score is the mean over the cells, a candidate's the mean over its "
             f"seeds. A run fails if it stopped early, stopped at its cap, is degenerate (hoarding aside) or diverged, averages "
             f"{rules['max_deceased']:g} deaths or more, or lives under {rules['collapse_ratio']:g} of its cell's median. A candidate is out "
             f"if a baseline run fails, a cell loses more than {rules['max_failed_per_cell']} seed(s) or scores under "
             f"{rules['min_cell_score']:g}, or it fails more than {rules['gate_margin']} runs more than the best; nothing is chosen if even "
             f"the best fails more than {rules['max_fewest_failed']}. Ties (within one pooled standard error) go to the higher worst cell, "
             "then fewer failed runs, then fewer training episodes.", "",
             f"**{'Best: ' + best if best else 'No candidate can be chosen yet'}.**", "", "## Ranking", "", markdown_table(ranking)]
    if len(cells):
        by_cell = cells.pivot(index="label", columns="cell", values="score").round(3)
        failed = cells.pivot(index="label", columns="cell", values="failed")
        lines += ["", "## Score by cell", "", markdown_table(by_cell.reset_index()), "", "## Failed seeds by cell", "",
                  markdown_table(failed.reset_index())]
    failures = results[results["failure"].fillna("") != ""]
    if len(failures):
        lines += ["", "## Failed runs", ""] + [f"- {r['label']}/{r['cell']}/seed_{r['seed']}: {r['failure']}" for _, r in failures.iterrows()]
    with open(os.path.join(step_folder(spec, SCREEN), "summary.md"), "w") as file:
        file.write("\n".join(lines) + "\n")


def plot_curves(spec, step, configurations):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = os.path.join(step_folder(spec, step), "curves")
    os.makedirs(folder, exist_ok=True)
    for c in configurations:
        #a figure per configuration; in step S, per candidate and cell (its seeds' curves)
        groups = {}
        for run in runs_of(spec, step, [c]):
            groups.setdefault(run.cell if step == SCREEN else None, []).append(run)
        for cell, group in groups.items():
            curves = []
            for run in group:
                report = run.training_report()
                if report is not None:
                    curves.append(report.set_index("episode")["mean_reward"].rolling(100, min_periods=1).mean())
            if not curves:
                continue
            name = c.label if cell is None else f"{c.label} {cell}"
            figure, axis = plt.subplots(figsize=(6, 3.5))
            for curve in curves:
                axis.plot(curve.index, curve.values, linewidth=0.8)
            axis.set_xlabel("episode")
            axis.set_ylabel("mean reward (100-episode average)")
            axis.set_title(name)
            figure.tight_layout()
            figure.savefig(os.path.join(folder, f"{name.replace(':', '_').replace(' ', '_')}.png"), dpi=100)
            plt.close(figure)


def write_pipeline_summary(spec, state):
    lines = [f"# {spec['environment'].name} learning-parameter sweep {spec['name']}", ""]
    for step in sweep_steps(spec):
        info = state["steps"].get(step)
        lines.append(f"- {step}: " + ("not started" if info is None else
                                      f"{'finished' if info['finished'] else 'in progress'}; best {info.get('winner_label') or '-'} "
                                      f"(see {step}/summary.md)"))
    if state.get("final"):
        lines += ["", f"Chosen: {state['final']['label']}, written to {state['final']['path']} ({state['final']['written']})."]
    with open(os.path.join(spec["folder"], "summary.md"), "w") as file:
        file.write("\n".join(lines) + "\n")

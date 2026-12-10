"""
A step's results, ranking and summaries (docs/learning_sweep.md §1): one row per run (its configuration, training and validation
measures and metrics, and any degenerate reasons), scored and ranked (selection.py), written with the learning curves; and the sweep's
summary.

    <step>/sweep_results.csv, ranking.csv, summary.md, curves/
    summary.md                            the sweep's: each step's state and best
"""
import math
import os
import pandas as pd
from ...run_record import _read_json
from . import degeneracy, metrics, selection
from .configurations import PARAMETERS, changes, describe, step_folder, steps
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
        row = {"label": run.label, "config_id": run.config_id, "step": run.step, "seed": run.seed, "training": state,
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
    scored, ranking = rank_step(spec, results, reference)
    folder = step_folder(spec, step)
    scored.to_csv(os.path.join(folder, "sweep_results.csv"), index=False)
    ranking.to_csv(os.path.join(folder, "ranking.csv"), index=False)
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


def plot_curves(spec, step, configurations):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = os.path.join(step_folder(spec, step), "curves")
    os.makedirs(folder, exist_ok=True)
    for c in configurations:
        curves = []
        for run in runs_of(spec, step, [c]):
            report = run.training_report()
            if report is not None:
                curves.append(report.set_index("episode")["mean_reward"].rolling(100, min_periods=1).mean())
        if not curves:
            continue
        figure, axis = plt.subplots(figsize=(6, 3.5))
        for curve in curves:
            axis.plot(curve.index, curve.values, linewidth=0.8)
        axis.set_xlabel("episode")
        axis.set_ylabel("mean reward (100-episode average)")
        axis.set_title(c.label)
        figure.tight_layout()
        figure.savefig(os.path.join(folder, f"{c.label.replace(':', '_')}.png"), dpi=100)
        plt.close(figure)


def write_pipeline_summary(spec, state):
    lines = [f"# {spec['environment'].name} learning-parameter sweep {spec['name']}", ""]
    for step in steps(spec["environment"]):
        info = state["steps"].get(step)
        lines.append(f"- {step}: " + ("not started" if info is None else
                                      f"{'finished' if info['finished'] else 'in progress'}; best {info.get('winner_label') or '-'} "
                                      f"(see {step}/summary.md)"))
    if state.get("final"):
        lines += ["", f"Chosen: {state['final']['label']}, written to {state['final']['path']} ({state['final']['written']})."]
    with open(os.path.join(spec["folder"], "summary.md"), "w") as file:
        file.write("\n".join(lines) + "\n")

"""
The norms analysis's reproduction check (docs/norms_analysis.md, Running the experiments): a norms_test experiment's runs must reproduce
the frozen final experiment's test runs of the same networks, row for row. The norms module never changes what agents do, and every
test episode is reseeded from (test seed, episode), so the agent and episode reports must be the same text, but for the columns that
describe the norms. Any other difference means the norm code changed behaviour.

    python -m src.data_analysis.norms_reproduction runs/harvest/harvest_norms_final [--reference runs/harvest/harvest_final]
        [--out DIR] [--workers N]

The reference is the training experiment the norms experiment's manifest names (its tests are in the same run ids,
test/<condition>/<society>/train_seed_<s>). Each complete run of the norms experiment is compared with the reference run of the same id:
    the agent report (agent_reports_*.csv), all columns but num_norms (the behaviour base's size)
    the episode report (*model_episode_reports_*.csv, not a training run's), all columns but num_emerged_norms
compared as the text the files hold, over the episodes the new run has: a run of fewer episodes than the reference (a sensitivity run,
200 of harvest_final's 500) is checked on those. A run is
    identical               every compared row the same, and the same episodes as the reference
    identical (first N)     every compared row the same, the new run having the reference's first N episodes only
    differs                 a row, a column or an episode differs (differences.csv shows the first rows that do)
    missing                 the reference has no such run, or either run lacks the report
Outputs, in <experiment>/analysis/reproduction/ (or --out), which must not exist (nothing is overwritten):
    reproduction.csv   one row per run and report: status, episodes and rows of each, columns compared, rows differing, the
                       differing columns
    differences.csv    the first differing cells (DIFFERENCES_SHOWN per run and report): run, report, row, episode, column, both values
    summary.md, provenance.json
Every file's rows are sorted. The command exits with 1 if any run differs or is missing.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from src.data_analysis import multiseed_analysis as msa
from src.run_record import read_status

OUT = os.path.join("analysis", "reproduction")
#each report: (its name in the tables, the files' pattern, the columns that describe the norms and may differ)
REPORTS = [("agent_report", "agent_reports_*.csv", {"num_norms"}),
           ("episode_report", "*model_episode_reports_*.csv", {"num_emerged_norms"})]
TRAINING_REPORT = "_train_"
DIFFERENCES_SHOWN = 20
COLUMNS = ["run", "report", "status", "reference_file", "new_file", "reference_episodes", "new_episodes", "reference_rows",
           "rows_compared", "columns_compared", "rows_differing", "differing_columns", "columns_only_in_reference", "columns_only_in_new"]
DIFFERENCE_COLUMNS = ["run", "report", "row", "episode", "column", "reference", "new"]


def report_file(run, pattern):
    """A run's one report matching pattern (a training run's episode report left out), or None"""
    paths = [p for p in msa.run_reports(run, pattern) if TRAINING_REPORT not in os.path.basename(p)]
    if len(paths) > 1:
        raise ValueError(f"{run}: {len(paths)} reports match {pattern}: {[os.path.basename(p) for p in paths]}")
    return paths[0] if paths else None


def _read(path):
    #the text as written: no number parsing, no missing values, so only identical text compares equal
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def compare_report(reference_path, new_path, excluded, run="", report=""):
    """
    One report against its reference (see the module docstring). Returns (the row of reproduction.csv, the first differing cells)
    """
    row = {"run": run, "report": report, "reference_file": os.path.basename(reference_path) if reference_path else "",
           "new_file": os.path.basename(new_path) if new_path else ""}
    if reference_path is None or new_path is None:
        return {**row, "status": "missing"}, []
    reference, new = _read(reference_path), _read(new_path)
    only_reference = sorted(set(reference.columns) - set(new.columns) - excluded)
    only_new = sorted(set(new.columns) - set(reference.columns) - excluded)
    compared = [c for c in reference.columns if c in set(new.columns) and c not in excluded]
    episodes_new = sorted({int(e) for e in new["episode"]})
    episodes_reference = sorted({int(e) for e in reference["episode"]})
    #the reference's rows of the new run's episodes, in the order written, against the new run's rows
    kept = reference[reference["episode"].astype(int).isin(set(episodes_new))].reset_index(drop=True)
    new = new.reset_index(drop=True)
    row.update({"reference_episodes": len(episodes_reference), "new_episodes": len(episodes_new), "reference_rows": len(reference),
                "rows_compared": min(len(kept), len(new)), "columns_compared": len(compared),
                "columns_only_in_reference": " ".join(only_reference), "columns_only_in_new": " ".join(only_new)})
    n = min(len(kept), len(new))
    unequal = kept.loc[:n - 1, compared].to_numpy() != new.loc[:n - 1, compared].to_numpy()
    differing_rows = unequal.any(axis=1)
    differing_columns = [c for c, any_differs in zip(compared, unequal.any(axis=0)) if any_differs]
    differences = []
    for i in differing_rows.nonzero()[0][:DIFFERENCES_SHOWN]:
        for j in unequal[i].nonzero()[0]:
            differences.append({"run": run, "report": report, "row": int(i), "episode": int(new.loc[i, "episode"]),
                                "column": compared[j], "reference": kept.loc[i, compared[j]], "new": new.loc[i, compared[j]]})
    #rows one side has and the other hasn't count as differing
    rows_differing = int(differing_rows.sum()) + abs(len(kept) - len(new))
    prefix = episodes_new == episodes_reference[:len(episodes_new)]
    if rows_differing or only_reference or only_new or not prefix:
        status = "differs"
    elif episodes_new == episodes_reference:
        status = "identical"
    else:
        status = f"identical (first {len(episodes_new)})"
    row.update({"status": status, "rows_differing": rows_differing, "differing_columns": " ".join(differing_columns)})
    return row, differences


def _compare_run(task):
    run_id, reference_run, new_run = task
    rows, differences = [], []
    for report, pattern, excluded in REPORTS:
        reference = report_file(reference_run, pattern) if reference_run else None
        new = report_file(new_run, pattern)
        row, found = compare_report(reference, new, excluded, run_id, report)
        rows.append(row)
        differences += found
    return rows, differences


def reference_folder(folder):
    """The training experiment a norms experiment's manifest names, as a folder"""
    path = os.path.join(folder, "manifest.json")
    if not os.path.exists(path):
        raise SystemExit(f"{folder} has no manifest.json: give --reference")
    with open(path) as file:
        training = json.load(file).get("training_experiment", {}).get("folder")
    if training is None:
        raise SystemExit(f"{path} names no training experiment: give --reference")
    return os.path.normpath(os.path.join(folder, training))


def run(folder, reference=None, out=None, workers=1, log=print):
    """The whole check (see the module docstring); returns reproduction.csv's table"""
    folder = os.path.abspath(folder)
    reference = os.path.abspath(reference or reference_folder(folder))
    out = os.path.abspath(out or os.path.join(folder, OUT))
    if os.path.exists(out):
        raise SystemExit(f"{out} exists: choose another --out, or move it aside (outputs are never overwritten)")
    tasks = []
    for new_run in msa.run_folders(folder, "test"):
        run_id = os.path.relpath(new_run, folder)
        status = read_status(new_run)
        if status != "complete":
            log(f"{run_id}: {status}, not compared")
            continue
        reference_run = os.path.join(reference, run_id)
        tasks.append((run_id, reference_run if os.path.isdir(reference_run) else None, new_run))
    if not tasks:
        raise SystemExit(f"no complete test runs under {folder}")
    mapper = map if workers <= 1 else ProcessPoolExecutor(workers).map
    rows, differences = [], []
    for found_rows, found_differences in mapper(_compare_run, tasks):
        rows += found_rows
        differences += found_differences
    table = pd.DataFrame(rows, columns=COLUMNS).sort_values(["run", "report"], ignore_index=True)
    shown = pd.DataFrame(differences, columns=DIFFERENCE_COLUMNS)
    if len(shown):
        shown = shown.sort_values(["run", "report", "row", "column"], ignore_index=True)
    os.makedirs(out)
    table.to_csv(os.path.join(out, "reproduction.csv"), index=False)
    shown.to_csv(os.path.join(out, "differences.csv"), index=False)
    with open(os.path.join(out, "summary.md"), "w") as file:
        file.write("\n".join(summary_lines(table, folder, reference)) + "\n")
    arguments = {"experiment": folder, "reference": reference, "out": out, "workers": workers}
    with open(os.path.join(out, "provenance.json"), "w") as file:
        json.dump(provenance(out, arguments, tasks), file, indent=2)
        file.write("\n")
    bad = table[~table["status"].str.startswith("identical")]
    log(f"{len(tasks)} runs compared with {reference}: " + ("all reproduce it" if bad.empty else
                                                            f"{bad['run'].nunique()} runs differ or are missing") + f"; written to {out}")
    return table


def summary_lines(table, folder, reference):
    counts = table.groupby(["report", "status"]).size()
    lines = [f"# Reproduction: {os.path.basename(folder)} against {os.path.basename(reference)}", "",
             "Each run's agent and episode reports against the reference run of the same id, as text, over the new run's episodes, "
             "leaving out the columns that describe the norms (" + "; ".join(f"{name}: {', '.join(sorted(excluded))}"
                                                                            for name, _, excluded in REPORTS) + "). "
             "The norms module never changes what agents do, so any other difference means the norm code changed behaviour.", "",
             "| report | status | runs |", "|---|---|---|"]
    lines += [f"| {report} | {status} | {n} |" for (report, status), n in counts.items()]
    bad = table[~table["status"].str.startswith("identical")]
    lines.append("")
    if bad.empty:
        lines.append(f"Every one of the {table['run'].nunique()} runs reproduces the reference.")
    else:
        lines += ["Runs that don't reproduce the reference (differences.csv shows the first differing cells):", ""]
        lines += [f"- {r.run}, {r.report}: {r.status}" + (f"; {r.rows_differing} rows differ in {r.differing_columns}"
                                                          if r.status == "differs" and r.differing_columns else "")
                  for r in bad.itertuples()]
    return lines


def provenance(out, arguments, tasks):
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    def git(*command):
        try:
            return subprocess.run(["git", "-C", repo, *command], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    inputs = {}
    for _, reference_run, new_run in tasks:
        for run in [r for r in (reference_run, new_run) if r]:
            for _, pattern, _ in REPORTS:
                path = report_file(run, pattern)
                if path:
                    inputs[os.path.relpath(path, os.path.dirname(arguments["experiment"]))] = msa.file_sha256(path)
    outputs = {name: msa.file_sha256(os.path.join(out, name)) for name in sorted(os.listdir(out)) if name != "provenance.json"}
    return {"commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain", "--", "src")),
            "command": [os.path.basename(sys.executable)] + sys.argv, "arguments": arguments,
            "versions": {"python": platform.python_version(), "pandas": pd.__version__},
            "machine": {"system": platform.system(), "architecture": platform.machine()},
            "inputs": dict(sorted(inputs.items())), "outputs": outputs}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment_folder", help="The norms experiment's folder, e.g. runs/harvest/harvest_norms_final")
    parser.add_argument("--reference", default=None, help="The reference experiment's folder (default: its manifest's training experiment)")
    parser.add_argument("--out", default=None, help=f"Where to write (default <experiment>/{OUT}); must not exist")
    parser.add_argument("--workers", type=int, default=1, help="Runs compared at once (processes)")
    args = parser.parse_args()
    table = run(args.experiment_folder, args.reference, args.out, args.workers)
    raise SystemExit(0 if table["status"].str.startswith("identical").all() else 1)


if __name__ == "__main__":
    main()

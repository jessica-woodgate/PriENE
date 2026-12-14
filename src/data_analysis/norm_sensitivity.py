"""
The norms analysis's sensitivity checks (docs/norms_analysis.md, Sensitivity checks): whether the descriptive conclusions about norms
change when one uncertain setting changes. Environment-independent: it reads test runs as multiseed_analysis does.

    python -m src.data_analysis.norm_sensitivity runs/harvest/harvest_norms_final \
        runs/harvest/harvest_norms_sensitivity_decay_099 runs/harvest/harvest_norms_sensitivity_quartiles \
        runs/harvest/harvest_norms_sensitivity_no_clipping runs/harvest/harvest_norms_sensitivity_two_uses [--out DIR] [--workers N]

The first folder is the main experiment, each other an alternative (a norms_test experiment whose norms config changes one setting). Each
alternative is compared with the main experiment on the same runs (condition, society, training seed) and the same episodes: the
alternative's conditions, and episodes 1..N, N being the fewest episodes any compared run has (200 for Harvest's alternatives). A test
episode is reseeded from (test seed, episode), and the norms module never changes what agents do, so those are the same episodes the
agents played in the main runs. The comparison checks that (reproduction: the episode reports' columns and the episode length agree).

What is compared, per alternative and condition (every value from the runs' means, the training seed the unit, as in Step 5):
    norm metric order -- for each norm metric (norm_analysis.NORM_METRICS but norm_window_end; cooperative_proportion is each run's
        ratio of sums), the order of societies by the mean of their run means, highest first, equal means shown as "a = b". The
        conclusion changes if the order does, a pair becoming equal or ceasing to be included; society_pairs.csv says which pairs
        swapped, with the main runs' consistency count (in how many seeds A's run
        mean was higher), so a swap of two societies that were never apart can be told from one that reverses a 5-of-5 difference
    need-based share -- the order of societies by their runs' mean share of cooperative norms that are need-based (Step 6, all
        cooperative norms; needs each experiment's antecedent artefact, read from its manifest's norms config), and for each society
        whether its cooperative norms are mostly need-based (mean share >= 0.5). Either changing is a changed conclusion
    emergence curves -- per kind (any norm, cooperative norm): the order of societies by the share of episodes with such a norm by the
        last step (Kaplan-Meier, Step 5), and for each society whether its curve reaches 50% in most seeds. emergence.csv also has the
        largest gap between the main and the alternative's mean curves
Outputs, in <main experiment>/analysis/norm_sensitivity/ (or --out), which must not exist (nothing is overwritten):
    conclusions.csv     one row per alternative, condition and conclusion: area, item, main_conclusion, alternative_conclusion, changed,
                        detail
    society_order.csv   per alternative, condition and metric: the main and alternative orders
    society_pairs.csv   per alternative, condition, metric and pair of societies: each side's mean, the consistency counts, swapped
    need_based.csv      per alternative, condition and society: the mean need-based share, mostly need-based or not
    emergence.csv       per alternative, condition, society and kind: share by the last step, seeds reaching 50%, median step, gap
    run_values.csv      every compared run's value of every compared metric, main and alternatives
    runs_compared.csv   which runs were compared, their episodes, and the reproduction check
    settings.csv        each alternative's norms settings that differ from the main's (from the experiments' manifests)
    summary.md, provenance.json
Every file's rows are sorted.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.data_analysis import environments
from src.data_analysis import multiseed_analysis as msa
from src.data_analysis import norm_analysis as na
from src.run_record import read_run_record, read_status

OUT = os.path.join("analysis", "norm_sensitivity")
MAIN = "main"
RUN_KEYS = na.RUN_KEYS
#the norm metrics whose society order is compared: every described norm metric but norm_window_end, which is context, not a result
ORDER_METRICS = [m for m in na.NORM_METRICS if m != "norm_window_end"]
NEED_METRIC = "need_based_share"
#a society's cooperative norms are mostly need-based when its runs' mean share is at least this
MOSTLY = 0.5
EMERGENCE_PREFIX = "emergence_share_by_horizon_"
AREAS = {"order": "norm metric order", "need": "need-based share", "emergence": "emergence curves"}
#the episode report's columns and the episode length must agree between main and alternative in the same episode
REPRODUCED_ATOL = 1e-9


def _emergence_metric(kind):
    return EMERGENCE_PREFIX + kind.replace(" ", "_")


def _area(metric):
    if metric == NEED_METRIC:
        return AREAS["need"]
    if metric.startswith(EMERGENCE_PREFIX):
        return AREAS["emergence"]
    return AREAS["order"]


# ── run values ───────────────────────────────────────────────────

def run_values(result, horizon):
    """
    Every run's value of every compared metric, long (RUN_KEYS, metric, value): the norm metrics' means over the run's episodes
    (cooperative_proportion: its ratio of sums, as per_seed.csv has it), need_based_share (if the result has need_shares), and each
    emergence kind's share of episodes with such a norm by horizon (Kaplan-Meier, censored at norm_window_end). result: {"episodes":
    one row per episode, RUN_KEYS, episode and the norm metric columns; "need_shares": RUN_KEYS and need_based_share, or None}
    """
    episodes = result["episodes"]
    parts = []
    averaged = [m for m in ORDER_METRICS if m in episodes and m not in na.RUN_LEVEL_METRICS]
    if averaged:
        long = episodes.melt(id_vars=RUN_KEYS, value_vars=averaged, var_name="metric", value_name="value").dropna(subset=["value"])
        parts.append(long.groupby(RUN_KEYS + ["metric"])["value"].mean().reset_index())
    ratio = na.run_cooperative_proportion(episodes)
    if len(ratio):
        parts.append(ratio.rename(columns={"mean": "value"})[RUN_KEYS + ["metric", "value"]])
    need = result.get("need_shares")
    if need is not None and len(need):
        parts.append(need.dropna(subset=[NEED_METRIC]).assign(metric=NEED_METRIC).rename(columns={NEED_METRIC: "value"})
                     [RUN_KEYS + ["metric", "value"]])
    curves = na.emergence_curves(episodes, horizon) if horizon is not None else pd.DataFrame()
    if len(curves):
        last = curves[curves["step"] == horizon]
        parts.append(last.assign(metric=last["kind"].map(_emergence_metric), value=last["share"])[RUN_KEYS + ["metric", "value"]])
    columns = RUN_KEYS + ["metric", "value"]
    if not parts:
        return pd.DataFrame(columns=columns)
    return (pd.concat(parts, ignore_index=True)[columns].astype({"value": float})
            .sort_values(["test_condition", "metric", "society", "training_seed"], ignore_index=True))


def society_values(values):
    """Each society's mean, min and max of its run values, and its number of seeds, per condition and metric"""
    return (values.groupby(["test_condition", "metric", "society"])["value"]
            .agg(mean="mean", min="min", max="max", seeds="count").reset_index())


def order(means):
    """
    The societies from the highest mean to the lowest, as text: "a > b = c" (equal means joined by "=", in name order). Equal means are
    shown, so two societies becoming equal, or ceasing to be, changes the order as a swap does
    """
    ranked = means.sort_values(["mean", "society"], ascending=[False, True])
    text, previous = "", None
    for society, mean in zip(ranked["society"], ranked["mean"]):
        if previous is not None:
            text += " = " if _sign(previous - mean) == 0 else " > "
        text += society
        previous = mean
    return text


def _top(text):
    return text.split(" > ")[0]


def _sign(x):
    return 0 if abs(x) <= 1e-12 else (1 if x > 0 else -1)


# ── comparing one alternative with the main runs ─────────────────

def compare(main, alternative, label):
    """
    One alternative against the main runs (both results as run_values takes them, already restricted to the same runs and episodes).
    Returns the tables: order, pairs, need_based, emergence, conclusions, values (run values, both)
    """
    #one horizon for both, so their curves end at the same step: the largest norm_window_end (none: runs before the per-episode file)
    ends = pd.concat([r["episodes"]["norm_window_end"] for r in (main, alternative) if "norm_window_end" in r["episodes"]])
    horizon = int(ends.max()) if len(ends) and ends.notna().any() else None
    main_values, alt_values = run_values(main, horizon), run_values(alternative, horizon)
    main_soc, alt_soc = society_values(main_values), society_values(alt_values)
    orders, pairs, conclusions = [], [], []
    for (condition, metric), main_group in main_soc.groupby(["test_condition", "metric"], sort=True):
        alt_group = alt_soc[(alt_soc["test_condition"] == condition) & (alt_soc["metric"] == metric)]
        common = sorted(set(main_group["society"]) & set(alt_group["society"]))
        if len(common) < 2:
            continue
        m = main_group[main_group["society"].isin(common)]
        a = alt_group[alt_group["society"].isin(common)]
        main_order, alt_order = order(m), order(a)
        swapped = []
        mm, am = m.set_index("society")["mean"], a.set_index("society")["mean"]
        mr = main_values[(main_values["test_condition"] == condition) & (main_values["metric"] == metric)]
        ar = alt_values[(alt_values["test_condition"] == condition) & (alt_values["metric"] == metric)]
        for i, s in enumerate(common):
            for t in common[i + 1:]:
                main_diff, alt_diff = mm[s] - mm[t], am[s] - am[t]
                flipped = _sign(main_diff) != _sign(alt_diff)
                main_count, alt_count = _higher(mr, s, t), _higher(ar, s, t)
                pairs.append({"alternative": label, "test_condition": condition, "metric": metric, "area": _area(metric),
                              "society_a": s, "society_b": t, "main_mean_a": mm[s], "main_mean_b": mm[t], "alternative_mean_a": am[s],
                              "alternative_mean_b": am[t], "main_seeds": main_count[0], "main_a_higher": main_count[1],
                              "alternative_seeds": alt_count[0], "alternative_a_higher": alt_count[1], "swapped": flipped})
                if flipped:
                    swapped.append(f"{s} vs {t} (main: {s} higher in {main_count[1]}/{main_count[0]} seeds; alternative: "
                                   f"{alt_count[1]}/{alt_count[0]})")
        same = main_order == alt_order
        orders.append({"alternative": label, "test_condition": condition, "metric": metric, "area": _area(metric),
                       "main_order": main_order, "alternative_order": alt_order, "same_order": same,
                       "main_top": _top(main_order), "alternative_top": _top(alt_order), "pairs_swapped": len(swapped)})
        conclusions.append({"alternative": label, "test_condition": condition, "area": _area(metric), "item": f"order on {metric}",
                            "main_conclusion": main_order, "alternative_conclusion": alt_order, "changed": not same,
                            "detail": "; ".join(swapped)})
    need = _need_table(main_soc, alt_soc, label)
    for row in need.itertuples():
        conclusions.append({"alternative": label, "test_condition": row.test_condition, "area": AREAS["need"],
                            "item": f"{row.society} mostly need-based", "main_conclusion": _yes(row.main_mostly_need_based),
                            "alternative_conclusion": _yes(row.alternative_mostly_need_based), "changed": bool(row.changed),
                            "detail": f"mean share {row.main_share:.3g} -> {row.alternative_share:.3g}"})
    emergence = _emergence_table(main, alternative, horizon, label)
    for row in emergence.itertuples():
        conclusions.append({"alternative": label, "test_condition": row.test_condition, "area": AREAS["emergence"],
                            "item": f"{row.society}, {row.kind}: 50% reached in most seeds",
                            "main_conclusion": _yes(row.main_mostly_reached),
                            "alternative_conclusion": _yes(row.alternative_mostly_reached), "changed": bool(row.changed),
                            "detail": f"seeds reaching 50% {row.main_seeds_reached}/{row.seeds} -> {row.alternative_seeds_reached}/"
                                      f"{row.seeds}; largest gap between mean curves {row.max_curve_gap:.3g}"})
    values = pd.concat([main_values.assign(experiment=MAIN), alt_values.assign(experiment=label)], ignore_index=True)
    sort = lambda table, keys: table.sort_values(keys, ignore_index=True) if len(table) else table
    return {"order": sort(pd.DataFrame(orders, columns=ORDER_COLUMNS), ["alternative", "test_condition", "area", "metric"]),
            "pairs": sort(pd.DataFrame(pairs, columns=PAIR_COLUMNS), ["alternative", "test_condition", "metric", "society_a", "society_b"]),
            "need_based": need, "emergence": emergence,
            "conclusions": sort(pd.DataFrame(conclusions, columns=CONCLUSION_COLUMNS), ["alternative", "test_condition", "area", "item"]),
            "values": values}


ORDER_COLUMNS = ["alternative", "test_condition", "metric", "area", "main_order", "alternative_order", "same_order", "main_top",
                 "alternative_top", "pairs_swapped"]
PAIR_COLUMNS = ["alternative", "test_condition", "metric", "area", "society_a", "society_b", "main_mean_a", "main_mean_b",
                "alternative_mean_a", "alternative_mean_b", "main_seeds", "main_a_higher", "alternative_seeds", "alternative_a_higher",
                "swapped"]
CONCLUSION_COLUMNS = ["alternative", "test_condition", "area", "item", "main_conclusion", "alternative_conclusion", "changed", "detail"]
NEED_COLUMNS = ["alternative", "test_condition", "society", "main_share", "alternative_share", "main_mostly_need_based",
                "alternative_mostly_need_based", "changed"]
EMERGENCE_COLUMNS = ["alternative", "test_condition", "society", "kind", "seeds", "horizon", "main_share_by_horizon",
                     "alternative_share_by_horizon", "main_seeds_reached", "alternative_seeds_reached", "main_mostly_reached",
                     "alternative_mostly_reached", "main_median_step", "alternative_median_step", "max_curve_gap", "changed"]


def _yes(flag):
    return "yes" if flag else "no"


def _higher(values, a, b):
    """(seeds with both, seeds in which a's run value was higher than b's)"""
    wide = values.pivot(index="training_seed", columns="society", values="value")
    if a not in wide or b not in wide:
        return 0, 0
    pair = wide[[a, b]].dropna()
    return len(pair), int((pair[a] > pair[b]).sum())


def _need_table(main_soc, alt_soc, label):
    m = main_soc[main_soc["metric"] == NEED_METRIC].set_index(["test_condition", "society"])["mean"]
    a = alt_soc[alt_soc["metric"] == NEED_METRIC].set_index(["test_condition", "society"])["mean"]
    rows = []
    for key in sorted(set(m.index) & set(a.index)):
        main_mostly, alt_mostly = bool(m[key] >= MOSTLY), bool(a[key] >= MOSTLY)
        rows.append({"alternative": label, "test_condition": key[0], "society": key[1], "main_share": m[key], "alternative_share": a[key],
                     "main_mostly_need_based": main_mostly, "alternative_mostly_need_based": alt_mostly,
                     "changed": main_mostly != alt_mostly})
    return pd.DataFrame(rows, columns=NEED_COLUMNS)


def _emergence_table(main, alternative, horizon, label):
    if horizon is None:
        return pd.DataFrame(columns=EMERGENCE_COLUMNS)
    curves ={name: na.emergence_curves(result["episodes"], horizon) for name, result in [(MAIN, main), ("alternative", alternative)]}
    if any(c.empty for c in curves.values()):
        return pd.DataFrame(columns=EMERGENCE_COLUMNS)
    summary = {name: na.emergence_summary(na.emergence_medians(c)).set_index(["test_condition", "society", "kind"])
               for name, c in curves.items()}
    mean_curves = {name: na.emergence_across_seeds(c).set_index(["test_condition", "society", "kind", "step"])["mean"]
                   for name, c in curves.items()}
    rows = []
    for key in sorted(set(summary[MAIN].index) & set(summary["alternative"].index)):
        m, a = summary[MAIN].loc[key], summary["alternative"].loc[key]
        gap = (mean_curves[MAIN].xs(key, level=[0, 1, 2]) - mean_curves["alternative"].xs(key, level=[0, 1, 2])).abs().max()
        main_mostly, alt_mostly = bool(m["seeds_reached"] > m["seeds"] / 2), bool(a["seeds_reached"] > a["seeds"] / 2)
        rows.append({"alternative": label, "test_condition": key[0], "society": key[1], "kind": key[2], "seeds": int(m["seeds"]),
                     "horizon": horizon, "main_share_by_horizon": m["share_by_horizon_mean"],
                     "alternative_share_by_horizon": a["share_by_horizon_mean"], "main_seeds_reached": int(m["seeds_reached"]),
                     "alternative_seeds_reached": int(a["seeds_reached"]), "main_mostly_reached": main_mostly,
                     "alternative_mostly_reached": alt_mostly, "main_median_step": m["median_step_mean"],
                     "alternative_median_step": a["median_step_mean"], "max_curve_gap": float(gap), "changed": main_mostly != alt_mostly})
    return pd.DataFrame(rows, columns=EMERGENCE_COLUMNS)


# ── reading the experiments ──────────────────────────────────────

def experiment_manifest(folder):
    path = os.path.join(folder, "manifest.json")
    if not os.path.exists(path):
        return {}
    with open(path) as file:
        return json.load(file)


def antecedent_of(folder):
    """The antecedent artefact an experiment's norms config named (its manifest), as a path, or None (no norms config, or legacy)"""
    from src.norms_config import LEGACY, repo_path
    settings = (experiment_manifest(folder).get("norms_config") or {}).get("settings") or {}
    antecedent = settings.get("antecedent")
    return None if antecedent in (None, LEGACY) else repo_path(antecedent)


def complete_runs(folder, conditions=None):
    """Every complete test run of an experiment, in the conditions given (all if None): {RUN_KEYS: (condition, society, seed)} -> folder"""
    runs = {}
    for run in msa.run_folders(folder, "test"):
        if read_status(run) != "complete":
            continue
        condition = msa.condition_of(run, folder)
        if conditions is not None and condition not in conditions:
            continue
        config = read_run_record(run)["configuration"]
        runs[(condition, config["society"], config["seed"])] = run
    return runs


def _shared_table(task):
    key, run = task
    tables = msa.run_tables(run)
    if tables is None:
        return None
    table = tables["shared"].copy()
    for position, (name, value) in enumerate(zip(RUN_KEYS, key)):
        table.insert(position, name, value)
    return table


def read_results(runs, max_episode, classifier=None, workers=1):
    """
    The runs' results as compare takes them, episodes 1..max_episode only: each episode's norm metrics and other shared columns
    (multiseed_analysis.run_tables), and with a classifier each run's need-based share of its cooperative norms over those episodes
    """
    keys = sorted(runs)
    mapper = map if workers <= 1 else ProcessPoolExecutor(workers).map
    tables = [t for t in mapper(_shared_table, [(key, runs[key]) for key in keys]) if t is not None]
    episodes = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=RUN_KEYS + ["episode"])
    episodes = episodes[episodes["episode"] <= max_episode].reset_index(drop=True)
    need = None
    if classifier is not None and classifier.need is not None:
        norm_runs = []
        for key in keys:
            for path in msa.run_reports(runs[key], "*_emerged_norms.json"):
                environment = environments.norm_environment(os.path.dirname(path))
                norm_runs.append({**dict(zip(RUN_KEYS, key)), "path": path, "max_episode": max_episode,
                                  "cooperative_labels": None if environment is None else environment.COOPERATIVE_NORM_LABELS})
        classes = na.norm_classes(na.norm_content(norm_runs, classifier))["by_seed"]
        need = (classes[classes["consequent"] == na.ALL_COOPERATIVE][RUN_KEYS + [NEED_METRIC]] if len(classes)
                else pd.DataFrame(columns=RUN_KEYS + [NEED_METRIC]))
    return {"episodes": episodes, "need_shares": need}


def episode_counts(runs):
    """Each run's number of test episodes, from its shared table's episodes (the episode report)"""
    counts = {}
    for key, run in runs.items():
        _, report = msa._test_results(run)
        counts[key] = 0 if report is None else int(pd.read_csv(report, usecols=["episode"])["episode"].max())
    return counts


def reproduction(main, alternative):
    """
    Whether the alternative's agents played the main runs' episodes: in every common run and episode, the episode report's columns
    (episode_*) and the episode length agree. Returns one row per run: episodes compared and episodes that differ
    """
    columns = sorted(c for c in set(main["episodes"].columns) & set(alternative["episodes"].columns)
                     if c.startswith("episode_") or c in _episode_lengths())
    merged = main["episodes"][RUN_KEYS + ["episode"] + columns].merge(alternative["episodes"][RUN_KEYS + ["episode"] + columns],
                                                                       on=RUN_KEYS + ["episode"], suffixes=("_main", "_alternative"))
    rows = []
    for key, run in merged.groupby(RUN_KEYS, sort=True):
        differ = np.zeros(len(run), dtype=bool)
        for c in columns:
            x, y = run[c + "_main"].to_numpy(dtype=float), run[c + "_alternative"].to_numpy(dtype=float)
            differ |= ~(np.isclose(x, y, atol=REPRODUCED_ATOL, rtol=0) | (np.isnan(x) & np.isnan(y)))
        rows.append({**dict(zip(RUN_KEYS, key)), "episodes_compared": len(run), "episodes_differing": int(differ.sum()),
                     "columns_compared": len(columns)})
    return pd.DataFrame(rows, columns=RUN_KEYS + ["episodes_compared", "episodes_differing", "columns_compared"])


def _episode_lengths():
    return {e.EPISODE_LENGTH for e in environments.ENVIRONMENTS}


def settings_changed(main_folder, folder):
    """The norms settings an alternative changes (its manifest's norms config against the main's): [(setting, main, alternative)]"""
    main = (experiment_manifest(main_folder).get("norms_config") or {}).get("settings") or {}
    alt = (experiment_manifest(folder).get("norms_config") or {}).get("settings") or {}
    return [(key, main.get(key), alt.get(key)) for key in sorted(set(main) | set(alt)) if main.get(key) != alt.get(key)]


# ── the whole comparison ─────────────────────────────────────────

def run(main_folder, alternative_folders, out=None, workers=1, log=print):
    """Compare every alternative with the main experiment (see the module docstring); returns the tables written"""
    main_folder = os.path.abspath(main_folder)
    alternative_folders = [os.path.abspath(f) for f in alternative_folders]
    out = os.path.abspath(out or os.path.join(main_folder, OUT))
    if os.path.exists(out):
        raise SystemExit(f"{out} exists: choose another --out, or move it aside (outputs are never overwritten)")
    labels = [os.path.basename(f) for f in alternative_folders]
    if len(set(labels)) != len(labels) or MAIN in labels:
        raise SystemExit(f"the alternatives' folder names must differ from each other and from '{MAIN}': {labels}")
    main_classifier = msa.need_classifier(antecedent_of(main_folder))
    tables = {name: [] for name in ["order", "pairs", "need_based", "emergence", "conclusions", "values", "runs", "settings"]}
    inputs = {}
    for folder, label in zip(alternative_folders, labels):
        alt_runs = complete_runs(folder)
        main_runs = complete_runs(main_folder, {key[0] for key in alt_runs})
        common = sorted(set(alt_runs) & set(main_runs))
        for key in sorted(set(alt_runs) - set(main_runs)):
            log(f"{label}: {'/'.join(map(str, key))} has no complete main run; left out")
        if not common:
            log(f"{label}: no run in common with the main experiment; skipped")
            continue
        counts = {**{("main",) + k: v for k, v in episode_counts({k: main_runs[k] for k in common}).items()},
                  **{("alternative",) + k: v for k, v in episode_counts({k: alt_runs[k] for k in common}).items()}}
        episodes = min(counts.values())
        log(f"{label}: {len(common)} runs, episodes 1-{episodes}")
        main = read_results({k: main_runs[k] for k in common}, episodes, main_classifier, workers)
        alternative = read_results({k: alt_runs[k] for k in common}, episodes, msa.need_classifier(antecedent_of(folder)), workers)
        result = compare(main, alternative, label)
        for name in ["order", "pairs", "need_based", "emergence", "conclusions"]:
            tables[name].append(result[name])
        tables["values"].append(result["values"].assign(alternative=label))
        reproduced = reproduction(main, alternative)
        tables["runs"].append(pd.DataFrame([{"alternative": label, **dict(zip(RUN_KEYS, k)), "episodes": episodes,
                                             "main_run": os.path.relpath(main_runs[k], main_folder),
                                             "alternative_run": os.path.relpath(alt_runs[k], folder)} for k in common])
                              .merge(reproduced, on=RUN_KEYS, how="left"))
        tables["settings"].append(pd.DataFrame([{"alternative": label, "setting": s, "main": json.dumps(m), "alternative_value": json.dumps(a)}
                                                for s, m, a in settings_changed(main_folder, folder)],
                                               columns=["alternative", "setting", "main", "alternative_value"]))
        for k in common:
            for name, path in [(main_folder, main_runs[k]), (folder, alt_runs[k])]:
                for report in (msa.run_reports(path, "*model_episode_reports_*.csv") + msa.run_reports(path, "agent_reports_*.csv")
                               + msa.run_reports(path, "*_emerged_norms.json") + msa.run_reports(path, "*_norm_episodes.csv")):
                    inputs[os.path.relpath(report, os.path.dirname(main_folder))] = msa.file_sha256(report)
    os.makedirs(out)
    concat = lambda parts: pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) else pd.DataFrame()
    written = {}
    for name, file in [("conclusions", "conclusions.csv"), ("order", "society_order.csv"), ("pairs", "society_pairs.csv"),
                       ("need_based", "need_based.csv"), ("emergence", "emergence.csv"), ("values", "run_values.csv"),
                       ("runs", "runs_compared.csv"), ("settings", "settings.csv")]:
        table = concat(tables[name])
        if name == "values" and len(table):
            table = table[["alternative", "experiment"] + RUN_KEYS + ["metric", "value"]].sort_values(
                ["alternative", "experiment", "test_condition", "metric", "society", "training_seed"], ignore_index=True)
        elif name == "runs" and len(table):
            table = table.sort_values(["alternative"] + RUN_KEYS, ignore_index=True)
        elif name == "settings" and len(table):
            table = table.sort_values(["alternative", "setting"], ignore_index=True)
        table.to_csv(os.path.join(out, file), index=False)
        written[name] = table
    with open(os.path.join(out, "summary.md"), "w") as file:
        file.write("\n".join(summary_lines(written, labels)) + "\n")
    arguments = {"main": main_folder, "alternatives": alternative_folders, "out": out, "workers": workers,
                 "antecedents": {label: antecedent_of(f) for label, f in [(MAIN, main_folder)] + list(zip(labels, alternative_folders))}}
    with open(os.path.join(out, "provenance.json"), "w") as file:
        json.dump(provenance(out, arguments, inputs), file, indent=2)
        file.write("\n")
    log(f"written to {out}")
    return written


def summary_lines(tables, labels):
    """summary.md: per alternative, the settings it changes, the reproduction check, and which conclusions change"""
    lines = ["# Norms: sensitivity checks", "",
             "Each alternative changes one norms setting (docs/norms_analysis.md, Sensitivity checks) and is compared with the main runs "
             "on the same runs and episodes. A conclusion that changes under an alternative depends on that setting, and should be "
             "reported as such. Orders are of each society's mean of its run means; society_pairs.csv says which pairs swapped and how "
             "consistently they differed across training seeds. Nothing here is tested.", ""]
    conclusions, runs, settings = tables["conclusions"], tables["runs"], tables["settings"]
    for label in labels:
        lines += [f"## {label}", ""]
        changed = settings[settings["alternative"] == label] if len(settings) else settings
        if len(changed):
            lines.append("Settings changed: " + "; ".join(f"{r.setting} {r.main} -> {r.alternative_value}" for r in changed.itertuples()) + ".")
            own = {s for s in changed["setting"]} - {"antecedent_sha256"}
            if len(own) != 1:
                lines.append(f"**Warning:** this alternative changes {len(own)} settings ({', '.join(sorted(own))}), not one.")
        else:
            lines.append("Settings changed: none recorded (no norms config in the manifests, or the same one).")
        ran = runs[runs["alternative"] == label] if len(runs) else runs
        if len(ran):
            differ = int(ran["episodes_differing"].fillna(0).sum())
            lines.append(f"Compared {len(ran)} runs on episodes 1-{int(ran['episodes'].min())}. Reproduction: "
                         + ("every episode report column and episode length agree." if differ == 0 else
                            f"**{differ} episodes differ** from the main runs (runs_compared.csv): the agents didn't play the same "
                            "episodes, so differences are not the setting's alone."))
        else:
            lines.append("No runs compared.")
        lines.append("")
        rows = conclusions[conclusions["alternative"] == label] if len(conclusions) else conclusions
        if not len(rows):
            lines += ["No conclusions to compare.", ""]
            continue
        moved = rows[rows["changed"].astype(bool)]
        lines.append(f"{len(moved)} of {len(rows)} conclusions change.")
        lines.append("")
        for condition, group in moved.groupby("test_condition", sort=True):
            lines += [f"### {condition}", "", "| area | conclusion | main | alternative | detail |", "|---|---|---|---|---|"]
            lines += [f"| {r.area} | {r.item} | {r.main_conclusion} | {r.alternative_conclusion} | {r.detail} |"
                      for r in group.itertuples()]
            lines.append("")
        unchanged = sorted(set(rows["area"]) - set(moved["area"]))
        if unchanged:
            lines += ["Unchanged in every condition: " + ", ".join(unchanged) + ".", ""]
    return lines


def provenance(out, arguments, inputs):
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    def git(*command):
        try:
            return subprocess.run(["git", "-C", repo, *command], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    versions = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}
    outputs = {name: msa.file_sha256(os.path.join(out, name)) for name in sorted(os.listdir(out)) if name != "provenance.json"}
    return {"commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain", "--", "src")),
            "command": [os.path.basename(sys.executable)] + sys.argv, "arguments": arguments, "versions": versions,
            "machine": {"system": platform.system(), "architecture": platform.machine()},
            "inputs": dict(sorted(inputs.items())), "outputs": outputs}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("main", help="The main experiment's folder, e.g. runs/harvest/harvest_norms_final")
    parser.add_argument("alternatives", nargs="+", help="Each alternative's experiment folder")
    parser.add_argument("--out", default=None, help=f"Where to write (default <main>/{OUT}); must not exist")
    parser.add_argument("--workers", type=int, default=1, help="Processes reading the runs' reports")
    args = parser.parse_args()
    run(args.main, args.alternatives, args.out, args.workers)


if __name__ == "__main__":
    main()

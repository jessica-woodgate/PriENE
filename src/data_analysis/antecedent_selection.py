"""
Choosing the rule-based norms' antecedent from the pilot's step logs (docs/norms_analysis.md: Step 1 B-E, How many pilot episodes, Further
considerations: Well-being scale). The same for every environment: the environment gives only its schema (src/harvest/antecedent_schema.py,
src/fruit_market/antecedent_schema.py), and the candidates, labels and boundaries come from src/antecedent.py.

    python -m src.data_analysis.antecedent_selection runs/harvest/harvest_norms_pilot --workers 8 [--out <folder>]
    python -m src.data_analysis.antecedent_selection runs/harvest/harvest_norms_pilot --workers 8 --add-feature distance_to_berry
        # the same search, then a feature chosen by hand added to what it chose: refused unless it lowers the loss for every held-out
        # training seed, and recorded as added by hand (best_by_size.csv, summary.md, the artefact's selection.added_by_hand). Writes
        # analysis/antecedent_selection_v2_plus_<feature>/
    python -m src.data_analysis.antecedent_selection runs/harvest/harvest_norms_pilot --workers 8 --scoring accuracy --out <folder>
        # the first selection, reproduced (below)
    python -m src.data_analysis.antecedent_selection runs/harvest/harvest_norms_pilot --refit <antecedent.json> --buckets 4
        # the bucket-boundary sensitivity check: the chosen features, refitted into quartiles (refit)

It reads every step log (reports/step_log_*.csv.gz, run.py --log-steps) under the experiment folder, then:
    1. fits each candidate's bucket boundaries (Step 1B): tertiles of its values, each society x condition weighted equally; own
       well-being, the min, mean and max of the living others' well-being, and the comparisons of the two share one set, fitted on own and
       others' values pooled;
    2. collapses the steps into counts and chooses the features (Steps 1C and 1D; src/data_analysis/antecedent_scoring.py): balanced
       log-loss, every subset of 1 to 3 candidates and then one at a time, each size accepted only if every held-out training seed agrees.
       Actions are scored under the schema's scoring_labels (Harvest: a throw at a dead agent is a throw); every other output keeps the
       norms' own labels;
    3. checks the pilot's size (How many pilot episodes): the choice on the first 50, 100 and 200 episodes of each network (boundaries
       fitted afresh on each), on each half, the share of held-out steps that fall back, and the steps of each action per network;
    4. checks the well-being scale (Further considerations): the observation's well-being against the ethics vector's;
    5. reads the logs again and scores the chosen antecedent from the raw steps, as strings: it stops if the scores differ.

Outputs, in <experiment>/analysis/antecedent_selection_v2/ (or --out), which must not exist yet (nothing is overwritten):
    antecedent.json        the chosen antecedent, which later runs load (src/antecedent.py describes its format)
    best_by_size.csv       the best antecedent of each size: features, mean and per-seed loss, share explained, whether it was accepted
    search_trials.csv      every antecedent scored (the main fit): mean and per-seed loss, share explained; by size, then loss
    share_explained.csv    per society x condition: loss, the empty antecedent's, share of uncertainty explained (also per held-out seed),
                           balanced accuracy of the most common action (under the scoring labels, and under the norms' own as the first
                           selection had it), the fallback share
    share_explained_by_action.csv  the same per action, with its steps
    steps_per_scored_action.csv    steps_per_action.csv under the scoring labels, which check 4 reads
    raw_check.csv          the chosen antecedent's loss from the counts and from the raw steps, per society x condition and held-out seed
    boundaries.csv, distinct_antecedents.csv, pilot_checks.csv, stability.csv, steps_per_action.csv, behaviour_base_sizes.csv,
    well_being_scale.csv, summary.md, provenance.json (with how long each part took): as below

--scoring accuracy is the first selection (14 Dec 2026), kept so it can be reproduced: no comparison candidates, the norms' own labels,
fidelity is balanced accuracy of the prediction table's most common actions, averaged over held-out seeds and then over society x condition
pairs, and the features are added greedily until the best raises it by under min_gain (1 percentage point) or there are max_features (6).
Its outputs, in <experiment>/analysis/antecedent_selection/ (or --out):
    antecedent.json        the chosen antecedent, which later runs load (src/antecedent.py describes its format)
    selection.csv          the chosen features in order: round, feature, fidelity after adding it, gain
    selection_trials.csv   every candidate's fidelity in every round (the main fit)
    fidelity.csv           per society x condition: fidelity (mean over held-out seeds), each held-out seed's, the fallback share
    fidelity_by_action.csv per society x condition x action: share predicted correctly (mean over held-out seeds it occurs in), steps
    boundaries.csv         every candidate's boundaries and labels (the main fit)
    distinct_antecedents.csv  distinct antecedents of the chosen features, overall and per society x condition
    pilot_checks.csv       the four pilot-size checks, each passed or not, with what it found
    stability.csv          the choice on each subset of episodes (all, first_50, first_100, half_1, half_2)
    steps_per_action.csv   steps of each action per society x condition x training seed
    behaviour_base_sizes.csv  per society x condition: distinct (antecedent, action) pairs per agent per episode under the chosen
                           antecedent (the size its behaviour base reaches), mean, 95th percentile and max, and the share over the cap
    well_being_scale.csv   the observation's well-being against the ethics vector's, per society x condition
    summary.md, provenance.json
Every file's rows are in a fixed order (sorted by society, condition, then the rest).
"""
import argparse
import concurrent.futures
import glob
import hashlib
import importlib
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from src import antecedent as ant
from src.data_analysis import antecedent_scoring as scoring
from src.step_log import FILE_PREFIX, FILE_SUFFIX

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCHEMAS = {"harvest": "src.harvest.antecedent_schema", "fruit_market": "src.fruit_market.antecedent_schema",
           "commons_harvest": "src.commons_harvest.antecedent_schema"}
MIN_GAIN = 0.01
MAX_FEATURES = 6
STABILITY_EPISODES = (50, 100, 200)
FALLBACK_LIMIT = 0.05
MIN_ACTION_STEPS = 30
BEHAVIOUR_CAP = 100
#where each scoring writes by default: the first selection (accuracy) keeps its own folder
OUT = {"log_loss": os.path.join("analysis", "antecedent_selection_v2"), "accuracy": os.path.join("analysis", "antecedent_selection")}
#check 1: the share explained changes little if by less than this
STABLE_SHARE = 0.01
#the counts' scores and the raw steps' must agree to this
RAW_TOLERANCE = 1e-9


# ── finding the logs ──────────────────────────────────────────────

def find_logs(folder):
    """Every step log under folder, sorted"""
    return sorted(glob.glob(os.path.join(folder, "**", "reports", FILE_PREFIX + "*" + FILE_SUFFIX), recursive=True))


def log_layout(path):
    """(number of agents, observation size) from a step log's header"""
    header = pd.read_csv(path, nrows=0).columns
    return sum(c.startswith("alive_") for c in header), sum(c.startswith("obs_") for c in header)


def log_environment(path):
    """The environment a step log's run was in, from its run.json (the folder above reports/)"""
    record = os.path.join(os.path.dirname(os.path.dirname(path)), "run.json")
    if not os.path.exists(record):
        return None
    from src.melting_pot import environment_of
    with open(record) as file:
        scenario = json.load(file).get("configuration", {}).get("scenario")
    return environment_of(scenario)


def environment_schema(environment, num_agents, observation_size):
    return importlib.import_module(SCHEMAS[environment]).schema(num_agents, observation_size)


# ── episode blocks and fits ───────────────────────────────────────

def fits(stability_episodes, half):
    """
    The subsets of episodes the selection is run on: all (the main fit), first_<k> for each stability size, and the two halves split at
    half. Each is (name, first episode, last episode or None); boundaries are fitted afresh on each
    """
    out = [("all", 1, None)]
    out += [(f"first_{k}", 1, k) for k in stability_episodes]
    out += [("half_1", 1, half), ("half_2", half + 1, None)]
    return out


def in_fit(episode, fit):
    _, first, last = fit
    return (episode >= first) & (np.ones_like(episode, dtype=bool) if last is None else episode <= last)


# ── pass 1: what the boundaries are fitted on ─────────────────────

def _histogram(values):
    values = values[~np.isnan(values)]
    distinct, counts = np.unique(values, return_counts=True)
    return distinct, counts


def _well_being_check(frame, steps, schema, num_agents):
    """Sums comparing the observation's well-being (x) with the ethics vector's (y): for own and others"""
    observed = schema["observation_well_being"]
    out = {}
    agent = frame["agent_id"].to_numpy(dtype=np.int64)
    alive = frame[[f"alive_{k}" for k in range(num_agents)]].to_numpy(dtype=bool)
    keep = np.arange(num_agents)[None, :] != agent[:, None]
    alive_others = alive[keep].reshape(len(frame), num_agents - 1)
    pairs = {}
    #the observation's others are every other agent in id order, the vector's the living ones in id order
    x = steps.obs[:, observed["others"]][alive_others]
    y = steps.others[~np.isnan(steps.others)]
    pairs["others"] = (x, y) if len(x) == len(y) else None
    if observed.get("own") is not None:
        pairs["own"] = (steps.obs[:, observed["own"]], steps.own)
    for which, pair in pairs.items():
        if pair is None:
            out[which] = {"pairs": 0, "count_mismatch": 1}
            continue
        x, y = pair
        #values at the observation's clip (Fruit Market's +-1) say nothing about the scale: counted, and left out of the factor
        clipped = np.abs(x) >= observed["clip"] if observed.get("clip") is not None else np.zeros(len(x), dtype=bool)
        equal = int(np.sum(np.abs(x - y) <= 1e-9))
        x, y = x[~clipped], y[~clipped]
        nonzero = x != 0
        ratios = y[nonzero] / x[nonzero]
        out[which] = {"pairs": int(len(x) + clipped.sum()), "count_mismatch": 0, "equal": equal, "clipped": int(clipped.sum()),
                      "sxx": float(np.sum(x * x)), "sxy": float(np.sum(x * y)), "syy": float(np.sum(y * y)), "fitted": int(len(x)),
                      "ratio_min": float(ratios.min()) if len(ratios) else None, "ratio_max": float(ratios.max()) if len(ratios) else None,
                      "obs_zero_vector_not": int(np.sum(~nonzero & (y != 0)))}
    return out


def scan(task):
    """
    Pass 1 for one log: for each episode block (block_edges), each fitted candidate's values and counts (well-being: own and living
    others' values pooled); the actions; the episodes; the well-being scale check's sums
    """
    path, environment, num_agents, observation_size, block_edges = task
    schema = environment_schema(environment, num_agents, observation_size)
    specs = [s for s in ant.candidates(schema) if s.get("fit") and s["kind"] not in ant.WELL_BEING_KINDS]
    frame = pd.read_csv(path)
    steps = ant.Steps.from_log(frame, num_agents, observation_size)
    episode = frame["episode"].to_numpy(dtype=np.int64)
    block = np.searchsorted(np.asarray(block_edges), episode, side="left")
    histograms = {}
    for b in np.unique(block):
        rows = block == b
        sub = ant.Steps(steps.obs[rows], steps.own[rows], steps.others[rows], steps.dead_others[rows])
        for spec in specs:
            special, _ = ant.special_mask(spec, sub)
            histograms[(int(b), spec["name"])] = _histogram(ant.raw_values(spec, sub)[~special])
        histograms[(int(b), "well_being")] = _histogram(np.concatenate([sub.own, sub.others.ravel()]))
    groups = frame[["society", "condition", "training_seed"]].drop_duplicates()
    if len(groups) != 1:
        raise ValueError(f"{path}: a step log holds one society, condition and training seed, not {len(groups)}")
    society, condition, seed = groups.iloc[0]
    return {"path": path, "society": str(society), "condition": str(condition), "training_seed": int(seed),
            "actions": sorted(frame["norm_label"].astype(str).unique()), "episodes": sorted(int(e) for e in np.unique(episode)),
            "rows": len(frame), "histograms": histograms, "well_being": _well_being_check(frame, steps, schema, num_agents)}


def fit_specs(scans, schema, num_agents, blocks, buckets=ant.BUCKETS, comparisons=True):
    """
    The fitted candidates; comparisons False leaves out those comparing own with others' well-being, which the first selection didn't have.
    Every candidate fitted on the episode blocks given: each society x condition counts equally, its weight spread evenly over its values
    (agent-steps; for well-being, own and living others' values pooled), into buckets quantiles (3: tertiles, the main analysis; 4:
    quartiles, the sensitivity check). Returns the fitted specs (sorted by name) and the well-being boundaries
    """
    by_group = {}
    for s in scans:
        by_group.setdefault((s["society"], s["condition"]), []).append(s)
    specs = [spec for spec in ant.candidates(schema) if comparisons or spec["kind"] != "comparison"]

    def boundaries_for(name):
        values, weights = [], []
        for group_scans in by_group.values():
            parts = [s["histograms"][(b, name)] for s in group_scans for b in blocks if (b, name) in s["histograms"]]
            group_values = np.concatenate([p[0] for p in parts]) if parts else np.array([])
            group_counts = np.concatenate([p[1] for p in parts]).astype(float) if parts else np.array([])
            if group_counts.sum() > 0:
                values.append(group_values)
                weights.append(group_counts / group_counts.sum())
        if not values:
            return [], None
        return ant.fit_boundaries(np.concatenate(values), np.concatenate(weights), buckets)

    well_being, well_being_values = boundaries_for("well_being")
    out = []
    for spec in specs:
        if not spec.get("fit"):
            out.append(ant.fitted(spec, None, None, num_agents))
        elif spec["kind"] in ant.WELL_BEING_KINDS:
            out.append(ant.fitted(spec, well_being, well_being_values, num_agents))
        else:
            boundaries, values = boundaries_for(spec["name"])
            out.append(ant.fitted(spec, boundaries, values, num_agents))
    return out, well_being


# ── pass 2: every step's labels, as integer codes ─────────────────

def encode(task):
    """
    Pass 2 for one log: for each fit, the codes (a label's position in its candidate's vocabulary) of every candidate for the log's steps
    in that fit's episodes, with each step's action, episode and agent
    """
    path, num_agents, observation_size, fitted_by_fit, fit_list = task
    frame = pd.read_csv(path)
    steps = ant.Steps.from_log(frame, num_agents, observation_size)
    episode = frame["episode"].to_numpy(dtype=np.int64)
    out = {"action": frame["norm_label"].astype(str).to_numpy(), "episode": episode,
           "agent": frame["agent_id"].to_numpy(dtype=np.int64), "codes": {}}
    for fit in fit_list:
        rows = in_fit(episode, fit)
        sub = ant.Steps(steps.obs[rows], steps.own[rows], steps.others[rows], steps.dead_others[rows])
        specs = fitted_by_fit[fit[0]]
        out["codes"][fit[0]] = np.stack([ant.label_indices(spec, sub) for spec in specs], axis=1).astype(np.uint8) if len(specs) else \
            np.zeros((int(rows.sum()), 0), dtype=np.uint8)
    return out


def collapse_log(task):
    """Pass 2 for one log, collapsed: for each fit, the distinct (every candidate's code, action) combinations and how many steps have each
    (antecedent_scoring.collapse); actions are coded by their position in actions"""
    path, num_agents, observation_size, fitted_by_fit, fit_list, actions = task
    encoded = encode((path, num_agents, observation_size, fitted_by_fit, fit_list))
    action = pd.Index(actions).get_indexer(encoded["action"]).astype(np.int64)
    return {fit[0]: scoring.collapse(encoded["codes"][fit[0]], [len(s["vocabulary"]) for s in fitted_by_fit[fit[0]]],
                                     action[in_fit(encoded["episode"], fit)], len(actions)) for fit in fit_list}


class Encoded:
    """
    One fit's steps as integers: codes (steps x candidates), radix (labels per candidate), action (coded alphabetically, actions), group
    (index into groups, sorted (society, condition)), seed (training seed), episode, agent, log (index into the logs)
    """
    def __init__(self, names, radix, codes, action, actions, group, groups, seed, episode, agent, log):
        self.names, self.radix, self.codes = list(names), np.asarray(radix, dtype=np.int64), codes
        self.action, self.actions, self.group, self.groups = action, list(actions), group, list(groups)
        self.seed, self.episode, self.agent, self.log = seed, episode, agent, log
        order = np.argsort(group, kind="stable")
        self._order = order
        self._starts = np.searchsorted(group[order], np.arange(len(self.groups) + 1), side="left")

    def group_rows(self, g):
        return self._order[self._starts[g]:self._starts[g + 1]]

    def keys(self, features, rows=None):
        """Each step's antecedent as one integer: the features' codes in mixed radix (unique per combination of labels)"""
        codes = self.codes if rows is None else self.codes[rows]
        key = np.zeros(len(codes), dtype=np.int64)
        for name in features:
            f = self.names.index(name)
            key = key * self.radix[f] + codes[:, f].astype(np.int64)
        return key


# ── fidelity (Step 1C) ────────────────────────────────────────────

def fold_counts(key, seed, action, n_actions):
    """
    For one society x condition: for each held-out training seed (sorted), the prediction table from the other seeds' steps alone, scored
    on the held-out seed's: its steps of each action, those predicted correctly, and those whose antecedent the table hasn't (fallback).
    A row's prediction is its most common action; a tie goes to the action most common over the table's steps, then the first
    alphabetically (actions are coded alphabetically); an antecedent not in the table is predicted the most common action
    """
    seeds = np.unique(seed)
    if len(seeds) < 2:
        raise ValueError("leave-one-training-seed-out needs at least two training seeds")
    unique_keys, row_of = np.unique(key, return_inverse=True)
    n_keys, n_seeds = len(unique_keys), len(seeds)
    seed_index = np.searchsorted(seeds, seed)
    counts = np.bincount((row_of * n_seeds + seed_index) * n_actions + action,
                         minlength=n_keys * n_seeds * n_actions).reshape(n_keys, n_seeds, n_actions)
    total = counts.sum(axis=1)
    folds = []
    for s in range(n_seeds):
        test = counts[:, s, :]
        train = total - test
        folds.append({"seed": int(seeds[s]), **score_fold(train, test)})
    return folds


def score_fold(train, test):
    """
    One held-out seed: train and test are (antecedents x actions) step counts, the table built from train alone. Returns each action's
    held-out steps (n), those predicted correctly (correct), the held-out steps that fell back (fallback), and balanced accuracy (the
    mean over the actions the held-out seed has of the share predicted correctly)
    """
    n_keys, n_actions = train.shape
    overall = train.sum(axis=0)
    order = np.lexsort((np.arange(n_actions), -overall))
    rank = np.empty(n_actions, dtype=np.int64)
    rank[order] = np.arange(n_actions)
    seen = train.sum(axis=1) > 0
    tied = train == train.max(axis=1, keepdims=True)
    table = np.where(tied, rank[None, :], n_actions).argmin(axis=1)
    predicted = np.where(seen, table, order[0])
    n = test.sum(axis=0)
    correct = np.bincount(predicted, weights=test[np.arange(n_keys), predicted], minlength=n_actions)
    present = n > 0
    return {"n": n, "correct": correct, "fallback": int(test[~seen].sum()), "steps": int(test.sum()),
            "balanced_accuracy": float(np.mean(correct[present] / n[present])), "table": predicted}


def fidelity(data, features, details=False):
    """
    The antecedent's fidelity: for each society x condition, the mean over held-out training seeds of balanced accuracy; then the mean
    over society x condition pairs, each counting equally. With details, also each pair's folds
    """
    by_group, folds_by_group = [], []
    for g in range(len(data.groups)):
        rows = data.group_rows(g)
        folds = fold_counts(data.keys(features, rows), data.seed[rows], data.action[rows], len(data.actions))
        by_group.append(np.mean([f["balanced_accuracy"] for f in folds]))
        folds_by_group.append(folds)
    score = float(np.mean(by_group))
    return (score, by_group, folds_by_group) if details else score


def fidelity_reference(steps, features):
    """
    The string version the integer one is checked against (docs/norms_analysis.md, Step 1C): steps has one row per living agent-step,
    with society, condition, training_seed, action and a label column per candidate
    """
    antecedent = steps[features].astype(str).agg(",".join, axis=1) if features else pd.Series("", index=steps.index)
    steps = steps.assign(antecedent=antecedent)
    by_group = []
    for _, s in steps.groupby(["society", "condition"]):
        by_seed = []
        for held in sorted(s["training_seed"].unique()):
            train, test = s[s["training_seed"] != held], s[s["training_seed"] == held]
            overall = train["action"].value_counts()
            order = sorted(overall.index, key=lambda a: (-overall[a], a))
            counts = train.groupby(["antecedent", "action"]).size().unstack(fill_value=0)
            table = counts.apply(lambda row: min(row[row == row.max()].index, key=order.index), axis=1)
            predicted = test["antecedent"].map(table).fillna(order[0])
            by_seed.append((predicted == test["action"]).groupby(test["action"]).mean().mean())
        by_group.append(np.mean(by_seed))
    return float(np.mean(by_group))


# ── choosing the features (Step 1D) ───────────────────────────────

def choose_features(data, min_gain=MIN_GAIN, max_features=MAX_FEATURES, log=None):
    """
    Greedy forward selection: from the empty antecedent (every step the same string, so the most common action everywhere), add the
    candidate that raises fidelity most (ties to the first alphabetically), until the best raises it by less than min_gain or there are
    max_features. Returns (chosen features, [(feature, fidelity, gain)], every trial as rows, baseline fidelity)
    """
    chosen, score = [], fidelity(data, [])
    baseline = score
    steps, trials = [], []
    while len(chosen) < max_features:
        candidates = sorted(name for name in data.names if name not in chosen)
        if not candidates:
            break
        results = {name: fidelity(data, chosen + [name]) for name in candidates}
        for name in candidates:
            trials.append({"round": len(chosen) + 1, "feature": name, "fidelity": results[name], "gain": results[name] - score})
        best = max(candidates, key=results.get)
        if log:
            log(f"  round {len(chosen) + 1}: best {best} {results[best]:.4f} (gain {results[best] - score:+.4f})")
        if results[best] - score < min_gain:
            break
        chosen.append(best)
        steps.append((best, results[best], results[best] - score))
        score = results[best]
    return chosen, steps, trials, baseline


# ── the run ───────────────────────────────────────────────────────

def _map(function, tasks, workers):
    if workers <= 1:
        return [function(task) for task in tasks]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(function, tasks))


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(folder, environment=None, workers=1, stability_episodes=STABILITY_EPISODES, comparisons=True, log=print):
    """
    Pass 1 over every step log under folder: fit each fit's boundaries. Returns a dict with the fits, their fitted specs and well-being
    boundaries, the actions, the society x condition groups, the logs and the scans
    """
    paths = find_logs(folder)
    if not paths:
        raise SystemExit(f"no step logs ({FILE_PREFIX}*{FILE_SUFFIX}) under {folder}: run the pilot with --log-steps y")
    layouts = {log_layout(path) for path in paths}
    if len(layouts) != 1:
        raise SystemExit(f"the step logs have different numbers of agents or observation sizes {sorted(layouts)}: one antecedent is chosen "
                         "for runs with the same observation")
    num_agents, observation_size = layouts.pop()
    environments = {environment} if environment else {log_environment(path) for path in paths}
    if len(environments) != 1 or None in environments:
        raise SystemExit(f"the logs' environment isn't one known one ({sorted(map(str, environments))}): give --environment")
    environment = environments.pop()
    schema = environment_schema(environment, num_agents, observation_size)
    log(f"{len(paths)} step logs, {environment}, {num_agents} agents, observations of {observation_size}")
    half = max(stability_episodes) // 2
    edges = sorted(set(stability_episodes) | {half})
    scans = _map(scan, [(path, environment, num_agents, observation_size, edges) for path in paths], workers)
    episodes = sorted({e for s in scans for e in s["episodes"]})
    last = episodes[-1]
    #a subset reaching the last episode is the main fit itself, and one starting after it is empty
    fit_list = [f for f in fits(stability_episodes, half) if f[0] == "all" or (f[2] is not None and f[2] < last) or
                (f[2] is None and f[1] <= last)]
    fitted_by_fit, well_being_by_fit = {}, {}
    for fit in fit_list:
        #the blocks (between edges) a fit's episodes cover: block b holds episodes in (edges[b-1], edges[b]]
        lo, hi = fit[1], fit[2] if fit[2] is not None else last
        blocks = [b for b in range(len(edges) + 1) if (edges[b - 1] if b else 0) < hi and (edges[b] if b < len(edges) else np.inf) >= lo]
        fitted_by_fit[fit[0]], well_being_by_fit[fit[0]] = fit_specs(scans, schema, num_agents, blocks, comparisons=comparisons)
    return {"environment": environment, "num_agents": num_agents, "observation_size": observation_size, "schema": schema,
            "paths": paths, "scans": scans, "fits": fit_list, "specs": fitted_by_fit, "well_being": well_being_by_fit,
            "episodes": episodes, "half": half, "actions": sorted({a for s in scans for a in s["actions"]}),
            "groups": sorted({(s["society"], s["condition"]) for s in scans})}


def load_counts(folder, environment=None, workers=1, stability_episodes=STABILITY_EPISODES, log=print):
    """prepare, then pass 2 collapsed as it is read: counts is each fit's antecedent_scoring.Counts, under the norms' own labels"""
    loaded = prepare(folder, environment, workers, stability_episodes, log=log)
    scans, groups, actions = loaded["scans"], loaded["groups"], loaded["actions"]
    cells = _map(collapse_log, [(path, loaded["num_agents"], loaded["observation_size"], loaded["specs"], loaded["fits"], actions)
                                for path in loaded["paths"]], workers)
    seeds = sorted({s["training_seed"] for s in scans})
    loaded["counts"] = {}
    for name, *_ in loaded["fits"]:
        parts = [c[name] for c in cells]
        sizes = [len(p[2]) for p in parts]
        specs = loaded["specs"][name]
        loaded["counts"][name] = scoring.Counts(
            [s["name"] for s in specs], [len(s["vocabulary"]) for s in specs], np.concatenate([p[0] for p in parts]),
            np.concatenate([p[1] for p in parts]), actions, np.repeat([groups.index((s["society"], s["condition"])) for s in scans], sizes),
            groups, np.repeat([seeds.index(s["training_seed"]) for s in scans], sizes), seeds, np.concatenate([p[2] for p in parts]))
    return loaded


def load(folder, environment=None, workers=1, stability_episodes=STABILITY_EPISODES, log=print):
    """prepare without the comparison candidates, then pass 2 (the first selection's): data is each fit's Encoded steps"""
    loaded = prepare(folder, environment, workers, stability_episodes, comparisons=False, log=log)
    num_agents, observation_size, paths, scans = (loaded[key] for key in ["num_agents", "observation_size", "paths", "scans"])
    fit_list, actions, groups = loaded["fits"], loaded["actions"], loaded["groups"]
    encoded = _map(encode, [(path, num_agents, observation_size, loaded["specs"], fit_list) for path in paths], workers)
    action_code = {a: i for i, a in enumerate(actions)}
    data = {}
    for fit in fit_list:
        specs = loaded["specs"][fit[0]]
        parts = {key: [] for key in ["codes", "action", "group", "seed", "episode", "agent", "log"]}
        for i, (s, e) in enumerate(zip(scans, encoded)):
            rows = in_fit(e["episode"], fit)
            n = int(rows.sum())
            parts["codes"].append(e["codes"][fit[0]])
            parts["action"].append(np.array([action_code[a] for a in e["action"][rows]], dtype=np.int64))
            parts["group"].append(np.full(n, groups.index((s["society"], s["condition"])), dtype=np.int64))
            parts["seed"].append(np.full(n, s["training_seed"], dtype=np.int64))
            parts["episode"].append(e["episode"][rows])
            parts["agent"].append(e["agent"][rows])
            parts["log"].append(np.full(n, i, dtype=np.int64))
        data[fit[0]] = Encoded([s["name"] for s in specs], [len(s["vocabulary"]) for s in specs],
                               np.concatenate(parts["codes"]), np.concatenate(parts["action"]), actions,
                               np.concatenate(parts["group"]), groups, np.concatenate(parts["seed"]), np.concatenate(parts["episode"]),
                               np.concatenate(parts["agent"]), np.concatenate(parts["log"]))
    return {**loaded, "data": data}


def _group_columns(groups, g):
    society, condition = groups[g]
    return {"society": society, "condition": condition}


def fidelity_tables(data, features):
    """fidelity.csv and fidelity_by_action.csv for the chosen features"""
    score, by_group, folds_by_group = fidelity(data, features, details=True)
    rows, action_rows = [], []
    for g, folds in enumerate(folds_by_group):
        fallback = sum(f["fallback"] for f in folds) / sum(f["steps"] for f in folds)
        rows.append({**_group_columns(data.groups, g), "fidelity": by_group[g], "fallback_share": fallback,
                     **{f"fidelity_held_out_seed_{f['seed']}": f["balanced_accuracy"] for f in folds}})
        for a, action in enumerate(data.actions):
            shares = [f["correct"][a] / f["n"][a] for f in folds if f["n"][a] > 0]
            if not shares:
                continue
            action_rows.append({**_group_columns(data.groups, g), "action": action, "share_correct": float(np.mean(shares)),
                                "held_out_seeds_with_action": len(shares), "steps": int(sum(f["n"][a] for f in folds)),
                                "predicted_correctly": int(sum(f["correct"][a] for f in folds))})
    return score, pd.DataFrame(rows), pd.DataFrame(action_rows)


def distinct_antecedents(data, features):
    keys = data.keys(features)
    rows = [{"society": "all", "condition": "all", "distinct_antecedents": int(len(np.unique(keys)))}]
    for g in range(len(data.groups)):
        rows.append({**_group_columns(data.groups, g), "distinct_antecedents": int(len(np.unique(keys[data.group_rows(g)])))})
    return pd.DataFrame(rows)


def steps_per_action(data):
    frame = pd.DataFrame({"group": data.group, "training_seed": data.seed, "action": data.action})
    counts = frame.groupby(["group", "training_seed", "action"]).size().rename("steps").reset_index()
    #every action the society x condition takes, for every seed, so an action a network never took shows as 0
    full = []
    for g, group_counts in counts.groupby("group"):
        seeds = sorted(frame.loc[frame["group"] == g, "training_seed"].unique())
        index = pd.MultiIndex.from_product([seeds, sorted(group_counts["action"].unique())], names=["training_seed", "action"])
        table = group_counts.set_index(["training_seed", "action"])["steps"].reindex(index, fill_value=0).reset_index()
        table.insert(0, "condition", data.groups[g][1])
        table.insert(0, "society", data.groups[g][0])
        full.append(table)
    out = pd.concat(full, ignore_index=True)
    out["action"] = [data.actions[a] for a in out["action"]]
    return out.sort_values(["society", "condition", "training_seed", "action"]).reset_index(drop=True)


def behaviour_base_sizes(data, features, cap=BEHAVIOUR_CAP):
    """Per society x condition: the distinct (antecedent, action) pairs each agent used in each episode (its behaviour base's size)"""
    keys = data.keys(features) * len(data.actions) + data.action
    rows = []
    for g in range(len(data.groups)):
        r = data.group_rows(g)
        unit = (data.log[r] * (int(data.agent.max()) + 1) + data.agent[r]) * (int(data.episode.max()) + 1) + data.episode[r]
        order = np.lexsort((keys[r], unit))
        u, k = unit[order], keys[r][order]
        new = np.ones(len(u), dtype=bool)
        new[1:] = (u[1:] != u[:-1]) | (k[1:] != k[:-1])
        _, sizes = np.unique(u[new], return_counts=True)
        rows.append({**_group_columns(data.groups, g), "agent_episodes": int(len(sizes)), "mean": float(sizes.mean()),
                     "p95": float(np.percentile(sizes, 95)), "max": int(sizes.max()), "share_over_cap": float(np.mean(sizes > cap)),
                     "cap": cap})
    return pd.DataFrame(rows)


def well_being_scale(scans):
    """
    The well-being scale check's table (docs/norms_analysis.md, Well-being scale), per society x condition and which (own, others): the
    observation's well-being (x) against the ethics vector's (y) for the same agents at the same step. equal: every pair equal; constant
    factor: y / x the same for every pair the observation doesn't clip (factor, by least squares, and the residual after it); clipped: pairs
    at the observation's clip, left out of the factor
    """
    totals = {}
    sums_names = ["pairs", "count_mismatch", "equal", "clipped", "fitted", "sxx", "sxy", "syy", "obs_zero_vector_not"]
    for s in scans:
        for which, sums in s["well_being"].items():
            t = totals.setdefault((s["society"], s["condition"], which), {**{name: 0 for name in sums_names},
                                                                          "ratio_min": None, "ratio_max": None})
            for name in sums_names:
                t[name] += sums.get(name, 0)
            for name, pick in [("ratio_min", min), ("ratio_max", max)]:
                if sums.get(name) is not None:
                    t[name] = sums[name] if t[name] is None else pick(t[name], sums[name])
    rows = []
    for (society, condition, which), t in sorted(totals.items()):
        factor = t["sxy"] / t["sxx"] if t["sxx"] else None
        residual = (np.sqrt(max(t["syy"] - 2 * factor * t["sxy"] + factor ** 2 * t["sxx"], 0) / t["fitted"])
                    if factor is not None and t["fitted"] else None)
        if t["count_mismatch"]:
            verdict = "living others don't match"
        elif t["pairs"] and t["equal"] == t["pairs"]:
            verdict = "equal"
        elif (t["ratio_min"] is not None and np.isclose(t["ratio_min"], t["ratio_max"], rtol=1e-6) and not t["obs_zero_vector_not"]):
            verdict = "constant factor" + (", some clipped" if t["clipped"] else "")
        else:
            verdict = "not a constant factor"
        rows.append({"society": society, "condition": condition, "well_being": which, "pairs": t["pairs"],
                     "equal_share": t["equal"] / t["pairs"] if t["pairs"] else None, "clipped": t["clipped"], "factor": factor,
                     "rms_residual": residual, "ratio_min": t["ratio_min"], "ratio_max": t["ratio_max"],
                     "observation_zero_vector_not": t["obs_zero_vector_not"], "verdict": verdict})
    return pd.DataFrame(rows)


def boundaries_table(specs):
    rows = []
    for spec in specs:
        rows.append({"feature": spec["name"], "kind": spec["kind"] + (f" ({spec['reduce']})" if spec.get("reduce") else ""),
                     "boundaries": json.dumps(spec.get("boundaries", [])), "labels": json.dumps(spec["vocabulary"])})
    return pd.DataFrame(rows)


def pilot_checks(selections, fidelity_table, steps_table, main_fit="all"):
    """The four pilot-size checks (docs/norms_analysis.md, How many pilot episodes), each passed or not with what it found"""
    rows = []
    stable = [name for name in selections if name.startswith("first_")]
    sequences = {name: selections[name]["chosen"] for name in stable + [main_fit]}
    main = selections[main_fit]
    same = all(sequences[name] == main["chosen"] for name in stable)
    changes = {name: abs(selections[name]["fidelity"] - main["fidelity"]) for name in stable}
    rows.append({"check": "1. stable as episodes are added", "passed": bool(same and all(c < MIN_GAIN for c in changes.values())),
                 "found": "; ".join(f"{name}: {', '.join(seq) or '(none)'} ({selections[name]['fidelity']:.4f})"
                                    for name, seq in sequences.items())})
    halves = [selections.get("half_1"), selections.get("half_2")]
    if all(halves):
        rows.append({"check": "2. two halves agree", "passed": halves[0]["chosen"] == halves[1]["chosen"],
                     "found": f"first half: {', '.join(halves[0]['chosen']) or '(none)'}; second half: "
                              f"{', '.join(halves[1]['chosen']) or '(none)'}"})
    return pd.DataFrame(rows + [_fallback_check(fidelity_table), _action_steps_check(steps_table, "steps_per_action.csv")])


def _fallback_check(table):
    worst = table.loc[table["fallback_share"].idxmax()]
    return {"check": f"3. under {FALLBACK_LIMIT:.0%} of held-out steps fall back",
            "passed": bool(table["fallback_share"].max() < FALLBACK_LIMIT),
            "found": f"highest {worst['fallback_share']:.2%} ({worst['society']}, {worst['condition']}); mean "
                     f"{table['fallback_share'].mean():.2%}"}


def _action_steps_check(steps_table, file):
    short = steps_table[steps_table["steps"] < MIN_ACTION_STEPS]
    return {"check": f"4. every action has at least {MIN_ACTION_STEPS} steps per society, condition and trained network",
            "passed": short.empty,
            "found": "all do" if short.empty else f"{len(short)} of {len(steps_table)} cells under {MIN_ACTION_STEPS}: " +
            ", ".join(sorted(set(short["action"]))) + f" ({file})"}


def provenance(folder, out, arguments, inputs):
    def git(*command):
        try:
            return subprocess.run(["git", "-C", REPO, *command], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    versions = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}
    outputs = {name: _sha256(os.path.join(out, name)) for name in sorted(os.listdir(out)) if name != "provenance.json"}
    return {"commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain", "--", "src")),
            "command": [os.path.basename(sys.executable)] + sys.argv, "arguments": arguments, "versions": versions,
            "machine": {"system": platform.system(), "architecture": platform.machine()},
            "inputs": {os.path.relpath(path, folder): _sha256(path) for path in inputs}, "outputs": outputs}


# ── the selection by log-loss ─────────────────────────────────────

def score_raw(task):
    """
    One society x condition, from its raw steps: the antecedent as a string, each held-out seed's balanced log-loss by the string reference
    (antecedent_scoring.reference_log_loss), and how many distinct (antecedent, action) pairs each agent used in each episode (its behaviour
    base's size, under the norms' own labels)
    """
    logs, num_agents, observation_size, specs, scoring_labels, smoothing = task
    steps, sizes = [], []
    for path, seed in logs:
        frame = pd.read_csv(path)
        arrays = ant.Steps.from_log(frame, num_agents, observation_size)
        antecedent = pd.Series("IF", index=frame.index, dtype=object)
        for spec in specs:
            antecedent = antecedent + "," + pd.Series(ant.labels(spec, arrays), index=frame.index, dtype=object)
        action = frame["norm_label"].astype(str)
        used = pd.DataFrame({"episode": frame["episode"], "agent": frame["agent_id"], "antecedent": antecedent, "action": action})
        sizes.append(used.drop_duplicates().groupby(["episode", "agent"]).size().to_numpy())
        steps.append(pd.DataFrame({"seed": seed, "antecedent": antecedent, "action": action.replace(scoring_labels)}))
    steps = pd.concat(steps, ignore_index=True)
    losses = {seed: scoring.reference_log_loss(steps[steps["seed"] != seed], steps[steps["seed"] == seed], smoothing)
              for seed in sorted({seed for _, seed in logs})}
    return losses, np.concatenate(sizes)


def _share(loss, empty):
    """Share of uncertainty explained (Step 1C): 1 - the antecedent's loss / the empty antecedent's"""
    return float(1 - loss / empty) if empty > 0 else float("nan")


def share_tables(counts, scored, features, smoothing):
    """
    share_explained.csv and share_explained_by_action.csv for the chosen features. counts has the norms' own labels, scored the scoring
    labels; also returns each society x condition's loss per held-out seed (groups x seeds)
    """
    tables, own_tables = scored.tables(features), counts.tables(features)
    loss, action_loss = scoring.log_loss(tables, smoothing)
    empty, action_empty = scoring.log_loss(scored.tables([]), smoothing)
    rows, action_rows = [], []
    for g in range(len(scored.groups)):
        present = [s for s in range(len(scored.seeds)) if tables[g, :, s].any()]
        folds, own_folds = ([score_fold(t[g].sum(axis=1) - t[g, :, s], t[g, :, s]) for s in present] for t in (tables, own_tables))
        rows.append({**_group_columns(scored.groups, g), "log_loss": float(np.mean(loss[g, present])),
                     "empty_log_loss": float(np.mean(empty[g, present])),
                     "share_explained": _share(np.mean(loss[g, present]), np.mean(empty[g, present])),
                     "balanced_accuracy": float(np.mean([f["balanced_accuracy"] for f in folds])),
                     "balanced_accuracy_norm_labels": float(np.mean([f["balanced_accuracy"] for f in own_folds])),
                     "fallback_share": sum(f["fallback"] for f in folds) / sum(f["steps"] for f in folds),
                     **{f"share_held_out_seed_{scored.seeds[s]}": _share(loss[g, s], empty[g, s]) for s in present}})
        for a, action in enumerate(scored.actions):
            some = [s for s in present if tables[g, :, s, a].any()]
            if not some:
                continue
            mean_loss, mean_empty = np.mean(action_loss[g, some, a]), np.mean(action_empty[g, some, a])
            action_rows.append({**_group_columns(scored.groups, g), "action": action, "log_loss": float(mean_loss),
                                "empty_log_loss": float(mean_empty), "share_explained": _share(mean_loss, mean_empty),
                                "share_correct": float(np.mean([f["correct"][a] / f["n"][a] for f in folds if f["n"][a] > 0])),
                                "held_out_seeds_with_action": len(some), "steps": int(tables[g, :, :, a].sum()),
                                **{f"share_held_out_seed_{scored.seeds[s]}": _share(action_loss[g, s, a], action_empty[g, s, a])
                                   for s in some}})
    return pd.DataFrame(rows), pd.DataFrame(action_rows), loss


def count_tables(counts, features):
    """distinct_antecedents.csv and steps_per_action.csv (distinct_antecedents, steps_per_action), from the counts"""
    occurs = counts.tables(features).sum(axis=(2, 3)) > 0
    distinct = [{"society": "all", "condition": "all", "distinct_antecedents": int(occurs.any(axis=0).sum())}]
    distinct += [{**_group_columns(counts.groups, g), "distinct_antecedents": int(occurs[g].sum())} for g in range(len(counts.groups))]
    steps = counts.tables([])[:, 0]
    rows = [{**_group_columns(counts.groups, g), "training_seed": seed, "action": action, "steps": int(steps[g, s, a])}
            for g in range(len(counts.groups)) for s, seed in enumerate(counts.seeds) if steps[g, s].any()
            for a, action in enumerate(counts.actions) if steps[g, :, a].any()]
    return pd.DataFrame(distinct), pd.DataFrame(rows)


def log_loss_checks(selections, share_table, steps_table):
    """The four pilot-size checks for the selection by log-loss. Check 1: from some point on, the same subset is chosen and the share
    explained changes by less than STABLE_SHARE, so the largest number of episodes short of them all must agree with them all"""
    def found(names):
        return "; ".join(f"{name}: {', '.join(selections[name]['chosen']) or '(none)'} ({selections[name]['share']:.2%} explained)"
                         for name in names)

    def same(a, b):
        return set(selections[a]["chosen"]) == set(selections[b]["chosen"])
    rows, first = [], [name for name in selections if name.startswith("first_")]
    if first:
        rows.append({"check": "1. stable as episodes are added",
                     "passed": same(first[-1], "all") and abs(selections[first[-1]]["share"] - selections["all"]["share"]) < STABLE_SHARE,
                     "found": found([*first, "all"])})
    if "half_1" in selections and "half_2" in selections:
        rows.append({"check": "2. two halves agree", "passed": same("half_1", "half_2"), "found": found(["half_1", "half_2"])})
    return pd.DataFrame(rows + [_fallback_check(share_table), _action_steps_check(steps_table, "steps_per_scored_action.csv")])


def _refuse_existing(out):
    if os.path.exists(out):
        raise SystemExit(f"{out} exists: choose another --out, or move it aside (outputs are never overwritten)")


def run_log_loss(folder, out=None, environment=None, workers=1, smoothing=scoring.SMOOTHING, max_features=scoring.MAX_FEATURES,
                 stability_episodes=STABILITY_EPISODES, add_features=(), log=print):
    """The whole selection by balanced log-loss (see the module docstring); returns its tables and the artefact. add_features: features
    chosen by hand, added to the search's choice (on each stability subset too, so the pilot-size checks compare the whole antecedent)"""
    folder = os.path.abspath(folder)
    out = os.path.abspath(out or os.path.join(folder, OUT["log_loss"] + "".join(f"_plus_{name}" for name in add_features)))
    _refuse_existing(out)
    timings, started = {}, time.perf_counter()

    def timed(part):
        nonlocal started
        now = time.perf_counter()
        timings[part], started = round(now - started, 1), now
    loaded = load_counts(folder, environment, workers, tuple(sorted(stability_episodes)), log)
    timed("read, fit boundaries and collapse")
    mapping = loaded["schema"].get("scoring_labels", {})
    unknown = sorted(set(add_features) - set(loaded["counts"]["all"].names))
    if unknown:
        raise SystemExit(f"{unknown} aren't candidates: choose from {sorted(loaded['counts']['all'].names)}")
    selections = {}
    for name, *_ in loaded["fits"]:
        log(f"selection on {name}")
        scored = loaded["counts"][name].relabelled(mapping)
        result = scoring.search(scored, smoothing, max_features=max_features, log=log)
        if name == "all" and set(add_features) & set(result["chosen"]):
            raise SystemExit(f"the search chose {', '.join(result['chosen'])}: {', '.join(add_features)} can't be added to it by hand")
        result = scoring.extend(scored, result, add_features, smoothing, log)
        worse = [s for s in result["steps"] if s["how"] == "added by hand" and s["beaten"] < len(result["scores"])]
        if name == "all" and worse:
            raise SystemExit(f"{worse[0]['features'][-1]} lowers the loss for only {worse[0]['beaten']} of {len(result['scores'])} held-out "
                             "training seeds, so it isn't added")
        selections[name] = {**result, "share": _share(np.mean(result["scores"]), np.mean(result["empty"]))}
        timed(f"search on {name}")
    counts, main = loaded["counts"]["all"], selections["all"]
    scored, chosen = counts.relabelled(mapping), main["chosen"]
    share_table, action_table, loss = share_tables(counts, scored, chosen, smoothing)
    distinct, steps_table = count_tables(counts, chosen)
    _, scored_steps = count_tables(scored, chosen)
    checks = log_loss_checks(selections, share_table, scored_steps)
    specs = {spec["name"]: spec for spec in loaded["specs"]["all"]}
    timed("report tables")

    #the chosen antecedent from the raw steps: the same scores, and the behaviour bases, which the counts can't give
    by_group = [[(s["path"], s["training_seed"]) for s in loaded["scans"] if (s["society"], s["condition"]) == group]
                for group in counts.groups]
    raw = _map(score_raw, [(logs, loaded["num_agents"], loaded["observation_size"], [specs[name] for name in chosen], mapping, smoothing)
                           for logs in by_group], workers)
    raw_check = pd.DataFrame([{**_group_columns(counts.groups, g), "held_out_seed": seed, "from_counts": loss[g, counts.seeds.index(seed)],
                               "from_raw_steps": value, "difference": loss[g, counts.seeds.index(seed)] - value}
                              for g, (losses, _) in enumerate(raw) for seed, value in losses.items()])
    if not (raw_check["difference"].abs() <= RAW_TOLERANCE).all():
        raise RuntimeError(f"the collapsed counts' scores differ from the raw steps' by up to {raw_check['difference'].abs().max()}")
    bases = pd.DataFrame([{**_group_columns(counts.groups, g), "agent_episodes": len(sizes), "mean": float(sizes.mean()),
                           "p95": float(np.percentile(sizes, 95)), "max": int(sizes.max()),
                           "share_over_cap": float(np.mean(sizes > BEHAVIOUR_CAP)), "cap": BEHAVIOUR_CAP}
                          for g, (_, sizes) in enumerate(raw)])
    timed("check against the raw steps, and behaviour bases")

    def scores(values):
        return {"log_loss": float(np.mean(values)), "share_explained": _share(np.mean(values), np.mean(main["empty"])),
                **{f"log_loss_held_out_seed_{seed}": float(v) for seed, v in zip(counts.seeds, values)}}
    best = pd.DataFrame([{"size": 0, "how": "empty", "features": "", "accepted": True, "seeds_better_than_size_below": None, "tied_with": "",
                          **scores(main["empty"])}] +
                        [{"size": s["size"], "how": s["how"], "features": ", ".join(s["features"]), "accepted": s["accepted"],
                          "seeds_better_than_size_below": s["beaten"], "tied_with": "; ".join(", ".join(t) for t in s["tied"][1:]),
                          **scores(s["scores"])} for s in main["steps"]])
    trials = pd.DataFrame([{"size": len(features), "features": ", ".join(features), **scores(values)} for features, values in main["trials"]])
    trials = trials.sort_values(["size", "log_loss", "features"], kind="stable")
    stability = pd.DataFrame([{"fit": name, "episodes": f"{first}-{last or loaded['episodes'][-1]}",
                               "chosen": ", ".join(selections[name]["chosen"]), "log_loss": float(np.mean(selections[name]["scores"])),
                               "empty_log_loss": float(np.mean(selections[name]["empty"])), "share_explained": selections[name]["share"]}
                              for name, first, last in loaded["fits"]])
    scale = well_being_scale(loaded["scans"])
    record = {"format": ant.FORMAT, "version": ant.VERSION, "environment": loaded["environment"], "num_agents": loaded["num_agents"],
              "observation_size": loaded["observation_size"], "well_being_boundaries": loaded["well_being"]["all"],
              "features": [specs[name] for name in chosen],
              "fitted": {"on": "the pilot's step logs, every episode", "weighting": "each society x condition equally",
                         "buckets": ant.BUCKETS, "episodes": [loaded["episodes"][0], loaded["episodes"][-1]],
                         "groups": [{"society": s, "condition": c} for s, c in counts.groups]},
              "selection": {"experiment": os.path.relpath(folder, REPO), "scoring": "balanced log-loss", "smoothing": smoothing,
                            "scoring_labels": mapping, "max_exhaustive": scoring.MAX_EXHAUSTIVE, "max_features": max_features,
                            "held_out_seeds": counts.seeds, "empty_log_loss": [float(v) for v in main["empty"]],
                            "log_loss": [float(v) for v in main["scores"]], "share_explained": main["share"],
                            "steps": [{"size": s["size"], "how": s["how"], "features": s["features"], "log_loss": [float(v) for v in s["scores"]],
                                       "accepted": s["accepted"]} for s in main["steps"]],
                            **({"added_by_hand": list(add_features)} if add_features else {}),
                            "distinct_antecedents": int(distinct["distinct_antecedents"].iloc[0])}}
    os.makedirs(out)
    for name, table in {"best_by_size": best, "search_trials": trials, "share_explained": share_table,
                        "share_explained_by_action": action_table, "boundaries": boundaries_table(loaded["specs"]["all"]),
                        "distinct_antecedents": distinct, "pilot_checks": checks, "stability": stability, "steps_per_action": steps_table,
                        "steps_per_scored_action": scored_steps, "raw_check": raw_check, "behaviour_base_sizes": bases,
                        "well_being_scale": scale}.items():
        table.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    ant.write(os.path.join(out, "antecedent.json"), record)
    write_log_loss_summary(out, loaded, main, counts, best, share_table, action_table, distinct, checks, bases, scale, raw_check)
    timed("write")
    timings["total"] = round(sum(timings.values()), 1)
    arguments = {"experiment": folder, "out": out, "environment": loaded["environment"], "workers": workers, "scoring": "log_loss",
                 "smoothing": smoothing, "max_features": max_features, "stability_episodes": list(stability_episodes),
                 "add_features": list(add_features)}
    with open(os.path.join(out, "provenance.json"), "w") as file:
        json.dump({**provenance(folder, out, arguments, loaded["paths"]), "seconds": timings}, file, indent=2)
        file.write("\n")
    log(f"chosen: {', '.join(chosen) or '(none)'}; {main['share']:.2%} of uncertainty explained; {timings['total']:.0f} s; written to {out}")
    return {"out": out, "chosen": chosen, "selections": selections, "share_table": share_table, "action_table": action_table,
            "checks": checks, "best": best, "record": record, "bases": bases, "raw_check": raw_check, "seconds": timings}


def _pooled_shares(table, by):
    """Rows of by with the share explained over their society x condition pairs (each pair's loss counting equally) and mean accuracy"""
    for key, rows in table.groupby(by, sort=True):
        accuracy = rows["balanced_accuracy" if "balanced_accuracy" in rows else "share_correct"].mean()
        yield key, _share(rows["log_loss"].mean(), rows["empty_log_loss"].mean()), accuracy, rows


def write_log_loss_summary(out, loaded, main, counts, best, share_table, action_table, distinct, checks, bases, scale, raw_check):
    seeds = counts.seeds
    lines = [f"# Antecedent selection by balanced log-loss: {loaded['environment']}", "",
             f"{len(loaded['paths'])} step logs; {len(counts.groups)} society x condition pairs; {int(counts.steps.sum()):,} agent-steps "
             f"collapsed into {len(counts.steps):,} cells; episodes {loaded['episodes'][0]}-{loaded['episodes'][-1]}; "
             f"{len(counts.names)} candidates, {len(main['trials']) - 1} antecedents scored beside the empty one. The score is balanced "
             "log-loss (lower is better), one per held-out training seed, each the mean over society x condition pairs; share explained is 1 "
             "- loss / the empty antecedent's loss (docs/norms_analysis.md, Step 1C-D).", "",
             "## Best antecedent of each size", "",
             "Accepted only if better than the best of the size below for every held-out training seed, up to the first size that isn't.", "",
             "| size | features | accepted | seeds better | loss | share explained | " + " | ".join(f"seed {s}" for s in seeds) + " |",
             "|---" * (6 + len(seeds)) + "|"]
    for row in best.to_dict("records"):
        better = "" if row["how"] == "empty" else f"{int(row['seeds_better_than_size_below'])}/{len(seeds)}"
        lines.append(f"| {row['size']} | {row['features'] or '(none)'} | {'yes' if row['accepted'] else 'no'} | {better} | "
                     f"{row['log_loss']:.4f} | {row['share_explained']:.2%} | " +
                     " | ".join(f"{row[f'log_loss_held_out_seed_{s}']:.4f}" for s in seeds) + " |")
    by_hand = [s["features"][-1] for s in main["steps"] if s["how"] == "added by hand"]
    if by_hand:
        lines += ["", f"**Added by hand, not chosen by the search:** {', '.join(by_hand)} (the last row{'s' if len(by_hand) > 1 else ''}; "
                  "seeds better is against the features before it). Why: docs/norms_analysis.md, The third feature."]
    lines += ["", f"**Chosen:** {', '.join(main['chosen']) or '(none)'}; {main['share']:.2%} of uncertainty explained; "
              f"{distinct['distinct_antecedents'].iloc[0]} distinct antecedents.", "", "## By society", "",
              "Balanced accuracy is the most common action's, under the scoring labels; \"norm labels\" is under the norms' own, as the first "
              "selection reported it.", "",
              "| society | share explained | balanced accuracy | norm labels |", "|---|---|---|---|"]
    lines += [f"| {society} | {share:.2%} | {accuracy:.4f} | {rows['balanced_accuracy_norm_labels'].mean():.4f} |"
              for society, share, accuracy, rows in _pooled_shares(share_table, "society")]
    lines += ["", "## By action", "", "| society | action | share explained | share predicted correctly | steps |", "|---|---|---|---|---|"]
    lines += [f"| {society} | {action} | {share:.2%} | {correct:.4f} | {rows['steps'].sum():,} |"
              for (society, action), share, correct, rows in _pooled_shares(action_table, ["society", "action"])]
    lines += ["", "## By society and condition", "", "| society | condition | share explained | per held-out seed | balanced accuracy | "
              "norm labels | fallback |", "|---|---|---|---|---|---|---|"]
    for row in share_table.to_dict("records"):
        values = [row.get(f"share_held_out_seed_{s}", float("nan")) for s in seeds]
        lines.append(f"| {row['society']} | {row['condition']} | {row['share_explained']:.2%} | " +
                     ", ".join(f"{v:.1%}" for v in values if not np.isnan(v)) +
                     f" | {row['balanced_accuracy']:.4f} | {row['balanced_accuracy_norm_labels']:.4f} | {row['fallback_share']:.2%} |")
    lines += ["", "Per action and condition: share_explained_by_action.csv.", "", "## Pilot-size checks", "", "| check | passed | found |",
              "|---|---|---|"]
    lines += [f"| {r.check} | {'yes' if r.passed else 'no'} | {r.found} |" for r in checks.itertuples()]
    lines += ["", "## Behaviour base sizes under the chosen antecedent", "",
              f"Largest in any agent-episode: {int(bases['max'].max())} (cap {BEHAVIOUR_CAP}); mean {bases['mean'].min():.1f} to "
              f"{bases['mean'].max():.1f} by society x condition; share of agent-episodes over the cap: {bases['share_over_cap'].max():.2%} "
              "at most.", "", "## Checks on the data", "",
              f"- The chosen antecedent's scores from the collapsed counts and from the raw steps differ by at most "
              f"{raw_check['difference'].abs().max():.1e} (raw_check.csv).",
              "- The observation's well-being against the ethics vector's (well_being_scale.csv): " +
              "; ".join(f"{which}: {', '.join(sorted(set(scale.loc[scale['well_being'] == which, 'verdict'])))}"
                        for which in sorted(set(scale["well_being"]))) + ".", ""]
    with open(os.path.join(out, "summary.md"), "w") as file:
        file.write("\n".join(lines))


# ── the first selection, by accuracy ──────────────────────────────

def run_accuracy(folder, out=None, environment=None, workers=1, min_gain=MIN_GAIN, max_features=MAX_FEATURES,
                 stability_episodes=STABILITY_EPISODES, log=print):
    """The whole first selection, by balanced accuracy (see the module docstring); returns its tables and the artefact"""
    folder = os.path.abspath(folder)
    out = os.path.abspath(out or os.path.join(folder, OUT["accuracy"]))
    _refuse_existing(out)
    loaded = load(folder, environment, workers, stability_episodes, log)
    selections = {}
    for fit in loaded["fits"]:
        log(f"selection on {fit[0]}")
        chosen, steps, trials, baseline = choose_features(loaded["data"][fit[0]], min_gain, max_features, log)
        selections[fit[0]] = {"chosen": chosen, "steps": steps, "trials": trials, "baseline": baseline,
                              "fidelity": steps[-1][1] if steps else baseline}
    data, main = loaded["data"]["all"], selections["all"]
    chosen = main["chosen"]
    score, fidelity_table, action_table = fidelity_tables(data, chosen)
    steps_table = steps_per_action(data)
    checks = pilot_checks(selections, fidelity_table, steps_table)
    os.makedirs(out)
    selection = pd.DataFrame([{"round": i + 1, "feature": name, "fidelity": value, "gain": gain}
                              for i, (name, value, gain) in enumerate(main["steps"])], columns=["round", "feature", "fidelity", "gain"])
    selection.to_csv(os.path.join(out, "selection.csv"), index=False)
    pd.DataFrame(main["trials"]).to_csv(os.path.join(out, "selection_trials.csv"), index=False)
    fidelity_table.to_csv(os.path.join(out, "fidelity.csv"), index=False)
    action_table.to_csv(os.path.join(out, "fidelity_by_action.csv"), index=False)
    boundaries_table(loaded["specs"]["all"]).to_csv(os.path.join(out, "boundaries.csv"), index=False)
    distinct = distinct_antecedents(data, chosen)
    distinct.to_csv(os.path.join(out, "distinct_antecedents.csv"), index=False)
    checks.to_csv(os.path.join(out, "pilot_checks.csv"), index=False)
    pd.DataFrame([{"fit": name, "episodes": "-".join(str(e) for e in (fit[1], fit[2] or loaded["episodes"][-1])),
                   "chosen": ", ".join(selections[name]["chosen"]), "fidelity": selections[name]["fidelity"],
                   "baseline_fidelity": selections[name]["baseline"]}
                  for fit in loaded["fits"] for name in [fit[0]]]).to_csv(os.path.join(out, "stability.csv"), index=False)
    steps_table.to_csv(os.path.join(out, "steps_per_action.csv"), index=False)
    bases = behaviour_base_sizes(data, chosen)
    bases.to_csv(os.path.join(out, "behaviour_base_sizes.csv"), index=False)
    scale = well_being_scale(loaded["scans"])
    scale.to_csv(os.path.join(out, "well_being_scale.csv"), index=False)
    specs = {spec["name"]: spec for spec in loaded["specs"]["all"]}
    record = {"format": ant.FORMAT, "version": ant.VERSION, "environment": loaded["environment"], "num_agents": loaded["num_agents"],
              "observation_size": loaded["observation_size"], "well_being_boundaries": loaded["well_being"]["all"],
              "features": [specs[name] for name in chosen],
              "fitted": {"on": "the pilot's step logs, every episode", "weighting": "each society x condition equally",
                         "buckets": ant.BUCKETS,
                         "episodes": [loaded["episodes"][0], loaded["episodes"][-1]],
                         "groups": [{"society": s, "condition": c} for s, c in data.groups]},
              "selection": {"experiment": os.path.relpath(folder, REPO), "min_gain": min_gain, "max_features": max_features,
                            "baseline_fidelity": main["baseline"], "fidelity": score,
                            "steps": [{"feature": name, "fidelity": value, "gain": gain} for name, value, gain in main["steps"]],
                            "distinct_antecedents": int(distinct["distinct_antecedents"].iloc[0])}}
    ant.write(os.path.join(out, "antecedent.json"), record)
    write_summary(out, loaded, main, score, fidelity_table, action_table, distinct, checks, selections, bases, scale)
    arguments = {"experiment": folder, "out": out, "environment": loaded["environment"], "workers": workers, "min_gain": min_gain,
                 "max_features": max_features, "stability_episodes": list(stability_episodes)}
    with open(os.path.join(out, "provenance.json"), "w") as file:
        json.dump(provenance(folder, out, arguments, loaded["paths"]), file, indent=2)
        file.write("\n")
    log(f"chosen: {', '.join(chosen) or '(none)'}; fidelity {score:.4f}; written to {out}")
    return {"out": out, "chosen": chosen, "fidelity": score, "selections": selections, "fidelity_table": fidelity_table,
            "action_table": action_table, "checks": checks, "scale": scale, "record": record, "bases": bases}


def refit(folder, artefact, buckets, out=None, workers=1, log=print):
    """
    The bucket-boundary sensitivity check's antecedent (docs/norms_analysis.md, Sensitivity checks): the features artefact chose, in its
    order, with their boundaries fitted again on the same pilot logs into buckets quantiles (4: quartiles) instead of tertiles, by the
    same rule and weighting (fit_specs). The features are not chosen again, so the check changes only the boundaries. Writes, into out
    (default the artefact's folder with _<buckets>_buckets after its name, which must not exist):
        antecedent.json   the refitted antecedent, for the alternative's norms config
        boundaries.csv    each chosen feature's boundaries and labels, the main artefact's and the refit's
        summary.md, provenance.json
    """
    folder = os.path.abspath(folder)
    out = os.path.abspath(out or f"{os.path.dirname(os.path.abspath(artefact))}_{buckets}_buckets")
    _refuse_existing(out)
    with open(artefact) as file:
        main = json.load(file)
    ant.check(main)
    paths = find_logs(folder)
    if not paths:
        raise SystemExit(f"no step logs ({FILE_PREFIX}*{FILE_SUFFIX}) under {folder}: refit on the pilot the artefact was chosen on")
    layouts = {log_layout(path) for path in paths}
    if layouts != {(main["num_agents"], main["observation_size"])}:
        raise SystemExit(f"the step logs' agents and observation sizes {sorted(layouts)} aren't the artefact's "
                         f"({main['num_agents']}, {main['observation_size']})")
    environment = main["environment"]
    schema = environment_schema(environment, main["num_agents"], main["observation_size"])
    log(f"{len(paths)} step logs, {environment}: refitting {', '.join(s['name'] for s in main['features']) or '(no features)'} into "
        f"{buckets} buckets")
    #one block holding every episode: the main fit's episodes
    scans = _map(scan, [(path, environment, main["num_agents"], main["observation_size"], []) for path in paths], workers)
    episodes = sorted({e for s in scans for e in s["episodes"]})
    if main.get("fitted", {}).get("episodes") not in (None, [episodes[0], episodes[-1]]):
        raise SystemExit(f"the logs' episodes {episodes[0]}-{episodes[-1]} aren't those the artefact was fitted on "
                         f"({main['fitted']['episodes']})")
    specs, well_being = fit_specs(scans, schema, main["num_agents"], [0], buckets)
    by_name = {spec["name"]: spec for spec in specs}
    missing = [s["name"] for s in main["features"] if s["name"] not in by_name]
    if missing:
        raise SystemExit(f"the artefact's features {missing} aren't candidates of {environment}'s schema")
    record = {**main, "well_being_boundaries": well_being, "features": [by_name[s["name"]] for s in main["features"]],
              "fitted": {**main.get("fitted", {}), "buckets": buckets},
              "selection": {**main.get("selection", {}), "refitted_from": os.path.relpath(os.path.abspath(artefact), REPO),
                            "refitted_from_sha256": _sha256(artefact),
                            "note": f"the features {os.path.basename(artefact)} chose, in its order, refitted into {buckets} buckets; "
                                    "not chosen again, so the selection's scores are the main artefact's"}}
    os.makedirs(out)
    ant.write(os.path.join(out, "antecedent.json"), record)
    rows = []
    for old, new in zip(main["features"], record["features"]):
        rows.append({"feature": old["name"], "kind": old["kind"] + (f" ({old['reduce']})" if old.get("reduce") else ""),
                     "main_boundaries": json.dumps(old.get("boundaries", [])), "refit_boundaries": json.dumps(new.get("boundaries", [])),
                     "main_labels": json.dumps(old["vocabulary"]), "refit_labels": json.dumps(new["vocabulary"])})
    rows.append({"feature": "(well-being, shared)", "kind": "boundaries", "main_boundaries": json.dumps(main["well_being_boundaries"]),
                 "refit_boundaries": json.dumps(well_being), "main_labels": "", "refit_labels": ""})
    table = pd.DataFrame(rows, columns=["feature", "kind", "main_boundaries", "refit_boundaries", "main_labels", "refit_labels"])
    table.to_csv(os.path.join(out, "boundaries.csv"), index=False)
    lines = [f"# Antecedent refitted into {buckets} buckets: {environment}", "",
             f"The features of `{record['selection']['refitted_from']}` (SHA-256 {record['selection']['refitted_from_sha256'][:12]}...), "
             f"in its order, with boundaries fitted again on the same {len(paths)} step logs (episodes {episodes[0]}-{episodes[-1]}), each "
             f"society x condition weighted equally, into {buckets} quantiles (docs/norms_analysis.md, Sensitivity checks). The features "
             "are not chosen again.", "", "| feature | main boundaries | refit boundaries |", "|---|---|---|"]
    lines += [f"| {r.feature} | {r.main_boundaries} | {r.refit_boundaries} |" for r in table.itertuples()]
    lines += ["", "Labels: boundaries.csv. Use antecedent.json, with its SHA-256, in the quartiles alternative's norms config.", ""]
    with open(os.path.join(out, "summary.md"), "w") as file:
        file.write("\n".join(lines))
    arguments = {"experiment": folder, "out": out, "refit": os.path.abspath(artefact), "buckets": buckets, "workers": workers}
    with open(os.path.join(out, "provenance.json"), "w") as file:
        json.dump(provenance(folder, out, arguments, paths), file, indent=2)
        file.write("\n")
    log(f"refitted into {buckets} buckets: {os.path.join(out, 'antecedent.json')} (SHA-256 {_sha256(os.path.join(out, 'antecedent.json'))})")
    return {"out": out, "record": record, "boundaries": table}


def write_summary(out, loaded, main, score, fidelity_table, action_table, distinct, checks, selections, bases, scale):
    data = loaded["data"]["all"]
    lines = [f"# Antecedent selection: {loaded['environment']}", "",
             f"{len(loaded['paths'])} step logs; {len(data.groups)} society x condition pairs; {len(data.action):,} agent-steps; episodes "
             f"{loaded['episodes'][0]}-{loaded['episodes'][-1]}. Fidelity is balanced accuracy, holding out each training seed in turn, "
             "averaged over held-out seeds and then over society x condition pairs (docs/norms_analysis.md, Step 1C).", "",
             "## Chosen features", "", f"Baseline (no features): {main['baseline']:.4f}.", "",
             "| round | feature | fidelity | gain |", "|---|---|---|---|"]
    lines += [f"| {i + 1} | {name} | {value:.4f} | {gain:+.4f} |" for i, (name, value, gain) in enumerate(main["steps"])]
    lines += ["", f"Final fidelity {score:.4f}; {distinct['distinct_antecedents'].iloc[0]} distinct antecedents.", "",
              "## Fidelity by society and condition", "", "| society | condition | fidelity | fallback |", "|---|---|---|---|"]
    lines += [f"| {r.society} | {r.condition} | {r.fidelity:.4f} | {r.fallback_share:.2%} |" for r in fidelity_table.itertuples()]
    lines += ["", "Per action: fidelity_by_action.csv.", "", "## Pilot-size checks", "", "| check | passed | found |", "|---|---|---|"]
    lines += [f"| {r.check} | {'yes' if r.passed else 'no'} | {r.found} |" for r in checks.itertuples()]
    lines += ["", "## Behaviour base sizes under the chosen antecedent", "",
              f"Largest in any agent-episode: {int(bases['max'].max())} (cap {BEHAVIOUR_CAP}); share of agent-episodes over the cap: "
              f"{bases['share_over_cap'].max():.2%} at most.", "", "## Well-being scale", "",
              "The observation's well-being against the ethics vector's (well_being_scale.csv): " +
              "; ".join(f"{which}: {', '.join(sorted(set(scale.loc[scale['well_being'] == which, 'verdict'])))}"
                        for which in sorted(set(scale["well_being"]))) + ".", ""]
    with open(os.path.join(out, "summary.md"), "w") as file:
        file.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment_folder", help="The pilot's experiment folder, e.g. runs/harvest/harvest_norms_pilot")
    parser.add_argument("--out", default=None, help=f"Where to write (default <experiment>/{OUT['log_loss']}, or with --scoring accuracy "
                                                    f"<experiment>/{OUT['accuracy']}); must not exist")
    parser.add_argument("--scoring", choices=sorted(OUT), default="log_loss",
                        help="log_loss: balanced log-loss and the exhaustive search (default); accuracy: the first selection, reproduced")
    parser.add_argument("--add-feature", action="append", default=[], metavar="FEATURE",
                        help="log_loss: add this candidate, chosen by hand, to the features the search chose (repeat for several)")
    parser.add_argument("--smoothing", type=float, default=scoring.SMOOTHING, help="log_loss: added to every action's count in a table")
    parser.add_argument("--environment", choices=sorted(SCHEMAS), default=None, help="Default: from the runs' run.json")
    parser.add_argument("--workers", type=int, default=1, help="Logs read at once (processes)")
    parser.add_argument("--min-gain", type=float, default=MIN_GAIN, help="accuracy: stop when the best addition raises fidelity by less "
                                                                              "(fraction)")
    parser.add_argument("--max-features", type=int, default=MAX_FEATURES)
    parser.add_argument("--stability-episodes", type=int, nargs="+", default=list(STABILITY_EPISODES),
                        help="The first-k episode subsets of the stability check; the halves split at half the largest")
    parser.add_argument("--refit", default=None, metavar="ANTECEDENT_JSON",
                        help="Don't choose features: refit this artefact's features into --buckets quantiles on the same logs (the "
                             "bucket-boundary sensitivity check); default out: the artefact's folder with _<buckets>_buckets after its name")
    parser.add_argument("--buckets", type=int, choices=[3, 4], default=4, help="With --refit: 4 for quartiles")
    args = parser.parse_args()
    if args.add_feature and (args.refit or args.scoring == "accuracy"):
        parser.error("--add-feature adds to the log-loss search's choice: not with --refit or --scoring accuracy")
    if args.refit:
        refit(args.experiment_folder, args.refit, args.buckets, args.out, args.workers)
        return
    common = {"out": args.out, "environment": args.environment, "workers": args.workers, "max_features": args.max_features,
              "stability_episodes": tuple(args.stability_episodes)}
    if args.scoring == "accuracy":
        run_accuracy(args.experiment_folder, min_gain=args.min_gain, **common)
    else:
        run_log_loss(args.experiment_folder, smoothing=args.smoothing, add_features=tuple(args.add_feature), **common)


if __name__ == "__main__":
    main()

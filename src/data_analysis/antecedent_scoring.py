"""
Scoring and searching for the rule-based norms' antecedent (docs/norms_analysis.md, Step 1C and 1D), used by the selection
(src/data_analysis/antecedent_selection.py, which reads the logs and writes the results). The same for every environment.

The logs are collapsed once into Counts: how many steps have each combination of (society x condition, training seed, every candidate's
label, action). A subset of candidates' tables are then sums over the candidates it leaves out, so no subset regroups the raw steps.

    log_loss      each held-out training seed's balanced log-loss, per society x condition and per action
    search        every subset of 1, 2 and 3 candidates, then one feature at a time, stepping up only while every held-out seed agrees
    reference_log_loss  the same score from raw steps and strings, which the tests and the selection check log_loss against
"""
import itertools

import numpy as np
import pandas as pd

SMOOTHING = 0.5
MAX_EXHAUSTIVE = 3
MAX_FEATURES = 6
#two scores this close are equal: candidates that split the steps alike give sums that differ only in rounding, which must not decide a
#tie or pass for an improvement
TOLERANCE = 1e-10
#the largest table built directly; a larger one is indexed by the combinations that occur
MAX_CELLS = 20_000_000


# ── counts ────────────────────────────────────────────────────────

def mixed_key(codes, radix, limit=2 ** 62):
    """(one integer per row, unique per combination of codes; the number of values it can take). codes: rows x features; renumbered by
    the combinations that occur whenever the next feature would pass limit"""
    key, size = np.zeros(len(codes), dtype=np.int64), 1
    for column, k in enumerate(radix):
        k = int(k)
        if size > limit // k:
            distinct, key = np.unique(key, return_inverse=True)
            size = len(distinct)
        key = key * k + codes[:, column]
        size *= k
    return key, size


def collapse(codes, radix, action, n_actions):
    """Steps to cells: the distinct (codes, action) combinations and how many steps have each. Returns (codes, action, steps)"""
    key, _ = mixed_key(np.column_stack([codes, action]).astype(np.int64), [*radix, n_actions])
    _, first, steps = np.unique(key, return_index=True, return_counts=True)
    return codes[first], action[first], steps


class Counts:
    """
    Collapsed steps, one row per cell: codes (cells x candidates, a label's position in its candidate's vocabulary), action (index into
    actions, alphabetical), group (index into groups, sorted (society, condition)), seed (index into seeds, sorted) and steps. names and
    radix give each candidate and its number of labels
    """
    def __init__(self, names, radix, codes, action, actions, group, groups, seed, seeds, steps):
        self.names, self.radix = list(names), [int(k) for k in radix]
        self.codes, self.action, self.group, self.seed = codes, action, group, seed
        self.actions, self.groups, self.seeds, self.steps = list(actions), list(groups), list(seeds), steps

    def relabelled(self, mapping):
        """The same counts with actions renamed (e.g. a throw at a dead agent scored as a throw)"""
        new = [mapping.get(a, a) for a in self.actions]
        actions = sorted(set(new))
        action = np.array([actions.index(a) for a in new], dtype=np.int64)[self.action]
        return Counts(self.names, self.radix, self.codes, action, actions, self.group, self.groups, self.seed, self.seeds, self.steps)

    def tables(self, features):
        """Steps of each action in each situation the features describe: (groups x situations x seeds x actions)"""
        columns = [self.names.index(name) for name in features]
        key, size = mixed_key(self.codes[:, columns].astype(np.int64), [self.radix[c] for c in columns])
        rest = len(self.groups) * len(self.seeds) * len(self.actions)
        if size * rest > MAX_CELLS:
            distinct, key = np.unique(key, return_inverse=True)
            size = len(distinct)
        index = ((self.group * size + key) * len(self.seeds) + self.seed) * len(self.actions) + self.action
        table = np.bincount(index, weights=self.steps, minlength=size * rest)
        return table.reshape(len(self.groups), size, len(self.seeds), len(self.actions))


# ── the score (Step 1C) ───────────────────────────────────────────

def log_loss(tables, smoothing=SMOOTHING):
    """
    Balanced log-loss, holding out each training seed in turn. Per society x condition and held-out seed, the prediction table is the other
    seeds' counts, plus smoothing on every action the society x condition takes, each row divided by its total; a situation the other seeds
    never met gets their overall mix (smoothed alike). An action's loss is the mean of -ln p over the held-out steps that took it; the
    balanced loss is the mean over the actions the held-out seed took.
        tables -- Counts.tables
    Returns (balanced loss: groups x seeds, loss per action: groups x seeds x actions); NaN where a seed has no such steps
    """
    total = tables.sum(axis=2, keepdims=True)
    train = total - tables
    taken = total.sum(axis=1, keepdims=True) > 0
    held_out = tables.sum(axis=1)
    if np.any((held_out.sum(axis=-1) > 0) & (train.sum(axis=(1, 3)) == 0)):
        raise ValueError("leave-one-training-seed-out needs at least two training seeds in every society and condition")
    with np.errstate(divide="ignore", invalid="ignore"):
        rows = np.where(taken, train + smoothing, 0)
        rows = rows / rows.sum(axis=-1, keepdims=True)
        overall = np.where(taken, train.sum(axis=1, keepdims=True) + smoothing, 0)
        overall = overall / overall.sum(axis=-1, keepdims=True)
        p = np.where(train.sum(axis=-1, keepdims=True) > 0, rows, overall)
        loss = np.where(tables > 0, tables * -np.log(p), 0).sum(axis=1) / held_out
    return _mean(loss, axis=-1), loss


def _mean(values, axis):
    """The mean over the entries that aren't NaN; NaN where all are"""
    some = ~np.isnan(values)
    with np.errstate(invalid="ignore"):
        return np.where(some, values, 0).sum(axis=axis) / some.sum(axis=axis)


def fidelity(counts, features, smoothing=SMOOTHING):
    """The antecedent's score: one per held-out training seed (in counts.seeds' order), each the mean over society x condition pairs"""
    return _mean(log_loss(counts.tables(features), smoothing)[0], axis=0)


def reference_log_loss(train, test, smoothing=SMOOTHING):
    """
    Balanced log-loss from raw steps (docs/norms_analysis.md's balanced_log_loss): train and test have one row per agent-step, with
    columns antecedent (a string) and action
    """
    actions = sorted(set(train["action"]) | set(test["action"]))
    counts = train.groupby(["antecedent", "action"]).size().unstack(fill_value=0).reindex(columns=actions, fill_value=0) + smoothing
    probabilities = counts.div(counts.sum(axis=1), axis=0)
    overall = train["action"].value_counts().reindex(actions, fill_value=0) + smoothing
    overall = overall / overall.sum()
    row = probabilities.index.get_indexer(test["antecedent"])
    column = pd.Index(actions).get_indexer(test["action"])
    with np.errstate(divide="ignore"):
        loss = -np.log(np.where(row >= 0, probabilities.to_numpy()[row, column], overall.to_numpy()[column]))
    return float(pd.Series(loss).groupby(column).mean().mean())


# ── the search (Step 1D) ──────────────────────────────────────────

def beats(new, old):
    """new is a lower loss than old for every held-out training seed"""
    return bool(np.all(np.asarray(new) < np.asarray(old) - TOLERANCE))


def _best(trials):
    """The lowest mean loss, ties to the first in order; and every trial that ties with it"""
    means = {features: float(np.mean(scores)) for features, scores in trials.items()}
    lowest = min(means.values())
    tied = [features for features in sorted(trials) if means[features] <= lowest + TOLERANCE]
    return tied[0], tied


def search(counts, smoothing=SMOOTHING, max_exhaustive=MAX_EXHAUSTIVE, max_features=MAX_FEATURES, log=None):
    """
    Every subset of 1 to max_exhaustive candidates is scored. The best of each size (lowest mean over held-out seeds; ties to the first by
    name) is accepted if it beats the best of the size below for every held-out seed, up to the first size that isn't. If the largest
    is accepted, candidates are added one at a time under the same rule, up to max_features. Returns a dict:
        chosen   -- the features: a subset's by name, then those added, in order
        scores   -- the chosen antecedent's loss per held-out seed; empty: the empty antecedent's
        steps    -- the best of each size, in order: size, how (exhaustive or added one at a time), features, scores, beaten (seeds for
                    which it beats the size below), accepted, tied (the subsets with the same mean, itself first). Sizes up to
                    max_exhaustive are reported after the search stops too, but never accepted
        trials   -- [(features, scores)], every antecedent scored
    """
    empty = fidelity(counts, [], smoothing)
    chosen, scores, trials, steps = (), empty, [((), empty)], []
    previous, going = empty, True

    def step(size, how, results):
        nonlocal chosen, scores, previous, going
        trials.extend(results.items())
        best, tied = _best(results)
        accepted = going and beats(results[best], previous)
        steps.append({"size": size, "how": how, "features": list(best), "scores": results[best],
                      "beaten": int(np.sum(results[best] < previous - TOLERANCE)), "accepted": accepted, "tied": [list(t) for t in tied]})
        if log:
            log(f"  best of {size}: {', '.join(best)} {np.mean(results[best]):.4f} (better for {steps[-1]['beaten']} of {len(previous)} "
                f"seeds; {'accepted' if accepted else 'not accepted'})")
        previous, going = results[best], accepted
        if accepted:
            chosen, scores = best, results[best]

    names = sorted(counts.names)
    for size in range(1, min(max_exhaustive, max_features, len(names)) + 1):
        step(size, "exhaustive", {subset: fidelity(counts, subset, smoothing) for subset in itertools.combinations(names, size)})
    while going and len(chosen) < min(max_features, len(names)):
        step(len(chosen) + 1, "added one at a time",
             {(*chosen, name): fidelity(counts, (*chosen, name), smoothing) for name in names if name not in chosen})
    return {"chosen": list(chosen), "scores": scores, "empty": empty, "steps": steps, "trials": trials}


def extend(counts, result, names, smoothing=SMOOTHING, log=None):
    """
    A search's result with names added to its chosen features, in order: features chosen by hand, not by the search (docs/norms_analysis.md,
    The third feature). Each is a step of its own (how: "added by hand"; beaten: the held-out seeds for which it beats the features before
    it), so nothing reads it as the search's. A feature the search chose already is left where it is
    """
    chosen, scores, steps = list(result["chosen"]), result["scores"], list(result["steps"])
    for name in names:
        if name in chosen:
            continue
        chosen = chosen + [name]
        new = fidelity(counts, chosen, smoothing)
        steps.append({"size": len(chosen), "how": "added by hand", "features": chosen, "scores": new,
                      "beaten": int(np.sum(new < scores - TOLERANCE)), "accepted": True, "tied": [chosen]})
        if log:
            log(f"  added by hand: {', '.join(chosen)} {np.mean(new):.4f} (better for {steps[-1]['beaten']} of {len(new)} seeds)")
        scores = new
    return {**result, "chosen": chosen, "scores": scores, "steps": steps}

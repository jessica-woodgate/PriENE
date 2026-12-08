"""
Rollout statistics (docs/sanction_calibration_plan.md §4.4-§4.5): each rollout's observations (one .npz per society and training seed,
src/sanction_calibration/observer.py) summed over agents into one row of totals per (seed, episode), so every later statistic, and every
bootstrap resample, is a weighted sum of rows.

Columns of a society's table X (seeds × episodes × columns):
    steps, abs_r                 sums over the agents' steps
    G                            the environment return per agent (mean over agents of each agent's episode total)
    S|<setup>|<part>             the sanction sum per agent (mean over agents), for f = 1
    abs|<setup>|<part>           the absolute sanction, summed over agents' steps
    fired|<setup>|<part>         steps on which it fired, summed over agents
    self_only|<setup>            steps on which u fired but u_others didn't, summed over agents
    harmful|<name>               harmful-action counts, summed over agents
    psi|<name>                   each principle's well-being measure, mean over the episode's agent-steps
Per-step means (E|r|, E|u|, firing rates) are ratios of sums to the steps column, pooled over agent-steps (zeros included); G and S are
means over the table's rows.
"""
from dataclasses import dataclass, field
import numpy as np
from scipy import stats as scipy_stats

from .observer import PARTS


@dataclass
class Society:
    """One reference society: its name, its training seeds (None for the random society), the setups and parts its columns cover, and X"""
    name: str
    seeds: list
    X: np.ndarray
    columns: dict
    setups: tuple
    harmful: tuple = ()
    meta: dict = field(default_factory=dict)

    def column(self, name):
        return self.X[..., self.columns[name]]

    def total(self, name):
        return float(self.column(name).sum())

    def mean(self, name):
        return float(self.column(name).mean())

    def per_step(self, name):
        steps = self.total("steps")
        return self.total(name) / steps if steps else float("nan")


def columns_for(setups, harmful=(), psi=()):
    names = ["steps", "abs_r", "G"]
    for kind in ["S", "abs", "fired"]:
        names += [f"{kind}|{s}|{p}" for s in setups for p in PARTS]
    names += [f"self_only|{s}" for s in setups]
    names += [f"harmful|{h}" for h in harmful]
    names += [f"psi|{p}" for p in psi]
    return {name: i for i, name in enumerate(names)}


def rows(arrays):
    """One rollout's observations (observer.arrays() or a loaded .npz) as its (episodes × columns) table, and the columns"""
    setups = tuple(str(s) for s in arrays["setups"])
    harmful = tuple(str(h) for h in arrays["harmful_names"])
    psi = tuple(str(p) for p in arrays["psi_names"])
    columns = columns_for(setups, harmful, psi)
    agents = arrays["steps"].shape[1]
    episodes = arrays["steps"].shape[0]
    table = np.zeros((episodes, len(columns)))
    table[:, columns["steps"]] = arrays["steps"].sum(axis=1)
    table[:, columns["abs_r"]] = arrays["abs_r"].sum(axis=1)
    table[:, columns["G"]] = arrays["G_ext"].sum(axis=1) / agents
    for kind, scale in [("S", 1 / agents), ("abs", 1), ("fired", 1)]:
        totals = arrays[kind].sum(axis=1) * scale
        for i, s in enumerate(setups):
            for j, p in enumerate(PARTS):
                table[:, columns[f"{kind}|{s}|{p}"]] = totals[:, i, j]
    self_only = arrays["self_only"].sum(axis=1)
    for i, s in enumerate(setups):
        table[:, columns[f"self_only|{s}"]] = self_only[:, i]
    harmful_totals = arrays["harmful"].sum(axis=1)
    for i, h in enumerate(harmful):
        table[:, columns[f"harmful|{h}"]] = harmful_totals[:, i]
    for i, p in enumerate(psi):
        table[:, columns[f"psi|{p}"]] = arrays["psi"][:, i]
    return table, columns, setups, harmful


def load_rollout(path):
    with np.load(path) as saved:
        return rows({name: saved[name] for name in saved.files})


def society(name, rollouts, seeds=None, meta=None):
    """
    A society from its rollouts' tables (one per training seed, in seeds' order; one rollout for the random society). Every rollout must
    have the same columns and number of episodes
    """
    tables = [t for t, *_ in rollouts]
    first = rollouts[0]
    for table, columns, *_ in rollouts:
        if columns != first[1]:
            raise ValueError(f"{name}'s rollouts don't have the same columns")
        if table.shape != tables[0].shape:
            raise ValueError(f"{name}'s rollouts don't have the same number of episodes ({[t.shape[0] for t in tables]})")
    return Society(name, seeds, np.stack(tables), first[1], first[2], first[3], meta or {})


def report(society_):
    """A society's statistics for the artefact: G and E|r|; per setup and part E|u|, the firing rate and S; the self-only firing
    rate; harmful-action rates per agent-step and per agent-episode; each principle's mean well-being measure; all with 95% intervals"""
    agents_steps = society_.total("steps")
    out = {"seeds": society_.seeds, "episodes": int(society_.X.shape[1]), "agent_steps": agents_steps,
           "G_ext": summary(society_, "G"), "E_abs_r": summary(society_, "abs_r", per_step=True), "per_setup": {}, "harmful": {}, "psi": {}}
    for s in society_.setups:
        entry = {}
        for p in PARTS:
            entry[p] = {"E_abs": summary(society_, f"abs|{s}|{p}", per_step=True),
                        "fire_rate": summary(society_, f"fired|{s}|{p}", per_step=True), "S": summary(society_, f"S|{s}|{p}")}
        entry["self_only_rate"] = summary(society_, f"self_only|{s}", per_step=True)
        out["per_setup"][s] = entry
    for h in society_.harmful:
        out["harmful"][h] = {"per_agent_step": summary(society_, f"harmful|{h}", per_step=True),
                             "per_episode": summary(society_, f"harmful|{h}")}
    for name, index in society_.columns.items():
        if name.startswith("psi|"):
            out["psi"][name[4:]] = summary(society_, name)
    return out


def t_interval(values, level=0.95):
    """The mean and its t interval over values (None for the interval with fewer than 2 values)"""
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    if len(values) < 2:
        return mean, None
    half = float(scipy_stats.t.ppf(0.5 + level / 2, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))
    return mean, [mean - half, mean + half]


def summary(society_, name, per_step=False):
    """
    A statistic's point estimate and its 95% t intervals over episodes (each episode averaged over seeds) and over training seeds (each
    seed averaged over its episodes): per_step for a ratio to the steps (E|r|, E|u|, firing rates), else a mean over rows (G, S)
    """
    values = society_.column(name)
    if per_step:
        steps = society_.column("steps")
        point = society_.per_step(name)
        by_episode = values.sum(axis=0) / np.maximum(steps.sum(axis=0), 1)
        by_seed = values.sum(axis=1) / np.maximum(steps.sum(axis=1), 1)
    else:
        point = society_.mean(name)
        by_episode, by_seed = values.mean(axis=0), values.mean(axis=1)
    return {"mean": point, "ci_episodes": t_interval(by_episode)[1], "ci_seeds": t_interval(by_seed)[1]}

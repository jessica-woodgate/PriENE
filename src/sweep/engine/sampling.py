"""
A sweep's configurations: a search (list, grid, random or Latin hypercube) over parameters' values, deterministic from its sampling
seed, with the base configuration (c00: no values changed) first if include_base. Values drawn from ranges are kept to 3 significant
figures.

    expand(search, parameters, configurations) -> [{"id": "c00", "values": {}}, {"id": "c01", "values": {...}}, ...]

A parameter's values: a list ([0.9, 0.95]), {log_uniform: [low, high]} or {uniform: [low, high]}.
"""
import itertools
import math
import numpy as np
from . import SweepError


def significant(value, digits=3):
    if value == 0:
        return 0.0
    return float(round(value, digits - 1 - int(math.floor(math.log10(abs(value))))))


def sample(rule, rng):
    if isinstance(rule, list):
        return rule[int(rng.integers(len(rule)))]
    if isinstance(rule, dict) and set(rule) == {"log_uniform"}:
        low, high = rule["log_uniform"]
        return significant(math.exp(rng.uniform(math.log(low), math.log(high))))
    if isinstance(rule, dict) and set(rule) == {"uniform"}:
        low, high = rule["uniform"]
        return significant(rng.uniform(low, high))
    raise SweepError(f"unknown way of choosing values: {rule} (use a list, {{log_uniform: [low, high]}} or {{uniform: [low, high]}})")


def stratum_value(rule, stratum, strata, rng):
    """
    The value of a Latin hypercube's stratum (0 to strata - 1) of a parameter: a list's values spread evenly over the strata (each used
    strata/len times, give or take one); a range cut into equal strata (on a log scale for log_uniform), the value drawn inside its stratum
    """
    if isinstance(rule, list):
        return rule[int((stratum + 0.5) * len(rule) / strata)]
    if isinstance(rule, dict) and set(rule) in ({"log_uniform"}, {"uniform"}):
        (kind, (low, high)), = rule.items()
        if kind == "log_uniform":
            low, high = math.log(low), math.log(high)
        position = low + (stratum + rng.uniform()) / strata * (high - low)
        return significant(math.exp(position) if kind == "log_uniform" else position)
    raise SweepError(f"unknown way of choosing values: {rule} (use a list, {{log_uniform: [low, high]}} or {{uniform: [low, high]}})")


def latin_hypercube(parameters, count, rng):
    """
    count configurations as a Latin hypercube: each parameter's range cut into count strata, each stratum used once, the strata of the
    parameters paired at random (docs/learning_sweep.md §D.2.1)
    """
    strata = {name: rng.permutation(count) for name in parameters}
    return [{name: stratum_value(rule, int(strata[name][i]), count, rng) for name, rule in parameters.items()} for i in range(count)]


def expand(search, parameters, configurations):
    method = search.get("method", "list")
    include_base = search.get("include_base", True)
    chosen = [{}] if include_base else []
    if method == "list":
        chosen += [dict(c) for c in configurations or []]
    elif method == "grid":
        names = list(parameters)
        for rule in parameters.values():
            if not isinstance(rule, list):
                raise SweepError("a grid search needs a list of values for each parameter")
        chosen += [dict(zip(names, combination)) for combination in itertools.product(*parameters.values())]
    elif method == "random":
        rng = np.random.default_rng(search.get("sampling_seed", 0))
        total = search["configurations"]
        attempts = 0
        while len(chosen) < total:
            attempts += 1
            if attempts > 1000 * total:
                raise SweepError(f"the parameters' values allow fewer than {total} different configurations")
            values = {name: sample(rule, rng) for name, rule in parameters.items()}
            if values not in chosen:
                chosen.append(values)
    elif method == "latin_hypercube":
        #configurations counts the base configuration too, if include_base
        sampled = latin_hypercube(parameters, search["configurations"] - len(chosen), np.random.default_rng(search.get("sampling_seed", 0)))
        for values in sampled:
            if values in chosen:
                raise SweepError(f"the Latin hypercube drew {values} twice: use another sampling_seed, or fewer configurations")
            chosen.append(values)
    else:
        raise SweepError(f"unknown search method {method} (random, grid, list or latin_hypercube)")
    return [{"id": f"c{i:02d}", "values": values} for i, values in enumerate(chosen)]

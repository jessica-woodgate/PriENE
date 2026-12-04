"""
A learning-parameter sweep file (configs/sweeps/<environment>_learning.yaml, docs/learning_sweep.md §5): which environment, the search,
the seeds. Everything else comes from the environment's plug-in (src/sweep/environments/): its training settings, rewards, ranges and
budget. The file can't change rewards, the sanction, any scenario parameter, or the society type.

    environment: harvest
    name: learning                   # the sweep's folder: runs/<environment>/<environment>_sweep_<name>/
    search: {method: latin_hypercube, configurations: 16, sampling_seed: 0}
    seeds: [201, 202, 203]
    validation_base_seed: 3000
    workers: 8                       # optional default for --workers
"""
import os
import yaml
from .. import engine
from ... import training_config as tc
from ...run_interface import seeds

SweepError = engine.SweepError
KEYS = {"environment", "name", "search", "seeds", "validation_base_seed", "workers", "output_root"}
#seeds kept for other work (docs/learning_sweep.md §1): the final experiments' training seeds and the reward trials'; and the test seeds
#of the reward trials (1000), the reward ablation's validation (2000) and the final experiments (4000)
RESERVED_TRAINING_SEEDS = seeds.reserved_training(excluding=("sweeps",))
RESERVED_TEST_SEEDS = seeds.reserved_test(excluding=("sweep_validation",))
DEFAULTS = {"name": "learning", "search": {"method": "latin_hypercube", "configurations": 16, "sampling_seed": 0},
            "seeds": [201, 202, 203], "validation_base_seed": 3000, "output_root": "runs"}
#what a learning-parameter sweep may never set
REFUSED = set(tc.REWARD_PARAMETERS) | set(tc.SANCTION_PARAMETERS) | set(tc.SCENARIO_PARAMETERS) | {"societies", "society", "agent_type",
                                                                                                    "agent_types", "society_mix"}


def check_values(values, where):
    """A configuration's or range's parameters: learning parameters only (or exploration_episodes, which sets epsilon_decay)"""
    refused = sorted(set(values) & REFUSED)
    if refused:
        raise SweepError(f"{where}: a learning-parameter sweep can't set {refused} (rewards, the sanction, scenario parameters and the "
                         f"society are fixed)")
    unknown = sorted(name for name in values if name not in tc.LEARNING_PARAMETERS and name != "exploration_episodes")
    if unknown:
        raise SweepError(f"{where}: {unknown} aren't learning parameters ({tc.LEARNING_PARAMETERS}, or exploration_episodes)")
    for name in ("epsilon_decay", "max_training_episodes"):
        if name in values:
            raise SweepError(f"{where}: {name} is set from exploration_episodes and the environment's budget, not swept directly")


def load(path):
    if not os.path.exists(path):
        raise SweepError(f"no sweep file {path}")
    with open(path) as file:
        raw = yaml.safe_load(file) or {}
    refused = sorted(set(raw) & REFUSED)
    if refused:
        raise SweepError(f"{path}: a learning-parameter sweep can't set {refused}: rewards, the sanction, scenario parameters and the "
                         f"society (baseline only) are fixed by the environment")
    unknown = sorted(set(raw) - KEYS)
    if unknown:
        raise SweepError(f"{path}: unknown settings {unknown} (a sweep file gives {sorted(KEYS)}; the rest is the environment's plug-in)")
    from ..environments import ENVIRONMENTS
    if raw.get("environment") not in ENVIRONMENTS:
        raise SweepError(f"{path}: environment must be one of {sorted(ENVIRONMENTS)}")
    spec = {**DEFAULTS, **raw, "search": {**DEFAULTS["search"], **raw.get("search", {})}, "path": os.path.abspath(path)}
    reserved = sorted(set(spec["seeds"]) & RESERVED_TRAINING_SEEDS)
    if reserved or not spec["seeds"]:
        raise SweepError(f"{path}: training seeds {reserved} are kept for the final experiments (1-5) and the reward trials (101-103)")
    if spec["validation_base_seed"] in RESERVED_TEST_SEEDS:
        raise SweepError(f"{path}: validation seed {spec['validation_base_seed']} is another test's (1000, 2000, 4000 are kept)")
    if spec["search"]["method"] not in ("latin_hypercube", "random", "list", "grid"):
        raise SweepError(f"{path}: unknown search method {spec['search']['method']}")
    root = spec["output_root"]
    #runs/<environment>/<environment>_sweep_<name>/, beside the environment's experiments (docs/data_layout.md)
    spec["folder"] = os.path.join(root if os.path.isabs(root) else os.path.join(tc.REPO, root), raw["environment"],
                                  f"{raw['environment']}_sweep_{spec['name']}")
    spec["environment"] = ENVIRONMENTS[raw["environment"]]
    return spec

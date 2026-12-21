"""
A learning-parameter sweep file (configs/sweeps/<environment>_learning.yaml, docs/learning_sweep.md §5): which environment, the search,
the seeds. Everything else comes from the environment's plug-in (src/sweep/environments/): its training settings, rewards, ranges and
budget. The file can't change rewards, the sanction, any scenario parameter, or the society type, except that its screen block (step
S, below) names the ethics societies and values of f its candidates are screened on.

    environment: harvest
    name: learning                   # the sweep's folder: runs/<environment>/<environment>_sweep_<name>/
    search: {method: latin_hypercube, configurations: 16, sampling_seed: 0}
    seeds: [201, 202, 203]
    validation_base_seed: 3000
    workers: 8                       # optional default for --workers
    screen: {...}                    # optional: step S, the candidates screened on every society type (docs/learning_sweep.md §16)

The screen block is the one place a sweep file names societies and sanctions: step S trains its candidates' learning parameters on
ethics societies at given values of f (and on the baseline society), to choose one set of learning parameters for every type.

    screen:
      societies: [utilitarian, maximin, egalitarian, average, majoritarian, optimist, veto]
      sanctions: [1, 2]
      reference: ref                 # the candidate every cell's scores are relative to
      candidates:                    # id: {from: an earlier step's configuration, and any learning parameters changed from it}
        ref: {from: A1:c00}
        c04_lr050: {from: A1:c04, learning_rate: 0.000339}
      final: configs/training/harvest_isambard_S.yaml   # where --write-final writes S's winner
      selection: {...}               # optional: SCREEN_SELECTION's values changed
"""
import os
import re
import yaml
from .. import engine
from ... import training_config as tc
from ...run_interface import seeds

SweepError = engine.SweepError
KEYS = {"environment", "name", "search", "seeds", "validation_base_seed", "workers", "output_root", "screen"}
SCREEN_KEYS = {"societies", "sanctions", "reference", "candidates", "final", "selection"}
#step S's selection rule (docs/learning_sweep.md §16.4), fixed before it runs; a sweep file may change a value, which is then frozen with it
SCREEN_SELECTION = {
    #a run fails if its agents live, on average, under collapse_ratio of the median over every candidate's runs in its cell (society, f)
    "collapse_ratio": 0.75,
    #or if its validation averages max_deceased deaths an episode or more (harvest's early-stopping threshold)
    "max_deceased": 2.5,
    #the gate: a candidate with more than the fewest failed runs of any candidate plus gate_margin is out; with more than
    #max_fewest_failed failed runs for even the best, nothing is chosen
    "gate_margin": 2,
    "max_fewest_failed": 4,
    #balance: a candidate is out if any cell loses more than max_failed_per_cell of its seeds, or scores under min_cell_score
    "max_failed_per_cell": 1,
    "min_cell_score": 0.9,
}
CANDIDATE_ID = re.compile(r"^[a-z0-9_]+$")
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
    spec["screen"] = check_screen(raw["screen"], spec["environment"], path) if raw.get("screen") is not None else None
    return spec


def check_screen(screen, environment, path):
    """Step S's block (see the module's docstring): checked, with the selection rule's defaults filled in"""
    from ...agent.modules.ethics_module import EthicsModule
    where = f"{path}: screen"
    if environment.screen is None:
        raise SweepError(f"{where}: {environment.name}'s plug-in can't screen candidates on ethics societies (no screen settings)")
    unknown = sorted(set(screen) - SCREEN_KEYS)
    missing = sorted({"societies", "sanctions", "reference", "candidates"} - set(screen))
    if unknown or missing:
        raise SweepError(f"{where}: " + (f"unknown settings {unknown}" if unknown else f"needs {missing}") + f" (it gives {sorted(SCREEN_KEYS)})")
    types = EthicsModule.PRINCIPLES + EthicsModule.AGGREGATIONS
    societies = screen["societies"]
    if not societies or not set(societies) <= set(types) or len(set(societies)) != len(societies):
        raise SweepError(f"{where}: societies must be distinct ethics types, of {types} (the baseline society is screened anyway)")
    sanctions = screen["sanctions"]
    if not sanctions or any(isinstance(f, bool) or not isinstance(f, (int, float)) or f <= 0 for f in sanctions) or len(set(sanctions)) != len(sanctions):
        raise SweepError(f"{where}: sanctions must be distinct positive numbers, not {sanctions}")
    candidates = screen["candidates"] or {}
    for cid, given in candidates.items():
        if not CANDIDATE_ID.match(str(cid)) or not isinstance(given, dict) or "from" not in given:
            raise SweepError(f"{where}: candidate {cid} needs an id of lower-case letters, digits and _, and from: an earlier step's "
                             f"configuration (e.g. A1:c04)")
        check_values({name: value for name, value in given.items() if name != "from"}, f"{where} candidate {cid}")
    if screen["reference"] not in candidates:
        raise SweepError(f"{where}: the reference {screen['reference']} isn't one of the candidates {sorted(candidates)}")
    selection = screen.get("selection") or {}
    if set(selection) - set(SCREEN_SELECTION):
        raise SweepError(f"{where}: selection can only change {sorted(SCREEN_SELECTION)}")
    return {**screen, "societies": list(societies), "sanctions": list(sanctions), "candidates": dict(candidates),
            "selection": {**SCREEN_SELECTION, **selection}}

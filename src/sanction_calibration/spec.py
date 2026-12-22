"""
A calibration spec (configs/calibration/<env>.yaml; docs/sanction_calibration.md §4.1): what one environment's calibration runs and
computes. Loaded and checked at once, every problem named.

    spec = load("configs/calibration/harvest.yaml")
    spec.folder -> runs/harvest/harvest_calibration/, spec.artefact -> calibration/harvest.json
"""
import hashlib
import os
from dataclasses import dataclass, field

import yaml

from src.agent.modules.ethics_module import EthicsModule

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SETUPS = tuple(EthicsModule.PRINCIPLES + EthicsModule.AGGREGATIONS)
ENVIRONMENTS = ("harvest", "fruit_market", "commons_harvest")
RANDOM_ACTIONS = ("by_type", "uniform")
RULES = ("A", "B")


class SpecError(ValueError):
    pass


@dataclass(frozen=True)
class CalibrationSpec:
    environment: str
    name: str
    training_config: str
    training_seeds: tuple
    test_seed: int
    episodes: int
    candidates: tuple
    baseline_runs: str = None
    f1_candidate_runs: str = None
    epsilon: float = 0.0
    random_actions: str = "by_type"
    reference_setup: str = "average"
    lam: float = 1.0
    bootstrap_resamples: int = 10000
    bootstrap_seed: int = 5001
    denominator_epsilon: float = 1e-9
    setups: tuple = SETUPS
    #the rules stage 3 trains with (A, B, or both); with A alone, stage 2 (Rule B's candidates) isn't needed before stage 3
    rules: tuple = RULES
    #hand-set sanctions stage 3 also trains every setup with, beside the rules' f (e.g. (1.0,): each setup at f = 1, as {setup}_fixed1)
    fixed_sanctions: tuple = ()
    #changes to the environment's calibration scenario (its adapter's scenario_settings), e.g. {days: 20} for a smoke run; the artefact
    #records the scenario used, so training with its f checks against it
    scenario: dict = field(default_factory=dict)
    #how a training run ends: the adapter's (harvest until converged, Fruit Market its config's episodes), or config (its config's
    #max_training_episodes, e.g. for a smoke run)
    training_length: str = "adapter"
    #the folder every run of the calibration is made in (runs/<environment>/<name>/), and where the artefact is written
    output_root: str = "runs"
    artefact_path: str = None
    path: str = None
    sha256: str = None
    raw: dict = field(default_factory=dict, compare=False)

    @property
    def folder(self):
        return os.path.join(_repo(self.output_root), self.environment, self.name)

    @property
    def artefact(self):
        return _repo(self.artefact_path or os.path.join("calibration", f"{self.environment}.json"))

    def scenario_settings(self):
        """The calibration scenario, by run field: the adapter's, with the spec's changes"""
        from . import environments
        return {**environments.get(self.environment).scenario_settings(), **self.scenario}

    def training_length_flags(self):
        from . import environments
        return [] if self.training_length == "config" else environments.get(self.environment).training_length_flags()


def _repo(path):
    return path if os.path.isabs(path) else os.path.join(REPO, path)


KEYS = {"environment", "name", "training_config", "baseline_runs", "f1_candidate_runs", "training_seeds", "test_seed", "episodes", "epsilon",
        "random_actions", "candidates", "reference_setup", "lambda", "bootstrap", "denominator_epsilon", "setups", "output_root", "artefact",
        "scenario", "training_length", "rules", "fixed_sanctions"}
TRAINING_LENGTHS = ("adapter", "config")


def load(path):
    path = _repo(path)
    with open(path, "rb") as file:
        data = file.read()
    raw = yaml.safe_load(data) or {}
    if not isinstance(raw, dict):
        raise SpecError(f"{path} doesn't hold a mapping")
    problems = []
    unknown = sorted(set(raw) - KEYS)
    if unknown:
        problems.append(f"unknown keys {unknown} (a spec has {sorted(KEYS)})")
    for key in ("environment", "name", "training_config", "training_seeds", "test_seed", "episodes", "candidates"):
        if raw.get(key) is None:
            problems.append(f"{key}: needed")
    if problems:
        raise SpecError(f"{path}: " + "; ".join(problems))
    bootstrap = raw.get("bootstrap") or {}
    values = dict(environment=raw["environment"], name=raw["name"], training_config=raw["training_config"],
                  training_seeds=tuple(raw["training_seeds"]), test_seed=raw["test_seed"], episodes=raw["episodes"],
                  candidates=tuple(raw["candidates"]), baseline_runs=raw.get("baseline_runs"), f1_candidate_runs=raw.get("f1_candidate_runs"),
                  epsilon=float(raw.get("epsilon", 0.0)), random_actions=raw.get("random_actions", "by_type"),
                  reference_setup=raw.get("reference_setup", "average"), lam=float(raw.get("lambda", 1.0)),
                  bootstrap_resamples=int(bootstrap.get("resamples", 10000)), bootstrap_seed=int(bootstrap.get("seed", 5001)),
                  denominator_epsilon=float(raw.get("denominator_epsilon", 1e-9)), setups=tuple(raw.get("setups") or SETUPS),
                  rules=tuple(raw.get("rules") or RULES), fixed_sanctions=tuple(raw.get("fixed_sanctions") or ()),
                  output_root=raw.get("output_root", "runs"), artefact_path=raw.get("artefact"), scenario=dict(raw.get("scenario") or {}),
                  training_length=raw.get("training_length", "adapter"), path=path,
                  sha256=hashlib.sha256(data).hexdigest(), raw=raw)
    spec = CalibrationSpec(**values)
    problems = check(spec)
    if problems:
        raise SpecError(f"{path}: " + "; ".join(problems))
    return spec


def check(spec):
    from src import training_config as tc
    from src.run_interface import seeds
    problems = []
    if spec.environment not in ENVIRONMENTS:
        problems.append(f"environment {spec.environment!r} isn't one of {list(ENVIRONMENTS)}")
    if not os.path.exists(_repo(spec.training_config)):
        problems.append(f"training_config {spec.training_config}: no such file")
    else:
        try:
            tc.load(spec.training_config)
        except tc.TrainingConfigError as error:
            problems.append(f"training_config: {error}")
    for name in ("baseline_runs", "f1_candidate_runs"):
        folder = getattr(spec, name)
        if folder is not None and not os.path.isdir(_repo(folder)):
            problems.append(f"{name} {folder}: no such folder")
    if not spec.training_seeds or len(set(spec.training_seeds)) != len(spec.training_seeds):
        problems.append(f"training_seeds {list(spec.training_seeds)}: give distinct seeds")
    problems += [p for p in seeds.problems(spec.training_seeds, spec.test_seed, "calibration")]
    if not isinstance(spec.episodes, int) or spec.episodes < 2:
        problems.append(f"episodes {spec.episodes}: at least 2")
    if not 0.0 <= spec.epsilon <= 1.0:
        problems.append(f"epsilon {spec.epsilon}: between 0 and 1")
    if spec.random_actions not in RANDOM_ACTIONS:
        problems.append(f"random_actions {spec.random_actions!r} isn't one of {list(RANDOM_ACTIONS)}")
    if not spec.candidates or any(not isinstance(c, (int, float)) or isinstance(c, bool) or c <= 0 for c in spec.candidates):
        problems.append(f"candidates {list(spec.candidates)}: positive numbers")
    unknown = [s for s in spec.setups if s not in SETUPS]
    if unknown:
        problems.append(f"setups {unknown} aren't ethics setups ({list(SETUPS)})")
    if any(rule not in RULES for rule in spec.rules) or len(set(spec.rules)) != len(spec.rules):
        problems.append(f"rules {list(spec.rules)}: distinct rules from {list(RULES)}")
    if (any(not isinstance(f, (int, float)) or isinstance(f, bool) or f <= 0 for f in spec.fixed_sanctions)
            or len({float(f) for f in spec.fixed_sanctions if isinstance(f, (int, float))}) != len(spec.fixed_sanctions)):
        problems.append(f"fixed_sanctions {list(spec.fixed_sanctions)}: distinct positive numbers")
    if spec.reference_setup not in spec.setups:
        problems.append(f"reference_setup {spec.reference_setup!r} isn't one of the setups")
    if spec.lam <= 0:
        problems.append(f"lambda {spec.lam}: more than 0 (lambda 0 is the baseline society)")
    if spec.bootstrap_resamples < 100:
        problems.append(f"bootstrap resamples {spec.bootstrap_resamples}: at least 100")
    if spec.denominator_epsilon <= 0:
        problems.append(f"denominator_epsilon {spec.denominator_epsilon}: more than 0")
    if spec.training_length not in TRAINING_LENGTHS:
        problems.append(f"training_length {spec.training_length!r} isn't one of {list(TRAINING_LENGTHS)}")
    if spec.environment in ENVIRONMENTS:
        from src.run_interface.resolve import every_field
        unknown = sorted(set(spec.scenario) - set(every_field()))
        if unknown:
            problems.append(f"scenario: {unknown} aren't run fields")
    return problems

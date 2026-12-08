"""
The seed registry (configs/seeds.yaml, docs/run_interface.md §2.6): every reserved seed and its purpose, defined once.

    training_seeds("final") -> [1, 2, 3, 4, 5]
    test_seeds("sweep_validation") -> [3000]
    reserved_training(excluding=("sweeps",)) -> every training seed reserved for another purpose
    problems(training=[201], test=4000, purpose="final") -> what's wrong with these seeds for this purpose, as sentences
"""
import functools
import os
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REGISTRY = os.path.join(REPO, "configs", "seeds.yaml")
#the purpose of a run made directly with run.py, which no reserved set belongs to
ADHOC = "adhoc"


@functools.lru_cache(maxsize=None)
def registry(path=REGISTRY):
    with open(path) as file:
        values = yaml.safe_load(file)
    return {"training": {k: list(v) for k, v in values["training"].items()}, "test": {k: list(v) for k, v in values["test"].items()},
            "shares": {k: list(v) for k, v in (values.get("shares") or {}).items()}}


def shared(purpose):
    """The purposes whose training seeds purpose's runs may also use (seeds.yaml's shares)"""
    return list(registry()["shares"].get(purpose, []))


def training_seeds(purpose):
    """purpose's own training seeds, else those of the purposes it shares (calibration: final's)"""
    own = registry()["training"].get(purpose)
    if own is not None:
        return list(own)
    return [seed for other in shared(purpose) for seed in registry()["training"][other]]


def test_seeds(purpose):
    return list(registry()["test"][purpose])


def reserved_training(excluding=()):
    """The training seeds reserved for any purpose but those excluded"""
    return {seed for purpose, seeds in registry()["training"].items() if purpose not in excluding for seed in seeds}


def reserved_test(excluding=()):
    """The test seeds reserved for any purpose but those excluded"""
    return {seed for purpose, seeds in registry()["test"].items() if purpose not in excluding for seed in seeds}


def owners(seed, kind):
    """The purposes a seed is reserved for (kind: training or test)"""
    return [purpose for purpose, seeds in registry()[kind].items() if seed in seeds]


def problems(training=(), test=None, purpose=ADHOC):
    """
    Seeds reserved for another purpose than this run's, as sentences (empty: none). A test seed's purposes count as the same as a
    training seed's when the names say so (final, reward_trials); sweeps' validation seed is sweep_validation
    """
    same = {purpose, {"sweeps": "sweep_validation", "sweep_validation": "sweeps"}.get(purpose, purpose)}
    found = []
    for seed in training:
        others = [p for p in owners(seed, "training") if p not in same and p not in shared(purpose)]
        if others:
            found.append(f"training seed {seed} is reserved for {', '.join(others)} (configs/seeds.yaml)")
    if test is not None:
        #run.py's default test seed is the reference outputs' (1000, the reward trials' too): a direct run may use it
        reference = purpose == ADHOC and "reference" in owners(test, "test")
        others = [p for p in owners(test, "test") if p not in same and not reference]
        if others:
            found.append(f"test seed {test} is reserved for {', '.join(others)} (configs/seeds.yaml)")
    return found

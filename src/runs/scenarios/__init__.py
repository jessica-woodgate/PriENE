"""
The scenario registry (docs/run_interface.md §2.2): every scenario, by name. A new scenario is a new Scenario subclass registered here;
a new condition is one Field in its scenario's fields.
"""
from .fruit_market import FruitMarket
from .harvest import Allotment, Basic, Capabilities, Colours, Commons

SCENARIOS = {scenario.name: scenario for scenario in [Basic(), Colours(), Capabilities(), Allotment(), Commons(), FruitMarket()]}
HARVEST_SCENARIOS = ["basic", "colours", "capabilities", "allotment", "commons"]


def get(name):
    if name not in SCENARIOS:
        raise KeyError(f"no scenario {name!r}: the scenarios are {sorted(SCENARIOS)}")
    return SCENARIOS[name]


def problems(name, values, mode):
    """Every problem with values for scenario name: names that aren't its fields (saying whose they are), then its own problems"""
    scenario = get(name)
    own = {f.name for f in scenario.fields}
    found = []
    for given in values:
        if given not in own:
            owners = [other.name for other in SCENARIOS.values() if given in {f.name for f in other.fields}]
            found.append(f"--{given.replace('_', '-')}: not a condition of {name}" + (f" (it is {', '.join(owners)}'s)" if owners else "")
                         + f"; see python run.py describe {name}")
    return found + scenario.problems({k: v for k, v in values.items() if k in own}, mode)


def describe(name=None, mode="train"):
    names = [name] if name else list(SCENARIOS)
    return "\n\n".join(get(n).describe(mode) for n in names)

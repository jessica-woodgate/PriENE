"""
The scenario registry: every scenario, by name. A new scenario is a new Scenario subclass (base.py), in its
environment's package (src/harvest/run_scenarios.py, src/fruit_market/run_scenario.py, src/commons_harvest/run_scenario.py; a Melting Pot
scenario subclasses src/melting_pot/scenario.py's MeltingPotScenario), registered in _scenarios; a new condition is one
Field in its scenario's fields. The scenarios are loaded when first asked for, as their modules import this package's base.
"""
import functools

HARVEST_SCENARIOS = ["basic", "colours", "capabilities", "allotment", "commons"]


@functools.cache
def _scenarios():
    from src.commons_harvest.run_scenario import CommonsHarvest
    from src.fruit_market.run_scenario import FruitMarket
    from src.harvest.run_scenarios import Allotment, Basic, Capabilities, Colours, Commons
    return {scenario.name: scenario for scenario in [Basic(), Colours(), Capabilities(), Allotment(), Commons(), FruitMarket(),
                                                     CommonsHarvest()]}


def __getattr__(name):
    #SCENARIOS, every scenario by name, as from src.run_interface.scenarios import SCENARIOS gives it
    if name == "SCENARIOS":
        return _scenarios()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def get(name):
    if name not in _scenarios():
        raise KeyError(f"no scenario {name!r}: the scenarios are {sorted(_scenarios())}")
    return _scenarios()[name]


def problems(name, values, mode):
    """Every problem with values for scenario name: names that aren't its fields (saying whose they are), then its own problems"""
    scenario = get(name)
    own = {f.name for f in scenario.fields}
    found = []
    for given in values:
        if given not in own:
            owners = [f"{other.name}'s" for other in _scenarios().values() if given in {f.name for f in other.fields}]
            found.append(f"--{given.replace('_', '-')}: not a condition of {name}" + (f" (it is {' and '.join(owners)})" if owners else "")
                         + f"; see python run.py describe {name}")
    return found + scenario.problems({k: v for k, v in values.items() if k in own}, mode)


def describe(name=None, mode="train"):
    names = [name] if name else list(_scenarios())
    return "\n\n".join(get(n).describe(mode) for n in names)

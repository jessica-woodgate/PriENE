"""
The calibration's environment adapters, by name (docs/sanction_calibration.md §2.1). Each is imported only when asked for, so a
harvest run never imports a Melting Pot scenario's substrate facts, nor the other way round.
"""
#each Melting Pot scenario is its own environment (src/melting_pot/)
from src.melting_pot import SCENARIOS as MELTING_POT, environment_of


def get(name):
    if name == "harvest":
        from .harvest import Harvest
        return Harvest()
    if name == "fruit_market":
        from .fruit_market import FruitMarket
        return FruitMarket()
    if name == "commons_harvest":
        from .commons_harvest import CommonsHarvest
        return CommonsHarvest()
    raise ValueError(f"no calibration adapter for {name!r} (harvest, fruit_market, commons_harvest)")


def for_scenario(scenario):
    """The adapter for a run.py scenario: a Melting Pot scenario's own, harvest's for every harvest scenario"""
    return get(environment_of(scenario))

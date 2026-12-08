"""
The calibration's environment adapters, by name (docs/sanction_calibration_plan.md §2.1). Each is imported only when asked for, so a
harvest run never imports Fruit Market's substrate facts, nor the other way round.
"""


def get(name):
    if name == "harvest":
        from .harvest import Harvest
        return Harvest()
    if name == "fruit_market":
        from .fruit_market import FruitMarket
        return FruitMarket()
    raise ValueError(f"no calibration adapter for {name!r} (harvest, fruit_market)")


def for_scenario(scenario):
    """The adapter for a run.py scenario: fruit_market's own, harvest's for every harvest scenario"""
    return get("fruit_market" if scenario == "fruit_market" else "harvest")

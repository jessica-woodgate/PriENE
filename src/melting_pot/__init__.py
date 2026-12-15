"""
What PriENE's Melting Pot scenarios share (src/fruit_market/, src/commons_harvest/): the optional import of Melting Pot (guard.py), building
and stepping a substrate (backend.py), egocentric geometry and the movement actions every substrate has (geometry.py, actions.py), the
ethics sanction's well-being vectors (sanction.py), the agent (agent.py), the model's simultaneous step and reports (model.py), the
scenario's registry entry and names (scenario.py), the run loop (execute.py) and scripted policies for environment checks (scripted.py).
Only guard.py and backend.py import Melting Pot, and only when a substrate is built, so all of PriENE works without it installed.
(Not called src/meltingpot/, so it can never be mistaken for the meltingpot package.)
"""
#every Melting Pot scenario, each its own environment, for code that needs only their names (the registry's MeltingPotScenario
#entries; tests/melting_pot/test_melting_pot_layer.py checks they agree)
SCENARIOS = ("fruit_market", "commons_harvest")


def environment_of(scenario):
    """The environment a scenario's runs belong to: a Melting Pot scenario is its own, every other scenario is harvest's"""
    return scenario if scenario in SCENARIOS else "harvest"

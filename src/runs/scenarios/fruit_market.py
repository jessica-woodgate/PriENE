"""
Melting Pot's Fruit Market (docs/fruit_market_design.md): its own fields, at the substrate's and the design's defaults. A test takes its
steps, players and the rest from its checkpoint's settings.
"""
from .base import Scenario, society_fields
from .fields import Field

STEPS = 1000
PLAYERS = (2, 4, 8, 16)
#src/fruit_market/well_being.py, sanction.py and features.py (kept here so describing a scenario doesn't load Melting Pot's modules)
WELL_BEING_MODES = ("need", "preference")
SANCTION_MODES = ("attributed", "joint")
OBSERVATION_MODES = ("global", "view")
TEST_EPISODES = 100


class FruitMarket(Scenario):
    name = "fruit_market"
    description = "Melting Pot's Fruit Market: apple and banana farmers who harvest, trade and eat (needs requirements-fruit-market.txt)"

    @property
    def fields(self):
        return [
            Field("steps", "int", STEPS, minimum=1, maximum=STEPS, modes=("train",), part="episodes", key="days",
                  help="steps in each episode (the substrate's own is 1000; a test's are its checkpoint's)",
                  prompt="How many steps in each episode"),
            Field("players", "int", 16, choices=PLAYERS, modes=("train",), part="society", key="num_agents",
                  help="players, half apple farmers and half banana farmers", prompt="How many players"),
            Field("grappling", "bool", True, modes=("train",), help="hold, shove and pull, as in the substrate", prompt="Do you want grappling"),
            Field("well_being", "str", "need", choices=WELL_BEING_MODES, modes=("train",),
                  help="the well-being the ethics principles use: need (steps until hungry) or preference", prompt="Which well-being"),
            Field("sanction_mode", "str", "attributed", choices=SANCTION_MODES, modes=("train",),
                  help="what the sanction reflects: attributed (the agent's own action) or joint", prompt="What is the ethics sanction from"),
            Field("observation", "str", "global", choices=OBSERVATION_MODES, modes=("train",),
                  help="the spatial features observed: global, or only what is in view", prompt="Which spatial features"),
            *society_fields(None)[:2],
        ]

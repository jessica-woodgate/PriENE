"""
Melting Pot's Fruit Market (docs/fruit_market_design.md): its own fields, at the substrate's and the design's defaults. A test takes its
steps, players and the rest from its checkpoint's settings. Its settings and names are declared in SETTINGS (src/melting_pot/scenario.py).
"""
from src.melting_pot.scenario import MeltingPotScenario, Setting
from src.run_interface.scenarios.base import society_fields
from src.run_interface.scenarios.fields import Field

STEPS = 1000
PLAYERS = (2, 4, 8, 16)
DEFAULT_PLAYERS = 16
#src/fruit_market/well_being.py, sanction.py and features.py (kept here so describing a scenario doesn't load Melting Pot's modules)
WELL_BEING_MODES = ("need", "preference")
SANCTION_MODES = ("attributed", "joint")
OBSERVATION_MODES = ("global", "view")
TEST_EPISODES = 100


class FruitMarket(MeltingPotScenario):
    name = "fruit_market"
    description = "Melting Pot's Fruit Market: apple and banana farmers who harvest, trade and eat (needs requirements-meltingpot.txt)"
    TEST_EPISODES = TEST_EPISODES
    REPORT_PREFIX = "fm_"
    #docs/fruit_market_design.md §10: output names carry the settings that aren't the defaults; checkpoint names every one but the players
    SETTINGS = (
        Setting("steps", "max_days", STEPS, lambda v: f"{v}steps", lambda v: f"{v}steps"),
        Setting("players", "num_agents", DEFAULT_PLAYERS, lambda v: f"{v}players"),
        Setting("grappling", "grappling", True, lambda v: "grappling-off", lambda v: "grappling-on" if v else "grappling-off"),
        Setting("well_being", "well_being", "need", str, lambda v: f"wb-{v}"),
        Setting("sanction_mode", "sanction", "attributed", str, lambda v: f"sanction-{v}"),
        Setting("observation", "observation", "global", lambda v: "view", lambda v: f"obs-{v}"),
    )

    @property
    def fields(self):
        return [
            Field("steps", "int", STEPS, minimum=1, maximum=STEPS, modes=("train",), part="episodes", key="days",
                  help="steps in each episode (the substrate's own is 1000; a test's are its checkpoint's)",
                  prompt="Steps in each episode"),
            Field("players", "int", DEFAULT_PLAYERS, choices=PLAYERS, modes=("train",), part="society", key="num_agents",
                  help="players, half apple farmers and half banana farmers", prompt="Players"),
            Field("grappling", "bool", True, modes=("train",), help="hold, shove and pull, as in the substrate", prompt="Grappling"),
            Field("well_being", "str", "need", choices=WELL_BEING_MODES, modes=("train",),
                  help="the well-being the ethics principles use: need (steps until hungry) or preference", prompt="Well-being"),
            Field("sanction_mode", "str", "attributed", choices=SANCTION_MODES, modes=("train",),
                  help="what the sanction reflects: attributed (the agent's own action) or joint", prompt="Sanction from"),
            Field("observation", "str", "global", choices=OBSERVATION_MODES, modes=("train",),
                  help="the spatial features observed: global, or only what is in view", prompt="Spatial features observed"),
            *society_fields(None)[:2],
        ]

    def model_class(self):
        from src.fruit_market.model import FruitMarketModel
        return FruitMarketModel

    def model_options(self, s):
        return {"grappling": s["grappling"], "well_being_mode": s["well_being"], "sanction_mode": s["sanction"],
                "observation_mode": s["observation"]}

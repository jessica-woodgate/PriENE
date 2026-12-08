"""
Melting Pot's Fruit Market (docs/fruit_market_design.md): its own fields, at the substrate's and the design's defaults. A test takes its
steps, players and the rest from its checkpoint's settings.
"""
from src.run_interface.scenarios.base import Scenario, society_fields
from src.run_interface.scenarios.fields import Field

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
                  prompt="Steps in each episode"),
            Field("players", "int", 16, choices=PLAYERS, modes=("train",), part="society", key="num_agents",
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

    def build_model(self, m):
        """The Fruit Market model (src/fruit_market/model.py), its constructor's order as run.py called it"""
        from src.fruit_market.model import FruitMarketModel
        s = m["settings"]
        return FruitMarketModel(m["society_mix"], s["num_agents"], m["agent_type"], m["max_episodes"], s["max_days"], m["training"],
                                m["checkpoint_path"], m["write_data"], m["track_norms"], m["file_string"], m["seed"], m["norms_module_type"],
                                m["start_episode"], s["grappling"], s["well_being"], s["sanction"], s["observation"],
                                training_config=m["training_config"], write_agent_report=m.get("write_agent_report", True))

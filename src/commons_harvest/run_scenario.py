"""
Melting Pot's Commons Harvest (docs/commons_harvest_design.md): its own fields, at the substrate's defaults. A test takes its settings
from its checkpoint's. Its settings and names are declared in SETTINGS (src/melting_pot/scenario.py).
"""
from src.melting_pot.scenario import MeltingPotScenario, Setting
from src.run_interface.scenarios.base import society_fields
from src.run_interface.scenarios.fields import Field

STEPS = 1000
DEFAULT_PLAYERS = 7
MIN_PLAYERS, MAX_PLAYERS = 2, 16
#src/commons_harvest/substrate.py, well_being.py and features.py (kept here so describing a scenario doesn't load their modules)
SUBSTRATES = ("open", "closed", "partnership")
WELL_BEING_MODES = ("wealth",)
SANCTION_MODES = ("attributed", "joint")
OBSERVATION_MODES = ("global", "view")
TEST_EPISODES = 100


class CommonsHarvest(MeltingPotScenario):
    name = "commons_harvest"
    description = ("Melting Pot's Commons Harvest: players eat apples that regrow only near other apples, and may zap each other "
                   "(needs requirements-meltingpot.txt)")
    TEST_EPISODES = TEST_EPISODES
    REPORT_PREFIX = "ch_"
    #output names carry the settings that aren't the defaults; checkpoint names every one but the players
    SETTINGS = (
        Setting("substrate", "substrate", "open", str, str),
        Setting("steps", "max_days", STEPS, lambda v: f"{v}steps", lambda v: f"{v}steps"),
        Setting("players", "num_agents", DEFAULT_PLAYERS, lambda v: f"{v}players"),
        Setting("zapping", "zapping", True, lambda v: "zapping-off", lambda v: "zapping-on" if v else "zapping-off"),
        Setting("well_being", "well_being", "wealth", str, lambda v: f"wb-{v}"),
        Setting("sanction_mode", "sanction", "attributed", str, lambda v: f"sanction-{v}"),
        Setting("observation", "observation", "global", lambda v: "view", lambda v: f"obs-{v}"),
    )

    @property
    def fields(self):
        return [
            Field("substrate", "str", "open", choices=SUBSTRATES, modes=("train",),
                  help="the map: open, closed (walled-off patches) or partnership (the closed map with one way in)", prompt="Substrate"),
            Field("steps", "int", STEPS, minimum=1, maximum=STEPS, modes=("train",), part="episodes", key="days",
                  help="steps in each episode (the substrate never ends one before 1000; a test's are its checkpoint's)",
                  prompt="Steps in each episode"),
            Field("players", "int", DEFAULT_PLAYERS, minimum=MIN_PLAYERS, maximum=MAX_PLAYERS, modes=("train",), part="society",
                  key="num_agents", help="players (the substrate's own is 7; a mixed society needs an even number)", prompt="Players"),
            Field("zapping", "bool", True, modes=("train",), help="the zap, as in the substrate (off: masked out)", prompt="Zapping"),
            Field("well_being", "str", "wealth", choices=WELL_BEING_MODES, modes=("train",),
                  help="the well-being the ethics principles use: wealth (apples eaten this episode)", prompt="Well-being"),
            Field("sanction_mode", "str", "attributed", choices=SANCTION_MODES, modes=("train",),
                  help="what the sanction reflects: attributed (the agent's own action) or joint", prompt="Sanction from"),
            Field("observation", "str", "global", choices=OBSERVATION_MODES, modes=("train",),
                  help="the spatial features observed: global, or only what is in view", prompt="Spatial features observed"),
            *society_fields(None)[:2],
        ]

    def rules(self, values, mode):
        problems = super().rules(values, mode)
        players = values.get("players")
        if mode == "train" and values.get("society_mix") == "heterogeneous" and isinstance(players, int) and players % 2:
            problems.append(f"--players {players}: half a mixed society is baseline, so it needs an even number of players")
        return problems

    def model_class(self):
        from src.commons_harvest.model import CommonsHarvestModel
        return CommonsHarvestModel

    def model_options(self, s):
        return {"substrate": s["substrate"], "zapping": s["zapping"], "well_being_mode": s["well_being"], "sanction_mode": s["sanction"],
                "observation_mode": s["observation"]}

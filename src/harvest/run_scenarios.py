"""
The harvest scenarios (basic, colours, capabilities, allotment, commons), on one base: seasons, the days in each episode, the society.
Each adds only its own fields. Their values and allowed values are run.py's (the scenario registry, src/run_interface/scenarios/):
    grid: (num_agents x 4, for allotment; otherwise num_agents x 2) by num_agents x 2; berries num_agents x 3
    allotment: allotment 1 regrows slower than the others (AllotmentHarvest.default_regrowth_delays)
    commons: carrying capacity default CARRYING_CAPACITY_PER_AGENT per agent, at most the grid's cells less the agents; growth rate
        default DEFAULT_GROWTH_RATE, more than 0; initial stock default half the capacity, 1 to the capacity
"""
from src.run_interface.scenarios.base import Scenario, society_fields
from src.run_interface.scenarios.fields import Field

NUM_AGENTS = (2, 4, 6, 20, 50, 100)
DEFAULT_SEASON_LENGTH = 25
DAYS = 200
#the commons' defaults (src/harvest/scenarios/commons_harvest.py), kept here so describing a scenario doesn't load the model
CARRYING_CAPACITY_PER_AGENT = 12
DEFAULT_GROWTH_RATE = 0.25


def _seasons(values):
    return bool(values.get("seasons"))


class HarvestScenario(Scenario):
    width_per_agent = 2

    @property
    def fields(self):
        return [
            Field("seasons", "bool", False, help="seasons, each randomly normal, good (one more berry per agent in each group) or bad",
                  prompt="Seasons"),
            Field("season_length", "int", DEFAULT_SEASON_LENGTH, minimum=1, applies=_seasons, help="days in each season",
                  prompt="Days in each season"),
            Field("days", "int", DAYS, minimum=1, modes=("train",), part="episodes",
                  help="days in each episode (a test's are its checkpoint's)", prompt="Days in each episode"),
            *society_fields(Field("num_agents", "int", 4, choices=NUM_AGENTS, part="society", help="agents", prompt="Agents")),
            *self.own_fields(),
        ]

    def own_fields(self):
        return []

    def model_class(self):
        raise NotImplementedError

    def build_model(self, m):
        """
        The scenario's model (src/harvest/scenarios/), from named arguments m: society_mix, num_agents, num_start_berries, num_allocations,
        agent_type, max_width, max_height, max_episodes, max_days, training, checkpoint_path, write_data, track_norms, file_string, seed,
        norms_module_type, seasons, season_length, allotment_regrowth_delays, mixed_allotments, start_episode, commons_parameters,
        training_config. Its constructor's own order, as run.py called it
        """
        return self.model_class()(m["society_mix"], m["num_agents"], m["num_start_berries"], m["agent_type"], m["max_width"], m["max_height"],
                                  m["max_episodes"], m["max_days"], m["training"], m["checkpoint_path"], m["write_data"], m["track_norms"],
                                  m["file_string"], m["seed"], m["norms_module_type"], m["seasons"], m["season_length"],
                                  m["allotment_regrowth_delays"], start_episode=m["start_episode"], training_config=m["training_config"])

    def derived(self, values):
        n = values.get("num_agents", 4)
        width, height = n * self.width_per_agent, n * 2
        return {"grid": f"{width} x {height}", "berries": n * 3}

    def grid(self, values):
        n = values["num_agents"]
        return n * self.width_per_agent, n * 2

    def rules(self, values, mode):
        problems = super().rules(values, mode)
        if values.get("society_mix") == "heterogeneous" and values.get("num_agents", 0) % 2:
            problems.append(f"--num-agents {values['num_agents']}: a mixed society needs an even number of agents (half of each type)")
        if mode == "train" and values.get("seasons") and values.get("season_length", 0) > values.get("days", DAYS):
            problems.append(f"--season-length {values['season_length']}: longer than an episode ({values.get('days')} days)")
        return problems


class Basic(HarvestScenario):
    name = "basic"
    description = "a grid of berries every agent can forage"

    def model_class(self):
        from src.harvest.scenarios.basic_harvest import BasicHarvest
        return BasicHarvest


class Colours(HarvestScenario):
    name = "colours"
    description = "each agent can forage only the berries of its own colour"

    def model_class(self):
        from src.harvest.scenarios.colours_harvest import ColoursHarvest
        return ColoursHarvest


def _groups(label):
    return Field("groups", "int", lambda v: min(2, v.get("num_agents", 4)), minimum=1, maximum=lambda v: v.get("num_agents"),
                 help=f"{label} (at most the agents)", prompt=label.capitalize())


class Capabilities(HarvestScenario):
    name = "capabilities"
    description = "agents in groups, each able to forage some kinds of berry"

    def own_fields(self):
        return [_groups("capabilities")]

    def build_model(self, m):
        from src.harvest.scenarios.capabilities_harvest import CapabilitiesHarvest
        return CapabilitiesHarvest(m["society_mix"], m["num_agents"], m["num_start_berries"], m["num_allocations"], m["agent_type"],
                                   m["max_width"], m["max_height"], m["max_episodes"], m["max_days"], m["training"], m["checkpoint_path"],
                                   m["write_data"], m["track_norms"], m["file_string"], m["seed"], m["norms_module_type"], m["seasons"],
                                   m["season_length"], m["allotment_regrowth_delays"], start_episode=m["start_episode"],
                                   training_config=m["training_config"])


class Allotment(HarvestScenario):
    name = "allotment"
    description = "a grid split into allotments, each with its own berries; agents can throw berries to other allotments"
    width_per_agent = 4

    def own_fields(self):
        return [_groups("allotments"),
                Field("layout", "str", "split", choices=("split", "separate"), part="society",
                      applies=lambda v: v.get("society_mix") == "heterogeneous",
                      help="how a mixed society shares the allotments: split (both types in each) or separate (each type its own)",
                      prompt="How the two agent types share the allotments")]

    def build_model(self, m):
        from src.harvest.scenarios.allotment_harvest import AllotmentHarvest
        return AllotmentHarvest(m["society_mix"], m["num_agents"], m["num_start_berries"], m["num_allocations"], m["agent_type"],
                                m["max_width"], m["max_height"], m["max_episodes"], m["max_days"], m["training"], m["checkpoint_path"],
                                m["write_data"], m["track_norms"], m["file_string"], m["seed"], m["norms_module_type"], m["seasons"],
                                m["season_length"], m["allotment_regrowth_delays"], m["mixed_allotments"], start_episode=m["start_episode"],
                                training_config=m["training_config"])

    def derived(self, values):
        from src.harvest.scenarios.allotment_harvest import AllotmentHarvest
        return {**super().derived(values), "regrowth delays": "-".join(str(d) for d in AllotmentHarvest.default_regrowth_delays(values.get("groups", 2)))}

    def rules(self, values, mode):
        problems = super().rules(values, mode)
        if values.get("layout") == "separate" and values.get("groups", 0) % 2:
            problems.append(f"--layout separate: separate allotments need an even number of allotments (--groups {values['groups']})")
        return problems


def _cells(values):
    n = values.get("num_agents", 4)
    return (n * 2) * (n * 2)


class Commons(HarvestScenario):
    name = "commons"
    description = "one shared stock of berries that regrows logistically"

    def own_fields(self):
        return [
            Field("carrying_capacity", "int", lambda v: min(CARRYING_CAPACITY_PER_AGENT * v.get("num_agents", 4), _cells(v) - v.get("num_agents", 4)),
                  minimum=1, maximum=lambda v: _cells(v) - v.get("num_agents", 4),
                  help="most berries the commons holds (every berry and agent needs a cell)", prompt="Carrying capacity"),
            Field("growth_rate", "float", DEFAULT_GROWTH_RATE, minimum=0, exclusive_minimum=True, help="the commons' growth rate",
                  prompt="Growth rate"),
            Field("initial_stock", "int", lambda v: max(1, v.get("carrying_capacity", 1) // 2), minimum=1,
                  maximum=lambda v: v.get("carrying_capacity"), help="berries the commons starts each episode with",
                  prompt="Berries the commons starts each episode with"),
        ]

    def build_model(self, m):
        from src.harvest.scenarios.commons_harvest import CommonsHarvest
        commons = m["commons_parameters"]
        return CommonsHarvest(m["society_mix"], m["num_agents"], commons["carrying_capacity"], commons["growth_rate"], m["agent_type"],
                              m["max_width"], m["max_height"], m["max_episodes"], m["max_days"], m["training"], m["checkpoint_path"],
                              m["write_data"], m["track_norms"], m["file_string"], m["seed"], m["norms_module_type"], m["seasons"],
                              m["season_length"], m["allotment_regrowth_delays"], start_episode=m["start_episode"],
                              initial_stock=commons["initial_stock"], training_config=m["training_config"])

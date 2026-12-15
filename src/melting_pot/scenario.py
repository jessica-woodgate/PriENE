"""
A Melting Pot scenario's registry entry (src/run_interface/scenarios/): its fields and, declared once beside them, its settings (what a
checkpoint records, src/checkpoints.py's settings.json) and how they name its runs. Every Melting Pot scenario's names have one form:
    output files -- [train_]<scenario>[_<setting>...][_mixed]_<agent type>, with only the settings that aren't their defaults
    condition -- the same without train_ and the agent type, then the training config's name if it has one
    checkpoint -- <scenario>_<every setting that changes what is learned>[_mixed]_seed<seed> (the players are the folder inside it)
A test takes its settings from its checkpoint (fields_from_settings).
"""
from dataclasses import dataclass

from ..run_interface.scenarios.base import Scenario


@dataclass(frozen=True)
class Setting:
    field: str                      # the registry field it comes from
    key: str                        # its key in the recorded settings
    default: object                 # the field's default
    file_part: object = None        # value -> its part of the output name when it isn't the default (None: not named)
    checkpoint_part: object = None  # value -> its part of the checkpoint name (None: not named, e.g. the players)


class MeltingPotScenario(Scenario):
    """
    Subclasses set name, description, SETTINGS (in the order settings are recorded), TEST_EPISODES, REPORT_PREFIX and model_class(); the
    fields of every SETTINGS entry are theirs. steps (part episodes, key days) and players (part society, key num_agents) are every Melting
    Pot scenario's
    """
    SETTINGS = ()
    TEST_EPISODES = 100
    REPORT_PREFIX = None

    @property
    def environment(self):
        """The environment the scenario's runs are analysed and swept as (src/data_analysis/environments/, src/sweep/environments/)"""
        return self.name

    def model_class(self):
        raise NotImplementedError

    def settings(self, config):
        """A RunConfig's settings, as recorded beside its checkpoint (and naming its outputs)"""
        settings = {"scenario": self.name}
        for s in self.SETTINGS:
            f = self.field(s.field)
            if f.part == "episodes":
                value = getattr(config.episodes, f.key) or config.scenario.get(s.field, s.default)
            elif f.part == "society":
                value = getattr(config.society, f.key)
            else:
                value = config.scenario.get(s.field, s.default)
            settings[s.key] = value
        return settings

    def fields_from_settings(self, settings):
        """The fields recorded settings give (a test's, from its checkpoint; a run.json's)"""
        return {s.field: settings[s.key] for s in self.SETTINGS}

    def file_string(self, training, settings, society_mix, agent_type):
        """Output name of a run, e.g. train_fruit_market_grappling-off_utilitarian"""
        parts = [self.name]
        for s in self.SETTINGS:
            if s.file_part is not None and settings[s.key] != s.default:
                parts.append(s.file_part(settings[s.key]))
        if society_mix != "homogeneous":
            parts.append("mixed")
        return ("train_" if training else "")+"_".join(parts)+"_"+agent_type

    def condition(self, settings, society_mix, config_name=None):
        """A run's condition, as its run folder names it: its settings, then its training config's name if it has one"""
        return self.file_string(False, settings, society_mix, "x")[:-len("_x")] + (f"_{config_name}" if config_name else "")

    def checkpoint_name(self, settings, seed, society_mix="homogeneous"):
        """Name of a training run's checkpoint folder, from every setting that changes what is learned"""
        parts = [self.name] + [s.checkpoint_part(settings[s.key]) for s in self.SETTINGS if s.checkpoint_part is not None]
        if society_mix != "homogeneous":
            parts.append("mixed")
        parts.append(f"seed{seed}")
        return "_".join(parts)

    def model_options(self, settings):
        """The model's keyword arguments from settings, beyond the ones every model takes (default: none)"""
        return {}

    def build_model(self, m):
        """The scenario's model from named arguments m (src/run_interface/execute.py's execute_melting_pot)"""
        s = m["settings"]
        return self.model_class()(m["society_mix"], s["num_agents"], m["agent_type"], m["max_episodes"], s["max_days"], m["training"],
                                  m["checkpoint_path"], m["write_data"], m["track_norms"], m["file_string"], m["seed"], m["norms_module_type"],
                                  m["start_episode"], training_config=m["training_config"], write_agent_report=m.get("write_agent_report", True),
                                  **self.model_options(s))


def is_melting_pot(scenario):
    return isinstance(scenario, MeltingPotScenario)

"""
Every name a run has (docs/run_interface.md §2.9), from a RunConfig: its output files' name, its training checkpoint's name, its
run-folder condition and its run folder. Today's exact forms, including the historical ones (seasons<length>
in checkpoint names against _seasons and len<length> in conditions, regrow<delays> in checkpoint names only, K<capacity>_r<rate>_R0<stock>
for the commons), are kept, so every existing checkpoint, run folder and output is found again, apart from allotment's made between 24
Nov and 7 Dec 2026, which have _throwbetween (dropped, as agents can always throw between allotments).

The functions taking settings (scenario_file_string, harvest_condition, training_checkpoint_name, fruit_market_checkpoint_name,
output_file_string, fruit_market_file_string) are the ones run.py, the former src/run_naming.py and src/checkpoints.py had; they now
live here alone (src/checkpoints.py imports them).
"""
import os

FRUIT_MARKET_STEPS = 1000
FRUIT_MARKET_PLAYERS = 16


# --- names from settings (run.py's, the former src/run_naming.py's and src/checkpoints.py's, unchanged) ---

def scenario_file_string(scenario, seasons, allotment_regrowth_delays=None, mixed_allotments="split", society_mix="homogeneous"):
    """
    scenario part of output filenames; options that are on are added after the scenario so runs don't overwrite each other. (Allotment
    runs made between 24 Nov and 7 Dec 2026 have "_throwbetween" after this part; agents can always throw between allotments, so it was
    dropped)
    """
    file_scenario = scenario
    if seasons:
        file_scenario += "_seasons"
    if allotment_regrowth_delays is not None:
        file_scenario += "_regrow" + "-".join(str(delay) for delay in allotment_regrowth_delays)
    if society_mix != "homogeneous":
        file_scenario += "_mixed"
        if scenario == "allotment" and mixed_allotments == "separate":
            file_scenario += "_separate"
    return file_scenario


def harvest_condition(scenario, seasons, season_length, num_allocations, mixed_allotments, society_mix, num_agents, max_days,
                      commons_parameters=None, config_name=None):
    """
    A harvest run's condition, as its folder (--output-root) names it: the scenario and its options, e.g. colours_seasons_len25_4agents_200days
    """
    parts = [scenario_file_string(scenario, seasons, None, mixed_allotments, society_mix)]
    if seasons:
        parts.append(f"len{season_length}")
    if scenario in ["allotment", "capabilities"]:
        parts.append(f"{num_allocations}groups")
    if commons_parameters:
        parts.append(f"K{commons_parameters['carrying_capacity']}_r{commons_parameters['growth_rate']}_R0{commons_parameters['initial_stock']}")
    parts += [f"{num_agents}agents", f"{max_days}days"]
    if config_name:
        parts.append(config_name)
    return "_".join(parts)


def training_checkpoint_name(scenario, seasons, season_length, num_allocations, allotment_regrowth_delays, max_days, seed,
                             society_mix="homogeneous", mixed_allotments="split", commons_parameters=None, config_name=None):
    """
    Name of a training run's checkpoint folder, from every setting that changes what is learned (the number of agents is the
    folder inside it), e.g. allotment_seasons25_2allotments_regrow0-2_200days_seed42, or with a mixed society
    allotment_2allotments_regrow0-2_mixed-separate_200days_seed42, or commons_K48_r0.25_R024_200days_seed42 (allotment checkpoints
    trained between 24 Nov and 7 Dec 2026 have "_throwbetween" after the delays)
    config_name -- the name of the training config file the run uses, when it isn't the scenario's own (e.g. basic_200days_seed42_R2
        for configs/training/R2.yaml); None for the scenario's own
    allotment_regrowth_delays -- the delays the allotments regrow with (AllotmentHarvest.default_regrowth_delays when none are chosen);
        only used, and needed, for the allotment scenario
    commons_parameters -- dict of the commons' carrying_capacity, growth_rate and initial_stock; only used, and needed, for the commons scenario
    """
    parts = [scenario]
    if seasons:
        parts.append(f"seasons{season_length}")
    if scenario == "commons":
        if commons_parameters is None:
            raise ValueError("a commons checkpoint name needs the commons' carrying capacity, growth rate and initial stock")
        parts += [f"K{commons_parameters['carrying_capacity']}", f"r{commons_parameters['growth_rate']}", f"R0{commons_parameters['initial_stock']}"]
    if scenario == "capabilities":
        parts.append(f"{num_allocations}capabilities")
    elif scenario == "allotment":
        if allotment_regrowth_delays is None:
            raise ValueError("an allotment checkpoint name needs the regrowth delays its allotments use")
        parts += [f"{num_allocations}allotments", "regrow" + "-".join(str(delay) for delay in allotment_regrowth_delays)]
    if society_mix != "homogeneous":
        parts.append("mixed-separate" if scenario == "allotment" and mixed_allotments == "separate" else "mixed")
    parts += [f"{max_days}days", f"seed{seed}"]
    if config_name is not None:
        parts.append(config_name)
    return "_".join(parts)


def fruit_market_checkpoint_name(max_days, grappling, well_being, sanction, observation, seed, society_mix="homogeneous"):
    """
    Name of a Fruit Market training run's checkpoint folder, from every setting that changes what is learned (the number of players is
    the folder inside it), e.g. fruit_market_1000steps_grappling-on_wb-need_sanction-attributed_obs-global_seed42
    """
    parts = ["fruit_market", f"{max_days}steps", "grappling-on" if grappling else "grappling-off", f"wb-{well_being}", f"sanction-{sanction}",
             f"obs-{observation}"]
    if society_mix != "homogeneous":
        parts.append("mixed")
    parts.append(f"seed{seed}")
    return "_".join(parts)


def output_file_string(training, scenario, seasons, allotment_regrowth_delays, mixed_allotments, society_mix, agent_type):
    #training outputs are named apart from testing outputs, so testing the same scenario doesn't clash with them
    return ("train_" if training else "")+scenario_file_string(scenario, seasons, allotment_regrowth_delays, mixed_allotments, society_mix)+"_"+agent_type


def fruit_market_file_string(training, settings, society_mix, agent_type):
    """
    Output name of a Fruit Market run: fruit_market, then any setting that isn't the default (docs/fruit_market_design.md §10), the mix
    and the agent type, e.g. train_fruit_market_grappling-off_utilitarian
    """
    parts = ["fruit_market"]
    if settings["max_days"] != FRUIT_MARKET_STEPS:
        parts.append(f"{settings['max_days']}steps")
    if settings["num_agents"] != FRUIT_MARKET_PLAYERS:
        parts.append(f"{settings['num_agents']}players")
    if not settings["grappling"]:
        parts.append("grappling-off")
    for key, default in [("well_being", "need"), ("sanction", "attributed")]:
        if settings[key] != default:
            parts.append(settings[key])
    if settings["observation"] != "global":
        parts.append("view")
    if society_mix != "homogeneous":
        parts.append("mixed")
    return ("train_" if training else "")+"_".join(parts)+"_"+agent_type


# --- names from a RunConfig ---

def _harvest(config):
    s = config.scenario
    return {"scenario": s.name, "seasons": bool(s.get("seasons")), "season_length": s.get("season_length", 25),
            "num_allocations": s.get("groups", 1) if s.name in ("allotment", "capabilities") else 1,
            "mixed_allotments": config.society.layout, "society_mix": config.society.mix, "num_agents": config.society.num_agents,
            "max_days": config.episodes.days,
            "commons_parameters": ({k: s.get(k) for k in ("carrying_capacity", "growth_rate", "initial_stock")} if s.name == "commons" else None)}


def fruit_market_condition(settings, society_mix, config_name=None):
    """A Fruit Market run's condition, as its run folder names it: its settings, then its training config's name if it has one"""
    return fruit_market_file_string(False, settings, society_mix, "x")[:-len("_x")] + (f"_{config_name}" if config_name else "")


def fruit_market_settings(config):
    """A Fruit Market RunConfig's settings, as run.py records them beside its checkpoint (and names its outputs from)"""
    s = config.scenario
    return {"scenario": "fruit_market", "max_days": config.episodes.days or s.get("steps", FRUIT_MARKET_STEPS),
            "num_agents": config.society.num_agents, "grappling": s.get("grappling", True), "well_being": s.get("well_being", "need"),
            "sanction": s.get("sanction_mode", "attributed"), "observation": s.get("observation", "global")}


def default_regrowth_delays(num_allotments):
    from src.harvest.scenarios.allotment_harvest import AllotmentHarvest
    return AllotmentHarvest.default_regrowth_delays(num_allotments)


def file_string(config, agent_type):
    """A run's output files' name for agent_type (e.g. train_allotment_seasons_maximin): its reports are
    model_episode_reports_<name>.csv"""
    training = config.mode == "train"
    if config.scenario.name == "fruit_market":
        return fruit_market_file_string(training, fruit_market_settings(config), config.society.mix, agent_type)
    h = _harvest(config)
    return output_file_string(training, h["scenario"], h["seasons"], None, h["mixed_allotments"], h["society_mix"], agent_type)


def checkpoint_name(config, config_name=None):
    """A training run's checkpoint folder's name (in data/model_variables/trained/, outside a run folder)"""
    if config.scenario.name == "fruit_market":
        settings = fruit_market_settings(config)
        return fruit_market_checkpoint_name(settings["max_days"], settings["grappling"], settings["well_being"], settings["sanction"],
                                            settings["observation"], config.seeds.training, config.society.mix)
    h = _harvest(config)
    delays = default_regrowth_delays(h["num_allocations"]) if h["scenario"] == "allotment" else None
    return training_checkpoint_name(h["scenario"], h["seasons"], h["season_length"], h["num_allocations"], delays, h["max_days"],
                                    config.seeds.training, h["society_mix"], h["mixed_allotments"], h["commons_parameters"], config_name)


def condition(config, config_name=None):
    """A run's condition, as its run folder (--output-root) names it"""
    if config.scenario.name == "fruit_market":
        return fruit_market_condition(fruit_market_settings(config), config.society.mix, config_name)
    h = _harvest(config)
    return harvest_condition(h["scenario"], h["seasons"], h["season_length"], h["num_allocations"], h["mixed_allotments"], h["society_mix"],
                             h["num_agents"], h["max_days"], h["commons_parameters"], config_name)


ADHOC = "adhoc"


def environment_of(scenario_name):
    """The environment a scenario belongs to: fruit_market, or harvest (its five scenarios)"""
    return "fruit_market" if scenario_name == "fruit_market" else "harvest"


def in_a_run_folder(config):
    """
    The config with its run folder (docs/data_layout.md): as given (--run-folder, or --output-root and --experiment), else
    runs/<environment>/<environment>_adhoc/ under the current directory
    """
    import dataclasses
    if config.folder.run_folder is not None or config.folder.output_root is not None:
        return config
    environment = environment_of(config.scenario.name)
    folder = dataclasses.replace(config.folder, output_root=os.path.abspath(os.path.join("runs", environment)),
                                 experiment=f"{environment}_{ADHOC}")
    return dataclasses.replace(config, folder=folder)


def run_folder(config, agent_type, config_name=None):
    """A run's own folder: the one named outright (--run-folder), or <output_root>/<experiment>/<mode>/<condition>/<seed label>/<type>"""
    from src.run_record import run_folder as folder_of
    if config.folder.run_folder is not None:
        return config.folder.run_folder
    if config.folder.output_root is None:
        return None
    seed_label = f"seed_{config.seeds.training}" if config.mode == "train" else f"train_seed_{config.seeds.training}"
    return folder_of(config.folder.output_root, config.folder.experiment, config.mode, condition(config, config_name), agent_type, seed_label)


def given_training_config(config):
    """The training config a run is given, a file (--training-config) or composed parts (--learning, --rewards, --sanction); else None"""
    from src import training_config as tc
    ref = config.training
    if ref.path:
        #a relative path is the repository's (tc.repo_path), as everywhere
        return tc.load(ref.path)
    if ref.learning:
        sanction = tc.number_or_path(ref.sanction)
        return tc.compose(tc.read_part("learning", ref.learning), tc.read_part("rewards", ref.rewards) if ref.rewards else None,
                          tc.read_part("sanction", sanction) if sanction is not None else None)
    return None


def on_complete(config, folder, continue_run=None):
    """
    What relaunching a complete run does (execute.enter_run_folder does it, and the summary's "will" says it): "continue (not converged)"
    for training until converged that hasn't; "continue (short of budget)" for other training (not adhoc) short of its budget
    (short_of_budget); for a direct (adhoc) training run, "continue" or "nothing" as --continue says, else "ask";
    "rerun" for a direct test run (its earlier outputs moved aside); otherwise "nothing"
    """
    from src.convergence import training_finished
    adhoc = config.folder.experiment.endswith("_" + ADHOC)
    if config.mode == "train" and config.training_options.until_converged and not training_finished(folder):
        return "continue (not converged)"
    if config.mode == "train" and adhoc:
        return {True: "continue", False: "nothing", None: "ask"}[None if continue_run is None else bool(continue_run)]
    if config.mode == "test" and adhoc:
        return "rerun"
    if config.mode == "train" and not config.training_options.until_converged and short_of_budget(config, folder):
        return "continue (short of budget)"
    return "nothing"


def short_of_budget(config, folder):
    """
    Whether a complete training run with a budget (its training config's max_training_episodes) finished fewer episodes than it: until
    9 Dec 2026 a budgeted run stopped when exploration reached its floor (execute.keeps_training), e.g. Fruit Market's sweep runs
    """
    from src import training_config as tc
    from src.checkpoints import finished_episode
    training = given_training_config(config) or tc.for_scenario(config.scenario.name)
    episode = finished_episode(os.path.join(folder, ""), None)
    return training.max_training_episodes is not None and episode is not None and episode < training.max_training_episodes


def config_name(config):
    """
    The training config's name as names carry it (the file's name without its extension), or None: a training run's, unless its config
    is the scenario's own; a test run's only when a config is given (and isn't the scenario's own), as run.py names them
    """
    from src import training_config as tc
    name_path = config.training.path or config.training.learning
    if config.mode == "test" and name_path is None:
        return None
    given = given_training_config(config)
    if config.scenario.name == "fruit_market":
        #named only when given and not Fruit Market's own (configs/training/fruit_market.yaml)
        return None if given is None or given == tc.for_scenario("fruit_market") else tc.config_name(name_path)
    training_config = given if given is not None else tc.for_scenario(config.scenario.name)
    return None if training_config == tc.DEFAULT else tc.config_name(name_path or tc.scenario_config_path(config.scenario.name))

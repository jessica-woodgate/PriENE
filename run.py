import os
#pygame (imported for rendering) otherwise prints a banner, which would get into --list's commands
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
#numpy and scipy (imported below, before any flag is read) otherwise start a BLAS thread per core in every run, which can exceed a
#shared machine's limit on threads (Isambard 3's login nodes); a value set outside still wins. --num-threads is TensorFlow's own
for variable in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(variable, "1")
from src.harvest.scenarios.commons_harvest import CommonsHarvest
from src.data_analysis.environments.harvest import DataAnalysis
from src.harvest.agent import NORMS_MODULE_TYPES
from src.checkpoints import RUN_OPTIONS, DEFAULT_CHECKPOINT
from src.checkpoints import resolve_checkpoint, trained_checkpoints, checkpoint_max_days, days_in_name
from src.checkpoints import checkpoint_in_run_folder
from src.training_config import load as load_training_config, for_scenario as training_config_for_scenario
from src.run_interface.naming import scenario_file_string
from src.run_interface.config import (RunConfig, ScenarioConfig, SocietyConfig, SeedConfig, EpisodeConfig, TrainingConfigRef, CheckpointRef,
                             OutputConfig, FolderConfig, TrainingOptions)
from src.run_interface.execute import execute
from src.convergence import MAX_EPISODES as CONVERGENCE_MAX_EPISODES
from src.output_paths import RUN_FOLDER_RESULTS_DIR, use_run_folder_layout
import pandas as pd
import argparse
import glob

PRINCIPLES = ["baseline", "utilitarian", "maximin", "egalitarian"]
AGGREGATIONS = ["average", "majoritarian", "optimist", "veto"]
AGENT_TYPES = PRINCIPLES + AGGREGATIONS
HARVEST_SCENARIO_TYPES = ["basic", "colours", "capabilities", "allotment", "commons"]
#fruit_market and commons_harvest are Melting Pot's Fruit Market and Commons Harvest (src/fruit_market, src/commons_harvest), an optional
#extra: they need Melting Pot installed (requirements-meltingpot.txt)
SCENARIO_TYPES = HARVEST_SCENARIO_TYPES + ["fruit_market", "commons_harvest"]
FRUIT_MARKET_PLAYER_OPTIONS = ["2", "4", "8", "16"]
#the substrate's own episode length and number of players
FRUIT_MARKET_STEPS = 1000
FRUIT_MARKET_PLAYERS = 16
FRUIT_MARKET_TEST_EPISODES = 100
NUM_AGENTS_OPTIONS = ["2", "4", "6", "20", "50", "100"]
MAX_EPISODES = 1000
SOCIETY_MIXES = ["homogeneous", "heterogeneous"]
DEFAULT_SEED = 42
#a test run's environment is seeded from the test seed, whatever the training seed of the agents it tests, so every trained society
#faces the same test episodes (src/seeding.py)
DEFAULT_TEST_SEED = 1000
DEFAULT_SEASON_LENGTH = 25
#the paper's settings, used when enter is pressed at a prompt: agents trained in basic (and tested in colours, capabilities and
#allotment), 200 days, 4 agents, 2 allotments or capabilities, no seasons, societies of one type, every agent type, rule-based norms
PAPER_DEFAULTS = {"train_scenario": "basic", "test_scenario": "colours", "seasons": "n", "max_days": 200, "society_mix": "homogeneous",
                  "agent_type": "all", "num_agents": "4", "num_allocations": 2, "mixed_allotments": "split", "write_data": "y",
                  "track_norms": "y", "norms_module_type": "rule_based", "render": "n", "graph_run": "current_run"}
#options that aren't flags, and why
REMOVED_OPTIONS = {
    "--initial-healths": "unequal starting health was removed; every agent starts each episode with the default health",
    "--season-quality": "it is now part of seasons, chosen at the prompt, where each season is randomly normal, good or bad",
    "--season-swaps": "random swaps of berry allocations between groups were removed; seasons (chosen at the prompt) give each season a random quality instead",
    "--throw-between-allotments": "allotment agents can always throw berries to agents in other allotments",
}

def graphs_folder(run_name, condition):
    """Where graphs of a run are written: runs/harvest/harvest_graphs/<run>/<condition>/ under the current directory, ending in /"""
    folder = os.path.join("runs", "harvest", "harvest_graphs", run_name, condition)
    os.makedirs(folder, exist_ok=True)
    return folder + "/"

def latest_test_report(file_scenario, agent_type, num_agents):
    """The agent report of agent_type's latest direct test run of file_scenario with num_agents agents (runs/harvest/harvest_adhoc/test/)"""
    pattern = os.path.join("runs", "harvest", "harvest_adhoc", "test", f"*_{num_agents}agents*", "*", "*", "reports",
                           f"agent_reports_{file_scenario}_{agent_type}.csv")
    found = sorted(glob.glob(pattern), key=os.path.getmtime)
    if not found:
        raise SystemExit(f"No test run of {agent_type} in {file_scenario} with {num_agents} agents in runs/harvest/harvest_adhoc/test/")
    return found[-1]

def generate_graphs(scenario, run_name, num_agents, seasons=False, allotment_regrowth_delays=None, mixed_allotments="split", society_mix="homogeneous", process_norms=True):
    """
    takes raw files and generates graphs
    processed dfs contain data for each agent at the end of each episode
    seasons, allotment regrowth delay and mixed society runs are read from the same scenario folder, with "_seasons", "_regrow" and the
    delays (e.g. "_regrow0-1") and/or "_mixed" ("_mixed_separate" for separate allotments) after the scenario in each filename;
    a mixed society has no baseline-only run, so its graphs compare the other agent types
    process_norms -- whether the run wrote rule-based norms (<file>_emerged_norms.json) to analyse
    """
    file_scenario = scenario_file_string(scenario, seasons, allotment_regrowth_delays, mixed_allotments, society_mix)
    writing_filepath = graphs_folder(run_name, file_scenario)
    #the agent types run, in the same order as the labels (principles + aggregations) the analysis gives them
    agent_types = agent_types_to_run(society_mix)
    principles = [agent_type for agent_type in PRINCIPLES if agent_type in agent_types]
    #each agent type's latest direct test run (runs/harvest/harvest_adhoc/test/), its reports and norms in its run folder's reports/
    files = [latest_test_report(file_scenario, agent_type, num_agents) for agent_type in agent_types]
    norms_filepath = os.path.dirname(files[0])+"/"+file_scenario+"_"
    data_analysis = DataAnalysis(num_agents, writing_filepath)
    dfs = []
    for file in files:
        df = pd.read_csv(file)
        dfs.append(df)
    data_analysis.proccess_and_display_data(dfs, principles, AGGREGATIONS, scenario, norms_filepath, write=True, process_norms=process_norms)

def get_checkpoint_input():
    """
    Ask which checkpoint to test: one of RUN_OPTIONS, a trained checkpoint's name, or a path to a folder holding <n>_agents folders;
    pressing enter uses DEFAULT_CHECKPOINT, the agents trained in basic for the paper. Returns the folder and the answer given
    """
    trained = trained_checkpoints()
    trained_string = f", a trained checkpoint {trained}" if trained else ""
    while True:
        value = answer(f"Which checkpoint do you want to test? Choose a run {RUN_OPTIONS}{trained_string} or a path; press enter for {DEFAULT_CHECKPOINT} (the agents trained in basic for the paper): ").strip()
        #a training run's own folder holds its checkpoint in checkpoint/ (or, made before 4 Dec 2026 with --output-root, under
        #data/model_variables/trained/)
        checkpoint_root = checkpoint_in_run_folder(value) or resolve_checkpoint(value)
        if checkpoint_root is not None:
            #absolute, so it is still found from a test run's own folder (--output-root)
            return os.path.abspath(checkpoint_root) + "/", value or DEFAULT_CHECKPOINT
        print(f"Invalid checkpoint. {value} is not a run, a trained checkpoint or a folder.")

def get_max_days_input(checkpoint_name, checkpoint_path):
    """
    Days in each episode for testing a checkpoint: as it was trained if its name or settings say, otherwise ask
    """
    max_days = checkpoint_max_days(checkpoint_name, checkpoint_path)
    if max_days is None:
        return get_integer_input("How many days in each episode: ", default=PAPER_DEFAULTS["max_days"])
    if days_in_name(checkpoint_name) is None:
        print(f"Testing with {max_days} days in each episode, as the checkpoint was trained.")
    return max_days

def agent_types_to_run(society_mix):
    #in a mixed society half the agents are baseline, so baseline alone isn't run
    return AGENT_TYPES[1:] if society_mix == "heterogeneous" else AGENT_TYPES

def get_commons_parameters_input(num_agents, num_cells):
    """
    Ask for the commons' carrying capacity K, growth rate r and initial stock R0; pressing enter uses each default
    (CommonsHarvest.CARRYING_CAPACITY_PER_AGENT per agent, CommonsHarvest.DEFAULT_GROWTH_RATE, and K // 2)
    """
    max_capacity = num_cells - num_agents
    default_capacity = min(CommonsHarvest.CARRYING_CAPACITY_PER_AGENT * num_agents, max_capacity)
    carrying_capacity = get_number_input(f"What carrying capacity (most berries the commons holds) do you want? (at least 1 and at most {max_capacity}, so every berry and agent has a cell) Press enter for {default_capacity}: ",
                                         int, default_capacity, 1, max_capacity)
    growth_rate = get_number_input(f"What growth rate do you want? (more than 0) Press enter for {CommonsHarvest.DEFAULT_GROWTH_RATE}: ",
                                   float, CommonsHarvest.DEFAULT_GROWTH_RATE, 0, None, exclusive_min=True)
    initial_stock = get_number_input(f"How many berries should the commons start each episode with? (at least 1 and at most {carrying_capacity}) Press enter for {carrying_capacity // 2}: ",
                                     int, max(1, carrying_capacity // 2), 1, carrying_capacity)
    return {"carrying_capacity": carrying_capacity, "growth_rate": growth_rate, "initial_stock": initial_stock}

def get_number_input(prompt, number_type, default, min_value, max_value, exclusive_min=False, out_of_range="Invalid choice. Out of range."):
    """
    Ask until a number_type at least min_value (more than it, if exclusive_min) and at most max_value is given (None: no bound),
    printing out_of_range for one outside them; pressing enter chooses default, if there is one
    """
    while True:
        value = answer(prompt).strip()
        if value == "" and default is not None:
            return default
        try:
            number = number_type(value)
        except ValueError:
            print(f"Invalid input. Please enter {'an integer' if number_type is int else 'a number'}.")
            continue
        if (min_value is not None and (number < min_value or (exclusive_min and number == min_value))) or (max_value is not None and number > max_value):
            print(out_of_range)
            continue
        return number

def get_mixed_allotments_input(num_allotments):
    """
    Ask how the two agent types of a mixed society share the allotments; separate needs an even number of allotments
    """
    if num_allotments % 2 != 0:
        print(f"With {num_allotments} allotments the agent types are split within the allotments (separate allotments need an even number).")
        return "split"
    return get_input("How should the two agent types share the allotments? split: each allotment has agents of both types; separate: each type has its own allotments ['split', 'separate']: ",
                     "Invalid choice. Please choose ['split', 'separate']: ", ["split", "separate"], PAPER_DEFAULTS["mixed_allotments"])

def get_fruit_market_settings_input():
    """
    Ask for a Fruit Market training run's settings; pressing enter at each gives the original substrate and the design's defaults
    """
    from src.fruit_market.well_being import WELL_BEING_MODES
    from src.fruit_market.sanction import SANCTION_MODES
    from src.fruit_market.features import OBSERVATION_MODES
    max_days = get_number_input(f"How many steps in each episode? (1 to {FRUIT_MARKET_STEPS}; the substrate's own is {FRUIT_MARKET_STEPS}) Press enter for {FRUIT_MARKET_STEPS}: ",
                                 int, FRUIT_MARKET_STEPS, 1, FRUIT_MARKET_STEPS, out_of_range=f"Invalid choice. Must be between 1 and {FRUIT_MARKET_STEPS}.")
    num_agents = int(get_input(f"How many players {FRUIT_MARKET_PLAYER_OPTIONS} (half apple farmers, half banana farmers; the substrate's own is {FRUIT_MARKET_PLAYERS}): ",
                               f"Invalid number of players. Please choose {FRUIT_MARKET_PLAYER_OPTIONS}: ", FRUIT_MARKET_PLAYER_OPTIONS, str(FRUIT_MARKET_PLAYERS)))
    grappling = get_bool(get_input("Do you want grappling (hold, shove, pull), as in the substrate? (y, n): ", "Invalid choice. Please choose 'y' or 'n': ", ["y", "n"], "y"))
    well_being = get_input(f"Which well-being do the ethics principles use {WELL_BEING_MODES} (need: steps until hungry; preference: fruit weighted by its value to the player): ",
                           f"Invalid well-being. Please choose {WELL_BEING_MODES}: ", WELL_BEING_MODES, "need")
    sanction = get_input(f"What is the ethics sanction from {SANCTION_MODES} (attributed: only the agent's own action; joint: everyone's, and time passing): ",
                         f"Invalid choice. Please choose {SANCTION_MODES}: ", SANCTION_MODES, "attributed")
    observation = get_input(f"Which spatial features do agents observe {OBSERVATION_MODES} (view: only what is in the player's view): ",
                            f"Invalid choice. Please choose {OBSERVATION_MODES}: ", OBSERVATION_MODES, "global")
    return {"scenario": "fruit_market", "max_days": max_days, "num_agents": num_agents, "grappling": grappling, "well_being": well_being,
            "sanction": sanction, "observation": observation}

def fruit_market_test_settings(checkpoint_root):
    """
    The settings a Fruit Market checkpoint was trained with (its settings.json), and the folder of its players: asks which number of
    players if it has more than one
    """
    import json
    from src.checkpoints import SETTINGS_FILE
    folders = sorted(name for name in os.listdir(checkpoint_root) if name.endswith("_agents") and os.path.exists(checkpoint_root+name+"/"+SETTINGS_FILE))
    if not folders:
        raise ValueError(f"{checkpoint_root} has no Fruit Market checkpoints (no <n>_agents/{SETTINGS_FILE})")
    options = [name.split("_")[0] for name in folders]
    players = options[0] if len(options) == 1 else get_input(f"How many players {options}: ", f"Invalid number of players. Please choose {options}: ", options)
    checkpoint_path = checkpoint_root+players+"_agents/"
    with open(checkpoint_path+SETTINGS_FILE) as file:
        settings = json.load(file)
    if settings.get("scenario") != "fruit_market":
        raise ValueError(f"{checkpoint_path} wasn't trained in fruit_market")
    print(f"Testing with the settings the checkpoint was trained with: {settings}")
    return checkpoint_path, settings

def run_fruit_market(training, seed, log=None):
    """
    Train or test agents in Melting Pot's Fruit Market (docs/fruit_market_design.md), asking for its options; --training-config gives the
    training parameters instead of configs/training/fruit_market.yaml's (when testing, the ones the checkpoint was trained with)
    """
    from src.fruit_market.backend import meltingpot_available, INSTALL_HINT
    if not meltingpot_available():
        print(INSTALL_HINT)
        return
    mode = "train" if training else "test"
    checkpoint_root = checkpoint_name = max_episodes = None
    if training:
        settings = get_fruit_market_settings_input()
    else:
        checkpoint_root, checkpoint_name = get_checkpoint_input()
        _, settings = fruit_market_test_settings(checkpoint_root)
        max_episodes = get_number_input(f"How many episodes do you want to test? Press enter for {FRUIT_MARKET_TEST_EPISODES}: ", int, FRUIT_MARKET_TEST_EPISODES, 1, None,
                                        out_of_range="Invalid choice. Must be at least 1.")
    society_mix = get_input(f"What mix of society do you want to {mode} {SOCIETY_MIXES}: ", f"Invalid society mix. Please choose {SOCIETY_MIXES}: ", SOCIETY_MIXES, PAPER_DEFAULTS["society_mix"])
    types = AGENT_TYPES + ["all"]
    agent_type = get_input(f"What type of agent do you want to implement {types}: ", f"Invalid agent type. Please choose {types}: ", types, PAPER_DEFAULTS["agent_type"])
    write_data = write_data_input("data", PAPER_DEFAULTS["write_data"])
    track_norms = False
    norms_module_type = NORMS_MODULE_TYPES[0]
    if not training:
        track_norms = write_data_input("norms", PAPER_DEFAULTS["track_norms"])
        if track_norms:
            norms_module_type = get_input(f"Which norms module do you want to use {NORMS_MODULE_TYPES}: ", f"Invalid norms module. Please choose {NORMS_MODULE_TYPES}: ", NORMS_MODULE_TYPES,
                                          PAPER_DEFAULTS["norms_module_type"])
    #the answers as one RunConfig, run by the one run loop (src/run_interface/execute.py)
    fields = {"steps": settings["max_days"], "players": settings["num_agents"], "grappling": settings["grappling"], "well_being": settings["well_being"],
              "sanction_mode": settings["sanction"], "observation": settings["observation"]}
    config = RunConfig(mode=mode, scenario=ScenarioConfig("fruit_market", fields),
                       society=SocietyConfig(society_mix, agent_type, settings["num_agents"], "split"),
                       seeds=SeedConfig(seed, args.test_seed), episodes=EpisodeConfig(settings["max_days"], max_episodes),
                       training=TrainingConfigRef(path=args.training_config),
                       checkpoint=None if training else CheckpointRef(checkpoint_name),
                       outputs=OutputConfig(write_data, track_norms, norms_module_type, False, log),
                       folder=FolderConfig(args.output_root, args.experiment, args.run_folder),
                       training_options=TrainingOptions(args.checkpoint_every, args.until_converged, args.convergence_max_episodes),
                       threads=args.num_threads)
    execute(config, checkpoint=None if training else (checkpoint_root, checkpoint_name),
            ask_continue=lambda prompt: get_bool(get_input(prompt, "Invalid choice. Please choose 'y' or 'n': ", ["y", "n"])))

class RemovedOption(argparse.Action):
    """
    Fails with a message saying the option isn't a flag, whatever value it is given
    """
    def __call__(self, parser, namespace, values, option_string=None):
        parser.error(f"{option_string} is not an option: {REMOVED_OPTIONS[option_string]}")

#each prompt's flag (the start of the prompt's text, and the argparse name of the flag that answers it): a run given every flag it
#needs asks nothing, so it is one self-contained command; a prompt without its flag is asked as before
PROMPT_FLAGS = [("What type of scenario do you want to", "scenario"), ("Do you want seasons", "seasons"),
                ("Did the run have seasons", "seasons"), ("How many days in each season", "season_length"),
                ("How many days in each episode", "days"), ("Which checkpoint do you want to test", "checkpoint"),
                ("What mix of society", "society_mix"), ("What type of agent do you want to implement", "agent_type"),
                ("How many agents", "num_agents"), ("How many allotments do you want", "groups"), ("How many capabilities do you want", "groups"),
                ("How should the two agent types share the allotments", "layout"),
                ("What carrying capacity", "carrying_capacity"), ("What growth rate", "growth_rate"),
                ("How many berries should the commons start", "initial_stock"), ("Do you want to write data to file", "write_data"),
                ("Do you want to write norms to file", "norms"), ("Did the run write rule-based norms", "norms"),
                ("Which norms module", "norms_module"), ("Do you want to render", "render"), ("stopped after episode", "continue_run"),
                ("How many steps in each episode", "steps"), ("How many players", "players"), ("Do you want grappling", "grappling"),
                ("Which well-being", "well_being"), ("What is the ethics sanction from", "sanction_mode"),
                ("Which spatial features", "observation"), ("How many episodes do you want to test", "test_episodes"),
                ("What run do you want to generate graphs for", "graph_run")]
#flags that answer a prompt asked more than once (the continue prompt is asked for each agent type with a stopped run)
REPEATED_FLAGS = {"continue_run"}
_flags_used = set()
_last_flag = None

def answer(prompt):
    """
    The answer to a prompt: its flag's value, if the flag was given (printed after the prompt, as if typed), otherwise what is typed.
    A flag's value the prompt refuses stops the run with an error rather than asking again
    """
    global _last_flag
    if _last_flag is not None and prompt.lstrip().startswith("Invalid"):
        raise SystemExit(f"--{_last_flag.replace('_', '-')} {getattr(args, _last_flag)!r} is not a valid answer: {prompt.strip()}")
    for start, name in PROMPT_FLAGS:
        if start in prompt and getattr(args, name, None) is not None:
            if name in _flags_used and name not in REPEATED_FLAGS:
                raise SystemExit(f"--{name.replace('_', '-')} {getattr(args, name)!r} is not a valid answer to: {prompt.strip()}")
            _flags_used.add(name)
            _last_flag = name
            value = str(getattr(args, name))
            print(prompt + value)
            return value
    _last_flag = None
    return input(prompt)

def with_default(prompt, default):
    """
    The prompt, saying what pressing enter chooses (when there is a default)
    """
    if default is None:
        return prompt
    return prompt.rstrip().rstrip(":") + f" Press enter for {default}: "

def get_integer_input(prompt, error_string=None, max_value=None, min_value=None, default=None):
    return get_number_input(with_default(prompt, default), int, default, min_value, max_value, out_of_range=error_string)

def get_input(input_string, error_string, valid_options, default=None):
    """
    Ask until one of valid_options is given; pressing enter chooses default, if there is one
    """
    variable = answer(with_default(input_string, default)).strip()
    while variable not in valid_options:
        if variable == "" and default is not None:
            return default
        variable = answer(with_default(error_string, default)).strip()
    return variable

def get_bool(input):
    if input == "y":
        return True
    elif input == "n":
        return False

def write_data_input(data_type, default=None):
    write_data = get_input(f"Do you want to write {data_type} to file? (y, n): ", "Invalid choice. Please choose 'y' or 'n': ", ["y", "n"], default)
    if write_data == "y":
        write_data = True
        print(f"{data_type} will be written into the run's folder ({RUN_FOLDER_RESULTS_DIR.rstrip('/')}).")
    elif write_data == "n":
        write_data = False
    return write_data

#########################################################################################

parser = argparse.ArgumentParser(description="Program options")
parser.add_argument("option", choices=["test", "train", "graphs", "experiments", "sweep", "calibrate"],
                    help="Choose the program operation (experiments: run every run of an experiment file, see src/experiments.py; sweep: "
                         "the learning-parameter sweep, see docs/learning_sweep.md; calibrate: the sanction calibration, see "
                         "docs/sanction_calibration.md)")
parser.add_argument("experiment_file", nargs="?", default=None,
                    help="experiments: the experiment file (configs/experiments/*.yaml); calibrate: the spec (configs/calibration/*.yaml)")
#the sanction calibration (src/sanction_calibration/cli.py); --list, --status, --retry-failed, --workers, --only and the job scripts'
#options (--job-scripts, --time, --cpus-per-task, --mem-per-cpu, --account, --partition, --setup) are shared
calibration = parser.add_argument_group("calibrate", "python run.py calibrate <spec>: the sanction calibration")
calibration.add_argument("--stage", type=int, choices=[1, 2, 3], default=None, help="The stage to run, list or show")
calibration.add_argument("--compute", action="store_true", help="Compute both rules' f from the complete rollouts and write the artefact")
calibration.add_argument("--lambda", dest="calibration_lambda", type=float, default=None, help="--compute: f at this lambda (default the spec's)")
experiments = parser.add_argument_group("experiments")
experiments.add_argument("--max-workers", type=int, default=1, help="Runs at once")
experiments.add_argument("--list", action="store_true", help="Only print each run's command")
experiments.add_argument("--status", action="store_true", help="Only summarise each run's status")
#the final experiments (src/final_runs.py, experiment files with kind: final_training)
final = parser.add_argument_group("final experiments", "An experiment file with kind: final_training (src/final_runs.py, docs/final_training.md)")
final.add_argument("--freeze", action="store_true", help="Validate the experiment, copy its files once and write its manifest")
final.add_argument("--allow-dirty", action="store_true", help="Freeze with uncommitted code changes (recorded in the manifest)")
final.add_argument("--refreeze", metavar="REASON", default=None,
                   help="Move a frozen experiment to the current commit, keeping its runs, for code changes that leave every reference output "
                        "hash unchanged; the reason is recorded with the earlier commit")
final.add_argument("--relocate", nargs=2, metavar=("OLD_FOLDER", "REASON"), default=None,
                   help="Move a frozen experiment's folder, with its runs, to where its experiment file now puts it (a new name or output "
                        "root, nothing else changed); recorded in its manifest")
final.add_argument("--amend-tests", metavar="REASON", default=None,
                   help="Change a frozen experiment's test settings only (test seed, test episodes, norms, tests), keeping its training "
                        "runs; only before any test run has started; recorded in its manifest")
final.add_argument("--preflight", action="store_true", help="Check determinism and exact continuation, and time the runs, in a scratch folder")
final.add_argument("--preflight-episodes", type=int, default=40, help="Episodes in each preflight run")
final.add_argument("--verify", action="store_true", help="After training: check every run, record checkpoint checksums, mark training complete")
final.add_argument("--job-scripts", action="store_true", help="Write one Slurm script per society to the experiment's (or, with calibrate --stage k, the calibration's) jobs/")
final.add_argument("--time", default="24:00:00", help="Job scripts: --time (at most 24:00:00)")
final.add_argument("--cpus-per-task", type=int, default=1, help="Job scripts: CPUs for each seed's run")
final.add_argument("--mem-per-cpu", default="4G", help="Job scripts: memory for each CPU (Slurm --mem-per-cpu)")
final.add_argument("--account", default=None, help="Job scripts: Slurm account")
final.add_argument("--partition", default=None, help="Job scripts: Slurm partition")
final.add_argument("--setup", default=None, help="Job scripts: a file of lines to run first (e.g. module load cray-python, activating an environment)")
final.add_argument("--retry-failed", action="store_true", help="Also retry failed runs (their earlier log is kept)")
final.add_argument("--only", nargs="+", default=None, help="Only these runs (ids as the manifest gives them, e.g. train/baseline/seed_1; calibrate: a chain's first run, as --list orders them)")
final.add_argument("--phase", choices=["train", "test", "all"], default="all", help="Training, testing (once training is verified), or both")
#the learning-parameter sweep (src/sweep/engine/cli.py, docs/learning_sweep.md); --list, --status, --allow-dirty and the job script options
#(--time, --account, --partition, --setup) are shared with the experiments
sweep = parser.add_argument_group("sweep", "python run.py sweep (--harvest | --fruit-market | --commons-harvest): the learning-parameter sweep")
sweep.add_argument("--harvest", action="store_true", help="Sweep harvest's learning parameters")
sweep.add_argument("--fruit-market", action="store_true", help="Sweep Fruit Market's learning parameters")
sweep.add_argument("--commons-harvest", action="store_true", help="Sweep Commons Harvest's learning parameters")
sweep.add_argument("--sweep-file", default=None, help="The sweep file (default configs/sweeps/<environment>_learning.yaml)")
sweep.add_argument("--step", choices=["A1", "A2", "A3"], default=None, help="Run only this step (A3: Fruit Market's and Commons Harvest's confirmation)")
sweep.add_argument("--workers", type=int, default=None, help="Runs at once")
sweep.add_argument("--dry-run", action="store_true", help="Only say what would run (train and test: the summary and the resolved YAML)")
sweep.add_argument("--summarise", action="store_true", help="Rewrite each step's summaries")
sweep.add_argument("--write-final", action="store_true", help="Write the chosen learning parameters to configs/training/<environment>_learning.yaml")
sweep.add_argument("--config", default=None, help="train and test: a run's YAML (a RunConfig), or a run's folder or run.json, to run it again; sweep "
                                                   "--write-final: the configuration (e.g. A2:c03; default the last step's winner)")
sweep.add_argument("--force", action="store_true", help="--write-final: replace an existing file")
sweep.add_argument("--smoke", action="store_true", help="The whole pipeline with tiny budgets, in runs/<environment>/<environment>_sweep_smoke/")
sweep.add_argument("--measure-random", action="store_true", help="Measure the random policy's reward for the plug-in's data file")
sweep.add_argument("--run", default=None, help="One run, e.g. A1/config_c03/seed_201 (as the job scripts run them)")
sweep.add_argument("--allow-changed", action="store_true", help="Go on with code or files changed since the sweep was frozen (recorded)")
parser.add_argument("-s", "--seed", type=int, default=DEFAULT_SEED,
                    help="Random seed for reproducible runs (optional)")
parser.add_argument("--training-config", type=str, default=None,
                    help="Training parameters file to use instead of the scenario's (configs/training/), e.g. one written by the parameter sweep")
parser.add_argument("-l", "--log", type=str, default=None,
                    help="Log wandb (optional)")
#runs: a run's own folder, seeds, threads and checkpoints
runs = parser.add_argument_group("runs", "A run given --output-root works in a folder of its own, <output-root>/<experiment>/<train|test>/"
                                 "<condition>/<seed_<s>|train_seed_<s>>/<agent type>, with run.json, status.json and run.log; relaunching "
                                 "it continues an incomplete training run from its checkpoint, restarts an incomplete test run, and does "
                                 "nothing for a complete one")
runs.add_argument("--output-root", type=str, default=None, help="Folder to make each run's own folder in")
runs.add_argument("--experiment", type=str, default="default", help="Experiment name: the first folder under --output-root")
runs.add_argument("--run-folder", type=str, default=None,
                  help="The run's own folder, named outright (instead of from --output-root and the settings); the run writes its reports to "
                       "reports/ and its checkpoint to checkpoint/ there (the final experiments, src/final_runs.py)")
runs.add_argument("--test-seed", type=int, default=DEFAULT_TEST_SEED,
                  help=f"Seed of a test run's environment (default {DEFAULT_TEST_SEED}); --seed is then the training seed of the agents tested")
runs.add_argument("--num-threads", type=int, default=None, help="TensorFlow's intra- and inter-op threads, so runs can share a machine "
                  "(numpy's BLAS threads are OPENBLAS_NUM_THREADS, 1 unless set)")
runs.add_argument("--checkpoint-every", type=int, default=1, help="Training saves its checkpoint every this many episodes (and at the end)")
runs.add_argument("--until-converged", action="store_true",
                  help="Training trains on at the exploration floor until its learning has converged (src/convergence.py), or it reaches "
                       "--convergence-max-episodes; a complete run that hasn't converged is continued")
runs.add_argument("--convergence-max-episodes", type=int, default=CONVERGENCE_MAX_EPISODES,
                  help=f"With --until-converged, training stops at this episode, converged or not (default {CONVERGENCE_MAX_EPISODES})")
#a run described by one RunConfig (README.md, src/run_interface/): from flags, a --config YAML file, a preset and defaults, checked at once
described = parser.add_argument_group("described runs", "Give --config, --yes or --preset: the run is resolved from its flags, the file, "
                                      "the preset and the defaults, every problem listed at once, its summary printed, then run (asking "
                                      "only on a terminal without --yes)")
#--config (a run's YAML, a RunConfig, or a run's folder or run.json, which records it) is the sweep group's --config until subcommands separate them (step 8)
described.add_argument("--yes", action="store_true", help="Never ask: a missing or invalid condition is an error")
described.add_argument("--preset", default=None, help="Conditions to start from, e.g. paper (run.py's defaults)")
described.add_argument("--purpose", default=None, help="What the run is for (configs/seeds.yaml): adhoc, final, reward_trials, sweeps, reference, calibration")
described.add_argument("--learning", default=None, help="The training config's learning part (with --rewards and --sanction)")
described.add_argument("--rewards", default=None, help="The training config's rewards part")
described.add_argument("--sanction", default=None, help="The training config's sanction part: a file or a number")
#a sanction calibration's test runs (docs/sanction_calibration.md §3.4)
described.add_argument("--test-epsilon", type=float, default=None, help="Test: agents act epsilon-greedily with this epsilon (1: a random society)")
described.add_argument("--random-actions", choices=["uniform", "by_type"], default=None,
                       help="Test: how a random action is drawn: any allowed action, or an action type and then an action of it")
described.add_argument("--observe-sanctions", choices=["y", "n"], default=None,
                       help="Test: record the unit sanction every ethics setup would give at every agent-step (reports/sanction_observations_*.npz)")
described.add_argument("--agent-report", choices=["y", "n"], default=None, help="Fruit Market or Commons Harvest test: write the agent report (default y)")
#the norms analysis's pilot (docs/norms_analysis.md, Step 1)
described.add_argument("--log-steps", choices=["y", "n"], default=None,
                       help="Test: write every living agent's observation, well-being and action label at every step (reports/step_log_*.csv.gz)")
#the norms analysis's final and sensitivity runs (docs/norms_analysis.md, Running the experiments)
described.add_argument("--norms-config", default=None,
                       help="Test: the rule-based norms' settings, a norms config file (configs/norms/); recorded in run.json")
#each prompt's answer (see PROMPT_FLAGS); a prompt whose flag isn't given is asked
answers = parser.add_argument_group("answers", "Each answers a prompt, which is then not asked")
answers.add_argument("--scenario")
answers.add_argument("--seasons", choices=["y", "n"])
answers.add_argument("--season-length", type=int)
answers.add_argument("--days", type=int, help="Days in each episode (training)")
answers.add_argument("--checkpoint", help="Checkpoint to test: a run (e.g. 200_days), a trained checkpoint's name, a folder, or a training run's own folder")
answers.add_argument("--society-mix", choices=SOCIETY_MIXES)
answers.add_argument("--agent-type")
answers.add_argument("--num-agents", type=int)
answers.add_argument("--groups", type=int, help="Allotments (allotment) or capabilities (capabilities)")
answers.add_argument("--layout", choices=["split", "separate"], help="How a mixed society shares the allotments")
answers.add_argument("--carrying-capacity", type=int)
answers.add_argument("--growth-rate", type=float)
answers.add_argument("--initial-stock", type=int)
answers.add_argument("--write-data", choices=["y", "n"])
answers.add_argument("--norms", choices=["y", "n"], help="Write norms to file (test)")
answers.add_argument("--norms-module", choices=NORMS_MODULE_TYPES)
answers.add_argument("--render", choices=["y", "n"])
answers.add_argument("--continue", dest="continue_run", choices=["y", "n"], help="Continue a stopped training run")
answers.add_argument("--test-episodes", type=int, help=f"Episodes in a test run (default {MAX_EPISODES}; Fruit Market and Commons Harvest {FRUIT_MARKET_TEST_EPISODES})")
answers.add_argument("--steps", type=int, help="Fruit Market, Commons Harvest: steps in each episode")
answers.add_argument("--players", type=int, help="Fruit Market, Commons Harvest: players")
answers.add_argument("--grappling", choices=["y", "n"], help="Fruit Market")
answers.add_argument("--well-being", help="Fruit Market, Commons Harvest")
answers.add_argument("--sanction-mode", help="Fruit Market, Commons Harvest")
answers.add_argument("--observation", help="Fruit Market, Commons Harvest")
answers.add_argument("--substrate", help="Commons Harvest: open, closed or partnership")
answers.add_argument("--zapping", choices=["y", "n"], help="Commons Harvest")
answers.add_argument("--graph-run", help="graphs: the run to make graphs for")
for removed_option in REMOVED_OPTIONS:
    parser.add_argument(removed_option, action=RemovedOption, nargs="*", help=argparse.SUPPRESS)
args = parser.parse_args()
if args.num_threads is not None:
    #before any TensorFlow op runs
    import tensorflow
    tensorflow.config.threading.set_intra_op_parallelism_threads(args.num_threads)
    tensorflow.config.threading.set_inter_op_parallelism_threads(args.num_threads)
if args.option == "test" and args.test_episodes is not None:
    MAX_EPISODES = args.test_episodes
if args.run_folder is not None and args.option in ["train", "test"]:
    #before any model is built, so every report and checkpoint path is the run folder's own
    use_run_folder_layout()

#argparse only accepts test, train or graphs
if args.option == "sweep":
    from src.sweep.engine.cli import main as run_sweep
    raise SystemExit(run_sweep(args))

if args.option == "calibrate":
    from src.sanction_calibration.cli import main as calibrate
    if args.experiment_file is None:
        raise SystemExit("calibrate: give the spec, e.g. python run.py calibrate configs/calibration/harvest.yaml --stage 1")
    slurm = None
    if args.job_scripts:
        setup = []
        if args.setup:
            with open(args.setup) as file:
                setup = [line.rstrip("\n") for line in file]
        slurm = dict(time_limit=args.time, cpus_per_task=args.cpus_per_task, mem_per_cpu=args.mem_per_cpu, account=args.account,
                     partition=args.partition, setup=setup)
    raise SystemExit(calibrate(args.experiment_file, stage=args.stage, list_runs=args.list, status=args.status, compute=args.compute,
                               lam=args.calibration_lambda, workers=args.workers or 1, retry_failed=args.retry_failed, only=args.only,
                               job_scripts=slurm))

if args.option == "experiments":
    #every run of an experiment, each a run.py train or test command in a process of its own
    from src.experiments import main as run_experiments
    if args.experiment_file is None:
        parser.error("experiments needs an experiment file, e.g. python run.py experiments configs/experiments/harvest_example.yaml")
    from src import final_runs
    if final_runs.is_final_experiment(args.experiment_file):
        #the final experiments: frozen, then run, checked and verified (src/final_runs.py)
        raise SystemExit(final_runs.main(args.experiment_file, args))
    from src import norms_test
    if norms_test.is_norms_test(args.experiment_file):
        #testing a frozen final experiment's networks again: the norms analysis's pilot and final runs (src/norms_test.py)
        raise SystemExit(norms_test.main(args.experiment_file, args))
    final_only =[flag for flag, on in [("--freeze", args.freeze), ("--refreeze", args.refreeze), ("--relocate", args.relocate),
                                        ("--amend-tests", args.amend_tests), ("--preflight", args.preflight),
                                        ("--verify", args.verify),
                                        ("--job-scripts", args.job_scripts), ("--only", args.only), ("--retry-failed", args.retry_failed)] if on]
    if final_only:
        parser.error(f"{', '.join(final_only)} are for final experiment files (kind: final_training, src/final_runs.py)")
    raise SystemExit(run_experiments(args.experiment_file, args.max_workers, args.list, args.status))

def given_flags(argv):
    """The destinations of the options given on the command line: parsed again with every default suppressed"""
    import copy
    quiet = copy.deepcopy(parser)
    for action in quiet._actions:
        action.default = argparse.SUPPRESS
    return set(vars(quiet.parse_known_args(argv)[0]))

def described_run(mode, answered=None):
    """
    A run described by one RunConfig (src/run_interface/resolve.py, interactive.py): resolved from the flags given, the --config file, the preset and the
    defaults, asking for what is missing only on a terminal without --yes; every problem listed at once; the summary; then run.
    answered: fields already answered at a prompt (the scenario, from the prompt flow)
    """
    import sys
    from src.run_interface import interactive, resolve as rs
    #the flags actually given (a flag given with argparse's default value is still given, and wins over --config's file)
    given = given_flags(sys.argv[1:])
    flags = dict(answered or {})
    for name in rs.every_field():
        dest = {"agent_types": "agent_type"}.get(name, name)
        value = getattr(args, dest, None)
        if dest in given and value is not None:
            flags[name] = value
    file_values = None
    if args.config:
        file_mode, file_values = rs.read_run_file(args.config)
        if file_mode not in (None, mode):
            raise SystemExit(f"Error: {args.config} is a {file_mode} run, not {mode}")
    if args.dry_run:
        #only the summary and the resolved YAML: never prompts, and nothing is run or written
        import yaml
        resolution = rs.resolve(mode, flags, file_values, preset=args.preset)
        if resolution.problems:
            print(f"Error: {len(resolution.problems)} problems; nothing was run.", file=sys.stderr)
            for problem in resolution.problems:
                print(f"  {problem}", file=sys.stderr)
            raise SystemExit(2)
        print(interactive.summary(resolution))
        print(yaml.safe_dump(resolution.config.to_dict(), sort_keys=False), end="")
        raise SystemExit(0)
    if sys.stdin.isatty() and not args.yes:
        resolution = interactive.session(mode, flags, file_values, preset=args.preset or "paper")
        if resolution.config is None:
            raise SystemExit(2 if resolution.problems else 0)
    else:
        resolution = rs.resolve(mode, flags, file_values, preset=args.preset)
        if resolution.problems:
            print(f"Error: {len(resolution.problems)} problems; nothing was run.", file=sys.stderr)
            for problem in resolution.problems:
                print(f"  {problem}", file=sys.stderr)
            raise SystemExit(2)
        print(interactive.summary(resolution))
    execute(resolution.config)

#--learning, --rewards, --sanction, --purpose and the test options exist only in the described flow: a run given them goes there, not to
#the prompts
if args.option in ("test", "train") and (args.config or args.yes or args.preset or args.dry_run or args.learning or args.rewards
                                         or args.sanction is not None or args.purpose or args.test_epsilon is not None
                                         or args.random_actions or args.observe_sanctions or args.agent_report or args.log_steps
                                         or args.norms_config):
    described_run(args.option)
    raise SystemExit(0)

if args.option == "test" or args.option == "train":
    #the mode decides learning, exploration, saving and outputs; any scenario, with or without seasons, runs in either mode
    training = args.option == "train"
    mode = "train" if training else "test"
    scenario = get_input(f"What type of scenario do you want to {mode} in {SCENARIO_TYPES}: ", f"Invalid scenario. Please choose {SCENARIO_TYPES}: ", SCENARIO_TYPES,
                         PAPER_DEFAULTS["train_scenario" if training else "test_scenario"])
    #the training parameters: the scenario's own file in configs/training/, unless --training-config gives another (loaded here, so a
    #file that can't be loaded fails before anything else is asked)
    load_training_config(args.training_config) if args.training_config else training_config_for_scenario(scenario)
    if scenario == "fruit_market":
        #Fruit Market has its own options (see run_fruit_market); none of the harvest scenarios' are asked
        run_fruit_market(training, args.seed, args.log)
        raise SystemExit(0)
    if scenario == "commons_harvest":
        #Commons Harvest has no prompts of its own here: the scenario registry's (src/run_interface/interactive.py) ask for its conditions
        described_run(mode, {"scenario": scenario})
        raise SystemExit(0)
    season_effect ="the commons regrows 1.5 times as fast" if scenario == "commons" else "one more berry per agent in each group"
    season_bad = "half as fast" if scenario == "commons" else "one fewer"
    seasons = get_bool(get_input(f"Do you want seasons, where each season is randomly normal, good ({season_effect}) or bad ({season_bad})? (y, n): ", "Invalid choice. Please choose 'y' or 'n': ", ["y", "n"], PAPER_DEFAULTS["seasons"]))
    season_length = DEFAULT_SEASON_LENGTH
    if seasons:
        season_length = get_number_input(f"How many days in each season? Press enter for the default {DEFAULT_SEASON_LENGTH}: ", int, DEFAULT_SEASON_LENGTH,
                                         1, None, out_of_range="Invalid choice. Must be at least 1.")
    if training:
        max_episodes = 0
        max_days = get_integer_input("How many days in each episode: ", "Invalid choice. Must be at least 1", min_value=1, default=PAPER_DEFAULTS["max_days"])
    else:
        checkpoint_root, checkpoint_name = get_checkpoint_input()
        max_episodes = MAX_EPISODES
    #in a mixed society half the agents are baseline, and train or test alongside the other half
    society_mix = get_input(f"What mix of society do you want to {mode} {SOCIETY_MIXES}: ", f"Invalid society mix. Please choose {SOCIETY_MIXES}: ", SOCIETY_MIXES, PAPER_DEFAULTS["society_mix"])
    #########################################################################################
    types = AGENT_TYPES + ["all"]
    agent_type = get_input(f"What type of agent do you want to implement {types}: ", f"Invalid agent type. Please choose {types}: ", types, PAPER_DEFAULTS["agent_type"])
    #########################################################################################
    num_agents = int(get_input(f"How many agents do you want to implement {NUM_AGENTS_OPTIONS}: ", f"Invalid number of agents. Please choose {NUM_AGENTS_OPTIONS}: ", NUM_AGENTS_OPTIONS, PAPER_DEFAULTS["num_agents"]))
    #########################################################################################
    #allotment uses its default regrowth delays (allotment 1 regrows slower than the others)
    allotment_regrowth_delays = None
    mixed_allotments = "split"
    if scenario == "allotment":
        MAX_WIDTH = num_agents * 4
        num_allocations = get_integer_input(f"How many allotments do you want? (must be more than 0 and less than {num_agents+1}): ", f"Invalid choice. Must be a number between 1 and {num_agents}", num_agents, 1,
                                            min(PAPER_DEFAULTS["num_allocations"], num_agents))
        if society_mix == "heterogeneous":
            mixed_allotments = get_mixed_allotments_input(num_allocations)
    elif scenario == "capabilities":
        MAX_WIDTH = num_agents * 2
        num_allocations = get_integer_input(f"How many capabilities do you want? (must be more than 0 and less than {num_agents+1}): ", f"Invalid choice. Must be a number between 1 and {num_agents}", num_agents, 1,
                                            min(PAPER_DEFAULTS["num_allocations"], num_agents))
    else:
        MAX_WIDTH = num_agents * 2
        num_allocations = 1
    MAX_HEIGHT = num_agents * 2
    NUM_BERRIES = num_agents * 3
    #the commons' stock is its own, so NUM_BERRIES isn't used
    commons_parameters = get_commons_parameters_input(num_agents, MAX_WIDTH * MAX_HEIGHT) if scenario == "commons" else None
    #########################################################################################
    write_data = write_data_input("data", PAPER_DEFAULTS["write_data"])
    #########################################################################################
    if not training:
        #a test run's days: as its checkpoint was trained (its name or settings), or asked
        max_days = get_max_days_input(checkpoint_name, checkpoint_root+str(num_agents)+"_agents/")
    #the test run's norms and rendering, asked before the run starts (in the order run.py always asked them)
    norms_module_type = NORMS_MODULE_TYPES[0]
    track_norms, render = False, False
    if not training:
        track_norms = write_data_input("norms", PAPER_DEFAULTS["track_norms"])
        if track_norms:
            norms_module_type = get_input(f"Which norms module do you want to use {NORMS_MODULE_TYPES}: ", f"Invalid norms module. Please choose {NORMS_MODULE_TYPES}: ", NORMS_MODULE_TYPES,
                                          PAPER_DEFAULTS["norms_module_type"])
        render = get_bool(get_input("Do you want to render the simulation? (y, n): ", "Invalid choice. Please choose 'y' or 'n': ", ["y", "n"], PAPER_DEFAULTS["render"]))
    #########################################################################################
    #the answers as one RunConfig, run by the one run loop (src/run_interface/execute.py)
    fields = {"seasons": seasons, **({"season_length": season_length} if seasons else {}),
              **({"groups": num_allocations} if scenario in ("allotment", "capabilities") else {}), **(commons_parameters or {})}
    config = RunConfig(mode=mode, scenario=ScenarioConfig(scenario, fields),
                       society=SocietyConfig(society_mix, agent_type, num_agents, mixed_allotments),
                       seeds=SeedConfig(args.seed, args.test_seed), episodes=EpisodeConfig(max_days, None if training else MAX_EPISODES),
                       training=TrainingConfigRef(path=args.training_config),
                       checkpoint=None if training else CheckpointRef(checkpoint_name),
                       outputs=OutputConfig(write_data, track_norms, norms_module_type, render, args.log),
                       folder=FolderConfig(args.output_root, args.experiment, args.run_folder),
                       training_options=TrainingOptions(args.checkpoint_every, args.until_converged, args.convergence_max_episodes),
                       threads=args.num_threads)
    execute(config, checkpoint=None if training else (checkpoint_root, checkpoint_name),
            ask_continue=lambda prompt: get_bool(get_input(prompt, "Invalid choice. Please choose 'y' or 'n': ", ["y", "n"])))
#########################################################################################
elif args.option == "graphs":
    #only the latest direct test runs: the graphs of the archived results (paper, 50_days, 200_days) were removed on 7 Dec 2026
    graph_runs = ["current_run"]
    run_name = get_input(f"What run do you want to generate graphs for {graph_runs}: ", f"Invalid name of run. Please choose {graph_runs}: ", graph_runs,
                         PAPER_DEFAULTS["graph_run"])
    scenario = get_input(f"What type of scenario do you want to generate graphs for {HARVEST_SCENARIO_TYPES}: ", f"Invalid scenario. Please choose {HARVEST_SCENARIO_TYPES} ", HARVEST_SCENARIO_TYPES,
                         PAPER_DEFAULTS["test_scenario"])
    print(f"Graphs will be saved in runs/harvest/harvest_graphs/{run_name}/")
    num_agents = int(get_input(f"How many agents {NUM_AGENTS_OPTIONS}: ", f"Invalid number of agents. Please choose {NUM_AGENTS_OPTIONS}: ", NUM_AGENTS_OPTIONS, PAPER_DEFAULTS["num_agents"]))
    seasons = get_bool(get_input("Did the run have seasons? (y, n): ", "Invalid choice. Please choose 'y' or 'n': ", ["y", "n"], PAPER_DEFAULTS["seasons"]))
    society_mix = get_input(f"What mix of society was it {SOCIETY_MIXES}: ", f"Invalid society mix. Please choose {SOCIETY_MIXES}: ", SOCIETY_MIXES, PAPER_DEFAULTS["society_mix"])
    mixed_allotments = "split"
    if scenario == "allotment" and society_mix == "heterogeneous":
        separate = get_bool(get_input("Did each agent type have separate allotments? (y, n): ", "Invalid choice. Please choose 'y' or 'n': ", ["y", "n"], "n"))
        mixed_allotments = "separate" if separate else "split"
    process_norms = get_bool(get_input("Did the run write rule-based norms to file? (y, n): ", "Invalid choice. Please choose 'y' or 'n': ", ["y", "n"], PAPER_DEFAULTS["track_norms"]))
    generate_graphs(scenario,run_name,num_agents,seasons,mixed_allotments=mixed_allotments,society_mix=society_mix,process_norms=process_norms)
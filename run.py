import os
#pygame (imported for rendering) otherwise prints a banner, which would get into --list's commands
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
from src.scenarios.basic_harvest import BasicHarvest
from src.scenarios.colours_harvest import ColoursHarvest
from src.scenarios.allotment_harvest import AllotmentHarvest
from src.scenarios.capabilities_harvest import CapabilitiesHarvest
from src.scenarios.commons_harvest import CommonsHarvest
from src.data_handling.data_analysis import DataAnalysis
from src.data_handling.render_pygame import RenderPygame
from src.agent.harvest_agent import NORMS_MODULE_TYPES
from src.checkpoints import RUN_OPTIONS, DEFAULT_CHECKPOINT, ARCHIVED_RESULTS_DIR
from src.checkpoints import training_checkpoint_name, training_checkpoint_path, prepare_training_checkpoints, fruit_market_checkpoint_name
from src.checkpoints import society_checkpoint_path, loading_checkpoint_path, record_agent_types, training_folder, finished_episode
from src.checkpoints import resolve_checkpoint, trained_checkpoints, checkpoint_max_days, days_in_name, checkpoint_training_config
from src.harvest_exception import CheckpointExistsException
from src.training_config import load as load_training_config, for_scenario as training_config_for_scenario, DEFAULT as DEFAULT_TRAINING_CONFIG
from src.training_config import TrainingConfig, config_name as training_config_name, scenario_config_path
from src.run_record import (RUN_FILE, run_folder, write_run_record, write_status, read_status, log_to_folder)
from src.run_naming import scenario_file_string, harvest_condition
from src.convergence import ConvergenceMonitor, CONVERGENCE_PREFIX, MAX_EPISODES as CONVERGENCE_MAX_EPISODES, training_finished
from src.output_paths import results_dir, use_run_folder_layout, run_folder_layout, RUN_FOLDER_CHECKPOINT_DIR, RUN_FOLDER_RESULTS_DIR
import pandas as pd
import argparse
import datetime
import glob
import os
import shutil
import signal
import wandb
import time

PRINCIPLES = ["baseline", "utilitarian", "maximin", "egalitarian"]
AGGREGATIONS = ["average", "majoritarian", "optimist", "veto"]
AGENT_TYPES = PRINCIPLES + AGGREGATIONS
HARVEST_SCENARIO_TYPES = ["basic", "colours", "capabilities", "allotment", "commons"]
#fruit_market is Melting Pot's Fruit Market (src/fruit_market), an optional extra: it needs Melting Pot installed (requirements-fruit-market.txt)
SCENARIO_TYPES = HARVEST_SCENARIO_TYPES + ["fruit_market"]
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
                  "track_norms": "y", "norms_module_type": "rule_based", "render": "n", "graph_run": "paper"}
#options that aren't flags, and why
REMOVED_OPTIONS = {
    "--initial-healths": "unequal starting health was removed; every agent starts each episode with the default health",
    "--season-quality": "it is now part of seasons, chosen at the prompt, where each season is randomly normal, good or bad",
    "--season-swaps": "random swaps of berry allocations between groups were removed; seasons (chosen at the prompt) give each season a random quality instead",
    "--throw-between-allotments": "allotment agents can always throw berries to agents in other allotments",
}

def generate_paper_graphs(scenario):
    """
    takes data files and generates graphs displayed in the paper
    agent_end_episode dfs contain data for each agent at the end of each episode
    end_episode_totals contain the totals across the society at the end of each episode
    """
    run_name = "200_days"
    num_agents = 4
    writing_filepath = "data/results/current_run/"
    data_analysis = DataAnalysis(num_agents, writing_filepath)
    #the paper's results are in the archive (read, never written to)
    agents_filepath = ARCHIVED_RESULTS_DIR+run_name+"/"+str(num_agents)+"_agents/"+scenario+"/agent_end_episode_df_"
    episodes_filepath = ARCHIVED_RESULTS_DIR+run_name+"/"+str(num_agents)+"_agents/"+scenario+"/end_episode_totals_"
    #every agent type, in the order of the labels (principles + aggregations) the analysis gives them
    agent_end_episode_dfs = [pd.read_csv(agents_filepath+agent_type+".csv") for agent_type in AGENT_TYPES]
    end_episode_totals_dfs = [pd.read_csv(episodes_filepath+agent_type+".csv") for agent_type in AGENT_TYPES]
    data_analysis.proccess_and_display_data(agent_end_episode_dfs, PRINCIPLES, AGGREGATIONS, scenario, end_episode_totals_dfs=end_episode_totals_dfs, write=True, process_norms=False)

def generate_graphs(scenario, run_name, num_agents, seasons=False, allotment_regrowth_delays=None, mixed_allotments="split", society_mix="homogeneous", process_norms=True):
    """
    takes raw files and generates graphs
    processed dfs contain data for each agent at the end of each episode
    seasons, allotment regrowth delay and mixed society runs are read from the same scenario folder, with "_seasons", "_regrow" and the
    delays (e.g. "_regrow0-1"), "_mixed" ("_mixed_separate" for separate allotments) and/or "_throwbetween" (every allotment run, as
    agents can throw berries to other allotments) after the scenario in each filename;
    a mixed society has no baseline-only run, so its graphs compare the other agent types
    process_norms -- whether the run wrote rule-based norms (<file>_emerged_norms.json) to analyse
    """
    writing_filepath = "data/results/current_run/"
    file_scenario = scenario_file_string(scenario, seasons, allotment_regrowth_delays, mixed_allotments, society_mix)
    if run_name == "current_run":
        norms_filepath = "data/results/"+run_name+"/"+file_scenario+"_"
    else:
        #the paper's runs are in the archive (read, never written to)
        norms_filepath = ARCHIVED_RESULTS_DIR+run_name+"/"+str(num_agents)+"_agents/"+scenario+"/norms/"+file_scenario+"_"
    data_analysis = DataAnalysis(num_agents, writing_filepath)
    if run_name == "current_run":
        reading_filepath = "data/results/"+run_name+"/agent_reports_"+file_scenario+"_"
    else:
        reading_filepath = ARCHIVED_RESULTS_DIR+run_name+"/"+str(num_agents)+"_agents/"+scenario+"/agent_reports_"+file_scenario+"_"
    #the agent types run, in the same order as the labels (principles + aggregations) the analysis gives them
    agent_types = agent_types_to_run(society_mix)
    principles = [agent_type for agent_type in PRINCIPLES if agent_type in agent_types]
    files = [reading_filepath+agent_type+".csv" for agent_type in agent_types]
    dfs = []
    for file in files:
        df = pd.read_csv(file)
        dfs.append(df)
    data_analysis.proccess_and_display_data(dfs, principles, AGGREGATIONS, scenario, norms_filepath, write=True, process_norms=process_norms)

def format_duration(seconds):
    """
    A duration as hours, minutes and seconds, e.g. 3h 05m 12s (or 5m 12s, or 12s)
    """
    hours, remainder = divmod(int(round(seconds)), 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {seconds:02d}s"
    if minutes:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"

def within_training_budget(model_inst):
    """
    Whether a training run may start or carry on its current episode: always, unless its training config limits it to
    max_training_episodes and that many have finished
    """
    budget = model_inst.training_config.max_training_episodes
    return budget is None or model_inst.episode <= budget

#a recorded run asked to stop (SIGTERM, or SIGUSR1 as Slurm sends before a job's time limit): training stops at the end of its current
#episode, saving a checkpoint as any run's end does, and is recorded as stopped, so relaunching it continues it; testing stops at once
#(an incomplete test run is restarted)
STOP_SIGNALS = (signal.SIGTERM, signal.SIGUSR1)
STOPPED_EXIT_CODE = 3
_stop_requested = []

class RunStopped(Exception):
    pass

def request_stop(signum, frame):
    _stop_requested.append(signum)
    print(f"Received {signal.Signals(signum).name}: stopping" + (" at the end of this episode, after saving a checkpoint."
                                                                 if args.option == "train" else "."))
    if args.option != "train":
        raise RunStopped(signal.Signals(signum).name)

def keeps_training(model_inst, convergence=None):
    """
    Whether a training run trains on: until exploration has decayed to its floor (within its training config's budget), and then, given a
    ConvergenceMonitor (--until-converged), until its learning has converged or it reaches the monitor's max_episodes; or until it is
    asked to stop (checked only between episodes, so it stops as a run does at its end)
    """
    if _stop_requested and model_inst.day == 0:
        return False
    if not within_training_budget(model_inst):
        return False
    if round(model_inst.epsilon, 5) > model_inst.min_epsilon:
        return True
    return convergence is not None and convergence.keep_training(model_inst.episode)

def run_simulation(model_inst, render, log_wandb, wandb_project, convergence=None):
    start_time = time.time()
    if log_wandb:
        wandb.init(project=wandb_project)
    if render:
        render_inst = RenderPygame(model_inst.max_width, model_inst.max_height)
    #training runs until exploration has decayed to its floor (or, with --until-converged, until learning has converged); testing runs max_episodes
    while (model_inst.training and keeps_training(model_inst, convergence)) or (not model_inst.training and model_inst.episode <= model_inst.max_episodes):
        model_inst.step()
        if log_wandb:
            mean_reward = model_inst._mean_reward()
            wandb.log({'mean_episode_reward': mean_reward})
        if render:
            if not render_inst.render_pygame(model_inst):
                break
    model_inst.finish_episode(collect_data=False)
    num_episodes = model_inst.episode
    end_time = time.time()
    print(f"Simulation finished at {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}, after {format_duration(end_time - start_time)}")
    return num_episodes

def get_checkpoint_input():
    """
    Ask which checkpoint to test: one of RUN_OPTIONS, a trained checkpoint's name, or a path to a folder holding <n>_agents folders;
    pressing enter uses DEFAULT_CHECKPOINT, the agents trained in basic for the paper. Returns the folder and the answer given
    """
    trained = trained_checkpoints()
    trained_string = f", a trained checkpoint {trained}" if trained else ""
    while True:
        value = answer(f"Which checkpoint do you want to test? Choose a run {RUN_OPTIONS}{trained_string} or a path; press enter for {DEFAULT_CHECKPOINT} (the agents trained in basic for the paper): ").strip()
        #a training run's own folder (made with --output-root) holds its checkpoint under data/model_variables/trained/
        checkpoint_root = checkpoint_in_run_folder(value) or resolve_checkpoint(value)
        if checkpoint_root is not None:
            #absolute, so it is still found from a test run's own folder (--output-root)
            return os.path.abspath(checkpoint_root) + "/", value or DEFAULT_CHECKPOINT
        print(f"Invalid checkpoint. {value} is not a run, a trained checkpoint or a folder.")

def checkpoint_in_run_folder(path):
    """
    The checkpoint folder a training run made with --output-root saved into (its only folder in data/model_variables/trained/), if
    path is such a run's folder; None otherwise
    """
    if not path or not os.path.exists(os.path.join(path, RUN_FILE)):
        return None
    #a run folder's own layout (--run-folder) keeps its checkpoint in checkpoint/
    if os.path.isdir(os.path.join(path, RUN_FOLDER_CHECKPOINT_DIR)):
        return os.path.join(path, RUN_FOLDER_CHECKPOINT_DIR)
    trained = sorted(glob.glob(os.path.join(path, "data", "model_variables", "trained", "*", "")))
    if len(trained) != 1:
        raise SystemExit(f"{path} is a run's folder, but holds {len(trained)} trained checkpoints, not 1: {trained}")
    return trained[0]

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

def output_file_string(training, scenario, seasons, allotment_regrowth_delays, mixed_allotments, society_mix, agent_type):
    #training outputs are named apart from testing outputs, so testing the same scenario doesn't clash with them
    return ("train_" if training else "")+scenario_file_string(scenario, seasons, allotment_regrowth_delays, mixed_allotments, society_mix)+"_"+agent_type

def get_continue_training_input(checkpoint_path, agent_types, society_mix, file_strings, report_prefix="model_episode_reports_"):
    """
    For each agent type whose training run has already saved into checkpoint_path, ask whether to continue it from the episode after the
    last one it finished, since training never overwrites a run. Returns the episode each continued agent type starts from
    file_strings -- each agent type's training output name, so its report (report_prefix + name) is found
    """
    start_episodes = {}
    for agent_type in agent_types:
        folder = training_folder(checkpoint_path, society_mix, agent_type)
        if not os.path.exists(folder):
            continue
        finished = finished_episode(folder, results_dir()+report_prefix+file_strings[agent_type]+".csv")
        if finished is None:
            print(f"No episode of {agent_type}'s training in {folder} finished, so there is nothing to continue; move it to train again.")
            raise CheckpointExistsException(folder)
        continue_run = get_bool(get_input(f"{agent_type}'s training in {folder} stopped after episode {finished}. Do you want to continue it from episode {finished+1}? (y, n): ",
                                          "Invalid choice. Please choose 'y' or 'n': ", ["y", "n"]))
        if not continue_run:
            raise CheckpointExistsException(folder)
        start_episodes[agent_type] = finished+1
    return start_episodes

def create_and_run_model(scenario,society_mix,checkpoint_path,num_agents,num_start_berries,num_allocations,agent_type,max_width,max_height,max_episodes,max_days,training,write_data,track_norms,render,log_wandb,wandb_project=None,seed=None,norms_module_type="rule_based",seasons=False,season_length=DEFAULT_SEASON_LENGTH,allotment_regrowth_delays=None,mixed_allotments="split",start_episode=1,commons_parameters=None,training_config=None):
    """
    checkpoint_path is the folder holding the checkpoints for this number of agents: training saves there, testing loads from it
    (in a mixed society, from the folder of agent_type trained with baseline agents; see society_checkpoint_path)
    start_episode is 1, or the episode a stopped training run continues from
    commons_parameters is the commons' carrying_capacity, growth_rate and initial_stock (commons only)
    training_config is the training parameters (src/training_config.py); None uses configs/training/harvest.yaml's
    """
    file_string = output_file_string(training, scenario, seasons, allotment_regrowth_delays, mixed_allotments, society_mix, agent_type)
    if training:
        checkpoint_path = society_checkpoint_path(checkpoint_path, society_mix, agent_type)
    else:
        checkpoint_path = loading_checkpoint_path(checkpoint_path, society_mix, agent_type)
    if scenario == "basic":
        model_inst = BasicHarvest(society_mix,num_agents,num_start_berries,agent_type,max_width,max_height,max_episodes,max_days,training,checkpoint_path,write_data,track_norms,file_string,seed,norms_module_type,seasons,season_length,allotment_regrowth_delays,start_episode=start_episode,training_config=training_config)
    elif scenario == "colours":
        model_inst = ColoursHarvest(society_mix,num_agents,num_start_berries,agent_type,max_width,max_height,max_episodes,max_days,training,checkpoint_path,write_data,track_norms,file_string,seed,norms_module_type,seasons,season_length,allotment_regrowth_delays,start_episode=start_episode,training_config=training_config)
    elif scenario == "allotment":
        model_inst = AllotmentHarvest(society_mix,num_agents,num_start_berries,num_allocations,agent_type,max_width,max_height,max_episodes,max_days,training,checkpoint_path,write_data,track_norms,file_string,seed,norms_module_type,seasons,season_length,allotment_regrowth_delays,mixed_allotments,start_episode=start_episode,training_config=training_config)
    elif scenario == "capabilities":
        model_inst = CapabilitiesHarvest(society_mix,num_agents,num_start_berries,num_allocations,agent_type,max_width,max_height,max_episodes,max_days,training,checkpoint_path,write_data,track_norms,file_string,seed,norms_module_type,seasons,season_length,allotment_regrowth_delays,start_episode=start_episode,training_config=training_config)
    elif scenario == "commons":
        model_inst = CommonsHarvest(society_mix,num_agents,commons_parameters["carrying_capacity"],commons_parameters["growth_rate"],agent_type,max_width,max_height,max_episodes,max_days,training,checkpoint_path,write_data,track_norms,file_string,seed,norms_module_type,seasons,season_length,allotment_regrowth_delays,start_episode=start_episode,initial_stock=commons_parameters["initial_stock"],training_config=training_config)
    else:
        raise ValueError("Unknown argument: "+scenario)
    model_inst.checkpoint_every = CHECKPOINT_EVERY
    if start_episode > 1:
        model_inst.reseed_for_continuing()
        print(f"Continuing {agent_type}'s training from episode {start_episode}")
    if training and society_mix != "homogeneous":
        record_agent_types(checkpoint_path, model_inst.get_living_agents())
    convergence = None
    if training and args.until_converged:
        #assessed from the run's model episode report, so it must be written
        if not write_data:
            raise SystemExit("--until-converged needs the run's data written (--write-data y): convergence is assessed from its model episode report")
        convergence = ConvergenceMonitor(results_dir()+"model_episode_reports_"+file_string+".csv",
                                         results_dir()+CONVERGENCE_PREFIX+file_string+".json", model_inst.min_epsilon,
                                         max_episodes=args.convergence_max_episodes)
    run_simulation(model_inst,render,log_wandb,wandb_project,convergence)
    if _stop_requested:
        raise RunStopped(signal.Signals(_stop_requested[0]).name)

def agent_types_to_run(society_mix):
    #in a mixed society half the agents are baseline, so baseline alone isn't run
    return AGENT_TYPES[1:] if society_mix == "heterogeneous" else AGENT_TYPES

def run_all(scenario,society_mix,checkpoint_path,num_agents,num_start_berries,num_allocations,max_width,max_height,max_episodes,max_days,training,write_data,track_norms,render,log_wandb,wandb_project=None,seed=None,norms_module_type="rule_based",seasons=False,season_length=DEFAULT_SEASON_LENGTH,allotment_regrowth_delays=None,mixed_allotments="split",start_episodes=None,commons_parameters=None,training_config=None):
    for agent_type in agent_types_to_run(society_mix):
        start_episode = start_episodes.get(agent_type, 1) if start_episodes else 1
        create_and_run_model(scenario,society_mix,checkpoint_path,num_agents,num_start_berries,num_allocations,agent_type,max_width,max_height,max_episodes,max_days,training,write_data,track_norms,render,log_wandb,wandb_project,seed,norms_module_type,seasons,season_length,allotment_regrowth_delays,mixed_allotments,start_episode,commons_parameters,training_config)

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

def run_fruit_market(training, seed, log=None, training_config=None):
    """
    Train or test agents in Melting Pot's Fruit Market (docs/fruit_market_design.md), asking for its options
    training_config -- the training parameters to use instead of configs/training/fruit_market.yaml's (None: that file's; when testing,
        the ones the checkpoint was trained with)
    """
    from src.training_config import TrainingConfig
    scenario_config = training_config_for_scenario("fruit_market")
    from src.fruit_market.backend import meltingpot_available, INSTALL_HINT
    if not meltingpot_available():
        print(INSTALL_HINT)
        return
    from src.fruit_market.model import FruitMarketModel
    mode = "train" if training else "test"
    if training:
        settings = get_fruit_market_settings_input()
        max_episodes = 0
    else:
        checkpoint_root, _ = get_checkpoint_input()
        checkpoint_path, settings = fruit_market_test_settings(checkpoint_root)
        max_episodes = get_number_input(f"How many episodes do you want to test? Press enter for {FRUIT_MARKET_TEST_EPISODES}: ", int, FRUIT_MARKET_TEST_EPISODES, 1, None,
                                        out_of_range="Invalid choice. Must be at least 1.")
    society_mix = get_input(f"What mix of society do you want to {mode} {SOCIETY_MIXES}: ", f"Invalid society mix. Please choose {SOCIETY_MIXES}: ", SOCIETY_MIXES, PAPER_DEFAULTS["society_mix"])
    types = AGENT_TYPES + ["all"]
    agent_type = get_input(f"What type of agent do you want to implement {types}: ", f"Invalid agent type. Please choose {types}: ", types, PAPER_DEFAULTS["agent_type"])
    write_data = write_data_input("data", PAPER_DEFAULTS["write_data"])
    agent_types = agent_types_to_run(society_mix) if agent_type == "all" else [agent_type]
    if recorded_run():
        enter_run_folder(mode, fruit_market_file_string(False, settings, society_mix, "x")[:-len("_x")], agent_type,
                         {"scenario": "fruit_market", **settings, "society_mix": society_mix, "agent_type": agent_type, "write_data": write_data,
                          "max_episodes": max_episodes, "checkpoint": None if training else checkpoint_path,
                          "training_config": (training_config or scenario_config).to_dict()})
    track_norms = False
    norms_module_type = NORMS_MODULE_TYPES[0]
    start_episodes = {}
    if training:
        training_config = training_config or scenario_config
        checkpoint_path = training_checkpoint_path(fruit_market_checkpoint_name(settings["max_days"], settings["grappling"], settings["well_being"], settings["sanction"],
                                                                                settings["observation"], seed, society_mix), settings["num_agents"])
        if run_folder_layout():
            #the run folder's checkpoint/ holds this run's checkpoint alone (--run-folder)
            checkpoint_path = RUN_FOLDER_CHECKPOINT_DIR+str(settings["num_agents"])+"_agents/"
        start_episodes = get_continue_training_input(checkpoint_path, agent_types, society_mix,
                                                     {t: fruit_market_file_string(True, settings, society_mix, t) for t in agent_types}, report_prefix="fm_model_episode_reports_")
        #the training config is recorded only when it isn't the scenario's own, so runs trained with other parameters can't share a checkpoint
        recorded_config = {} if training_config == scenario_config else {"training_config": training_config.to_dict()}
        prepare_training_checkpoints(checkpoint_path, agent_types, {**settings, "seed": seed, "society_mix": society_mix, **recorded_config}, society_mix, continuing=start_episodes)
        print("Model variables will be written into", checkpoint_path)
    else:
        if training_config is None:
            training_config = TrainingConfig(**settings["training_config"]) if "training_config" in settings else scenario_config
        track_norms = write_data_input("norms", PAPER_DEFAULTS["track_norms"])
        if track_norms:
            norms_module_type = get_input(f"Which norms module do you want to use {NORMS_MODULE_TYPES}: ", f"Invalid norms module. Please choose {NORMS_MODULE_TYPES}: ", NORMS_MODULE_TYPES,
                                          PAPER_DEFAULTS["norms_module_type"])
    #training is seeded from the seed; testing from --test-seed, whatever the training seed, so every trained society faces the same episodes
    run_seed = seed if training else args.test_seed
    def run_types():
        for this_type in agent_types:
            start_episode = start_episodes.get(this_type, 1)
            file_string = fruit_market_file_string(training, settings, society_mix, this_type)
            type_checkpoint_path = society_checkpoint_path(checkpoint_path, society_mix, this_type) if training else loading_checkpoint_path(checkpoint_path, society_mix, this_type)
            model_inst = FruitMarketModel(society_mix, settings["num_agents"], this_type, max_episodes, settings["max_days"], training, type_checkpoint_path, write_data,
                                          track_norms, file_string, run_seed, norms_module_type, start_episode, settings["grappling"], settings["well_being"],
                                          settings["sanction"], settings["observation"], training_config=training_config)
            model_inst.checkpoint_every = CHECKPOINT_EVERY
            if start_episode > 1:
                model_inst.reseed_for_continuing()
                print(f"Continuing {this_type}'s training from episode {start_episode}")
            if training and society_mix != "homogeneous":
                record_agent_types(type_checkpoint_path, model_inst.get_living_agents())
            run_simulation(model_inst, False, log is not None, log)
            model_inst.backend.close()
    run_recorded(run_types)

class RemovedOption(argparse.Action):
    """
    Fails with a message saying the option isn't a flag, whatever value it is given
    """
    def __call__(self, parser, namespace, values, option_string=None):
        parser.error(f"{option_string} is not an option: {REMOVED_OPTIONS[option_string]}")

def enter_run_folder(mode, condition, society, configuration):
    """
    With --output-root, work in the run's own folder (src/run_record.py) and record the run there: everything the run writes lands in
    it, and its output is logged to run.log. A complete run stops here (relaunching it does nothing); an incomplete or failed training
    run is continued from its checkpoint (or restarted, if it stopped before saving one), and an incomplete or failed test run is
    restarted, its earlier outputs moved aside (into data/incomplete_<time>/), never overwritten
    """
    seed_label = f"seed_{args.seed}" if mode == "train" else f"train_seed_{args.seed}"
    #--run-folder names the folder outright (the final experiments' layout, src/final_runs.py); otherwise it is named from the settings
    folder = os.path.abspath(args.run_folder if args.run_folder is not None else
                             run_folder(args.output_root, args.experiment, mode, condition, society, seed_label))
    os.makedirs(folder, exist_ok=True)
    os.chdir(folder)
    log_to_folder(folder)
    status = read_status(folder)
    if status == "complete" and mode == "train" and args.until_converged and not training_finished(folder):
        #a training run that stopped when exploration decayed (or before converging) trains on from its checkpoint until converged
        print(f"{folder} is complete, but its learning hasn't converged: continuing it from its checkpoint until it has.")
        args.continue_run = "y"
    elif status == "complete":
        print(f"{folder} is complete: nothing to do.")
        raise SystemExit(0)
    if status == "running":
        raise SystemExit(f"{folder} is already running (see its status.json).")
    #the folders a run writes into: data/results and data/model_variables, or in a run folder's own layout reports/ and checkpoint/
    outputs = ([RUN_FOLDER_RESULTS_DIR.rstrip("/"), RUN_FOLDER_CHECKPOINT_DIR.rstrip("/")] if run_folder_layout() else
               [os.path.join("data", "results"), os.path.join("data", "model_variables")])
    if status in ["incomplete", "failed", "stopped"] and any(os.path.isdir(output) for output in outputs):
        saved = glob.glob(os.path.join(outputs[1], "**", "progress.json"), recursive=True)
        if mode == "train" and saved:
            print(f"{folder} stopped partway ({status}): continuing it from its checkpoint.")
            args.continue_run = "y"
        else:
            aside = ("" if run_folder_layout() else "data/") + "incomplete_" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            os.makedirs(aside)
            for output in outputs:
                if os.path.isdir(output):
                    os.replace(output, os.path.join(aside, os.path.basename(output)))
            print(f"{folder} stopped partway ({status}): starting it again; its earlier outputs are in {aside}.")
    write_run_record(folder, {**configuration, "mode": mode, "condition": condition, "society": society, "seed": args.seed,
                              "test_seed": args.test_seed if mode == "test" else None, "experiment": args.experiment,
                              "checkpoint_every": args.checkpoint_every, "num_threads": args.num_threads, "folder": folder,
                              **({"until_converged": True, "convergence_max_episodes": args.convergence_max_episodes}
                                 if mode == "train" and args.until_converged else {})})
    write_status(folder, "running")
    return folder

def recorded_run():
    """Whether this run works in a folder of its own, recorded there (--output-root or --run-folder)"""
    return args.output_root is not None or args.run_folder is not None

def run_recorded(run):
    """
    Call run(), recording in the run's status.json (with --output-root) whether it completed or failed
    """
    if not recorded_run():
        return run()
    for stop_signal in STOP_SIGNALS:
        signal.signal(stop_signal, request_stop)
    try:
        result = run()
    except RunStopped as stopped:
        write_status(os.getcwd(), "stopped", signal=str(stopped))
        raise SystemExit(STOPPED_EXIT_CODE)
    except BaseException as error:
        write_status(os.getcwd(), "failed", error=f"{type(error).__name__}: {error}")
        raise
    write_status(os.getcwd(), "complete")
    return result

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
        print(f"{data_type} will be written into {results_dir().rstrip('/')}.")
    elif write_data == "n":
        write_data = False
    return write_data

#########################################################################################

parser = argparse.ArgumentParser(description="Program options")
parser.add_argument("option", choices=["test", "train", "graphs", "experiments", "sweep"],
                    help="Choose the program operation (experiments: run every run of an experiment file, see src/experiments.py; sweep: "
                         "the learning-parameter sweep, see docs/learning_sweep.md)")
parser.add_argument("experiment_file", nargs="?", default=None, help="experiments: the experiment file (configs/experiments/*.yaml)")
experiments = parser.add_argument_group("experiments")
experiments.add_argument("--max-workers", type=int, default=1, help="Runs at once")
experiments.add_argument("--list", action="store_true", help="Only print each run's command")
experiments.add_argument("--status", action="store_true", help="Only summarise each run's status")
#the final experiments (src/final_runs.py, experiment files with kind: final_training)
final = parser.add_argument_group("final experiments", "An experiment file with kind: final_training (src/final_runs.py, docs/final_training.md)")
final.add_argument("--freeze", action="store_true", help="Validate the experiment, copy its files once and write its manifest")
final.add_argument("--allow-dirty", action="store_true", help="Freeze with uncommitted code changes (recorded in the manifest)")
final.add_argument("--preflight", action="store_true", help="Check determinism and exact continuation, and time the runs, in a scratch folder")
final.add_argument("--preflight-episodes", type=int, default=40, help="Episodes in each preflight run")
final.add_argument("--verify", action="store_true", help="After training: check every run, record checkpoint checksums, mark training complete")
final.add_argument("--job-scripts", action="store_true", help="Write one Slurm script per society to the experiment's jobs/")
final.add_argument("--time", default="24:00:00", help="Job scripts: --time (at most 24:00:00)")
final.add_argument("--cpus-per-task", type=int, default=1, help="Job scripts: CPUs for each seed's run")
final.add_argument("--account", default=None, help="Job scripts: Slurm account")
final.add_argument("--partition", default=None, help="Job scripts: Slurm partition")
final.add_argument("--setup", default=None, help="Job scripts: a file of lines to run first (e.g. module load cray-python, activating an environment)")
final.add_argument("--retry-failed", action="store_true", help="Also retry failed runs (their earlier log is kept)")
final.add_argument("--only", nargs="+", default=None, help="Only these runs (ids as the manifest gives them, e.g. train/baseline/seed_1)")
final.add_argument("--phase", choices=["train", "test", "all"], default="all", help="Training, testing (once training is verified), or both")
#the learning-parameter sweep (src/sweep/engine/cli.py, docs/learning_sweep.md); --list, --status, --allow-dirty and the job script options
#(--time, --account, --partition, --setup) are shared with the experiments
sweep = parser.add_argument_group("sweep", "python run.py sweep (--harvest | --fruitmarket): the learning-parameter sweep")
sweep.add_argument("--harvest", action="store_true", help="Sweep harvest's learning parameters")
sweep.add_argument("--fruitmarket", action="store_true", help="Sweep Fruit Market's learning parameters")
sweep.add_argument("--sweep-file", default=None, help="The sweep file (default configs/sweeps/<environment>_learning.yaml)")
sweep.add_argument("--step", choices=["A1", "A2"], default=None, help="Run only this step")
sweep.add_argument("--workers", type=int, default=None, help="Runs at once")
sweep.add_argument("--dry-run", action="store_true", help="Only say what would run")
sweep.add_argument("--summarise", action="store_true", help="Rewrite each step's summaries")
sweep.add_argument("--write-final", action="store_true", help="Write the chosen learning parameters to configs/training/<environment>_learning.yaml")
sweep.add_argument("--config", default=None, help="--write-final: the configuration (e.g. A2:c03; default the last step's winner)")
sweep.add_argument("--force", action="store_true", help="--write-final: replace an existing file")
sweep.add_argument("--smoke", action="store_true", help="The whole pipeline with tiny budgets, in sweeps/<environment>/smoke/")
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
runs.add_argument("--num-threads", type=int, default=None, help="TensorFlow's intra- and inter-op threads, so runs can share a machine")
runs.add_argument("--checkpoint-every", type=int, default=1, help="Training saves its checkpoint every this many episodes (and at the end)")
runs.add_argument("--until-converged", action="store_true",
                  help="Training trains on at the exploration floor until its learning has converged (src/convergence.py), or it reaches "
                       "--convergence-max-episodes; a complete run that hasn't converged is continued")
runs.add_argument("--convergence-max-episodes", type=int, default=CONVERGENCE_MAX_EPISODES,
                  help=f"With --until-converged, training stops at this episode, converged or not (default {CONVERGENCE_MAX_EPISODES})")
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
answers.add_argument("--test-episodes", type=int, help=f"Episodes in a test run (default {MAX_EPISODES}; Fruit Market {FRUIT_MARKET_TEST_EPISODES})")
answers.add_argument("--steps", type=int, help="Fruit Market: steps in each episode")
answers.add_argument("--players", type=int, help="Fruit Market: players")
answers.add_argument("--grappling", choices=["y", "n"], help="Fruit Market")
answers.add_argument("--well-being", help="Fruit Market")
answers.add_argument("--sanction-mode", help="Fruit Market")
answers.add_argument("--observation", help="Fruit Market")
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
CHECKPOINT_EVERY = args.checkpoint_every
if args.run_folder is not None and args.option in ["train", "test"]:
    #before any model is built, so every report and checkpoint path is the run folder's own
    use_run_folder_layout()

#argparse only accepts test, train or graphs
if args.option == "sweep":
    from src.sweep.engine.cli import main as run_sweep
    raise SystemExit(run_sweep(args))

if args.option == "experiments":
    #every run of an experiment, each a run.py train or test command in a process of its own
    from src.experiments import main as run_experiments
    if args.experiment_file is None:
        parser.error("experiments needs an experiment file, e.g. python run.py experiments configs/experiments/example.yaml")
    from src import final_runs
    if final_runs.is_final_experiment(args.experiment_file):
        #the final experiments: frozen, then run, checked and verified (src/final_runs.py)
        raise SystemExit(final_runs.main(args.experiment_file, args))
    final_only = [flag for flag, on in [("--freeze", args.freeze), ("--preflight", args.preflight), ("--verify", args.verify),
                                        ("--job-scripts", args.job_scripts), ("--only", args.only), ("--retry-failed", args.retry_failed)] if on]
    if final_only:
        parser.error(f"{', '.join(final_only)} are for final experiment files (kind: final_training, src/final_runs.py)")
    raise SystemExit(run_experiments(args.experiment_file, args.max_workers, args.list, args.status))

if args.option == "test" or args.option == "train":
    #the mode decides learning, exploration, saving and outputs; any scenario, with or without seasons, runs in either mode
    training = args.option == "train"
    mode = "train" if training else "test"
    scenario = get_input(f"What type of scenario do you want to {mode} in {SCENARIO_TYPES}: ", f"Invalid scenario. Please choose {SCENARIO_TYPES}: ", SCENARIO_TYPES,
                         PAPER_DEFAULTS["train_scenario" if training else "test_scenario"])
    #the training parameters: the scenario's own file in configs/training/, unless --training-config gives another
    training_config = load_training_config(args.training_config) if args.training_config else training_config_for_scenario(scenario)
    if scenario == "fruit_market":
        #Fruit Market has its own options (see run_fruit_market); none of the harvest scenarios' are asked
        run_fruit_market(training, args.seed, args.log, None if args.training_config is None else training_config)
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
    config_name = None
    if training:
        #the delays allotments actually regrow with, so the name says which were used
        delays = allotment_regrowth_delays
        if scenario == "allotment" and delays is None:
            delays = AllotmentHarvest.default_regrowth_delays(num_allocations)
        #a run with another training config (e.g. other rewards) is named after its file, so it never meets the scenario's own run
        config_name = None if training_config == DEFAULT_TRAINING_CONFIG else training_config_name(args.training_config or scenario_config_path(scenario))
        checkpoint_path = training_checkpoint_path(training_checkpoint_name(scenario, seasons, season_length, num_allocations, delays, max_days, args.seed, society_mix, mixed_allotments, commons_parameters, config_name), num_agents)
        if run_folder_layout():
            #the run folder's checkpoint/ holds this run's checkpoint alone; its settings are in run.json and checkpoint's settings.json
            checkpoint_path = RUN_FOLDER_CHECKPOINT_DIR+str(num_agents)+"_agents/"
    else:
        checkpoint_path = checkpoint_root+str(num_agents)+"_agents/"
        max_days = get_max_days_input(checkpoint_name, checkpoint_path)
        #testing uses the training config the checkpoint was trained with (e.g. its rewards), unless --training-config gives another
        recorded_config = checkpoint_training_config(checkpoint_path)
        if args.training_config is None and recorded_config is not None:
            training_config = TrainingConfig(**recorded_config)
            print(f"Testing with the training config the checkpoint was trained with (recorded in {checkpoint_path}settings.json).")
        elif args.training_config is not None and training_config != DEFAULT_TRAINING_CONFIG:
            #a test given the training config its agents were trained with is named after it (as their training run is), so tests of
            #agents trained with different configs (e.g. rewards) never share a folder; it must be the config the checkpoint records
            trained_with = TrainingConfig(**recorded_config) if recorded_config is not None else DEFAULT_TRAINING_CONFIG
            if training_config != trained_with:
                raise SystemExit(f"{args.training_config} isn't the training config the checkpoint in {checkpoint_path} was trained with "
                                 f"(recorded in its settings.json)")
            config_name = training_config_name(args.training_config)
    #########################################################################################
    if recorded_run():
        condition = harvest_condition(scenario, seasons, season_length, num_allocations, mixed_allotments, society_mix, num_agents, max_days,
                                      commons_parameters, config_name)
        enter_run_folder(mode, condition, agent_type,
                         {"scenario": scenario, "seasons": seasons, "season_length": season_length if seasons else None, "max_days": max_days,
                          "society_mix": society_mix, "agent_type": agent_type, "num_agents": num_agents, "num_allocations": num_allocations,
                          "mixed_allotments": mixed_allotments, "commons_parameters": commons_parameters, "write_data": write_data, "max_episodes": max_episodes,
                          "checkpoint": None if training else checkpoint_path, "training_config": training_config.to_dict()})
    norms_module_type = NORMS_MODULE_TYPES[0]
    start_episodes = {}
    if training:
        training_types = agent_types_to_run(society_mix) if agent_type == "all" else [agent_type]
        #a run that has already saved here can only be continued, never overwritten
        start_episodes = get_continue_training_input(checkpoint_path, training_types, society_mix,
                                                     {t: output_file_string(training, scenario, seasons, allotment_regrowth_delays, mixed_allotments, society_mix, t)
                                                      for t in training_types})
        prepare_training_checkpoints(checkpoint_path, training_types,
                                     {"scenario": scenario, "seasons": seasons, "season_length": season_length if seasons else None,
                                      "num_allocations": num_allocations, "allotment_regrowth_delays": allotment_regrowth_delays,
                                      "max_days": max_days, "seed": args.seed, "num_agents": num_agents, "society_mix": society_mix,
                                      "mixed_allotments": mixed_allotments if scenario == "allotment" and society_mix != "homogeneous" else None,
                                      **({"commons_parameters": commons_parameters} if commons_parameters else {}),
                                      #allotment agents always can throw between allotments; recorded for allotment only, so the settings
                                      #of other scenarios' checkpoints (and of allotment checkpoints trained with it on) still match
                                      **({"throw_between_allotments": True} if scenario == "allotment" else {}),
                                      #recorded only when it isn't the harvest scenarios' own, so runs trained with other parameters can't share a checkpoint
                                      **({"training_config": training_config.to_dict()} if training_config != DEFAULT_TRAINING_CONFIG else {})},
                                     society_mix, continuing=start_episodes)
        print("Model variables will be written into",checkpoint_path)
        track_norms = False
        render = False
    else:
        track_norms = write_data_input("norms", PAPER_DEFAULTS["track_norms"])
        if track_norms:
            norms_module_type = get_input(f"Which norms module do you want to use {NORMS_MODULE_TYPES}: ", f"Invalid norms module. Please choose {NORMS_MODULE_TYPES}: ", NORMS_MODULE_TYPES,
                                          PAPER_DEFAULTS["norms_module_type"])
        render = get_input("Do you want to render the simulation? (y, n): ", "Invalid choice. Please choose 'y' or 'n': ", ["y", "n"], PAPER_DEFAULTS["render"])
        render = get_bool(render)
     #########################################################################################
    if args.log is not None:
        log_wandb = True
        wandb_project = args.log
    else:
        log_wandb = False
        wandb_project = None
    #training is seeded from --seed; testing from --test-seed, whatever the training seed, so every trained society faces the same episodes
    run_seed = args.seed if training else args.test_seed
    if agent_type == "all":
        run_recorded(lambda: run_all(scenario,society_mix,checkpoint_path,num_agents,NUM_BERRIES,num_allocations,MAX_WIDTH,MAX_HEIGHT,max_episodes,max_days,training,write_data,track_norms,render,log_wandb,wandb_project,seed=run_seed,norms_module_type=norms_module_type,seasons=seasons,season_length=season_length,allotment_regrowth_delays=allotment_regrowth_delays,mixed_allotments=mixed_allotments,start_episodes=start_episodes,commons_parameters=commons_parameters,training_config=training_config))
    else:
        run_recorded(lambda: create_and_run_model(scenario,society_mix,checkpoint_path,num_agents,NUM_BERRIES,num_allocations,agent_type,MAX_WIDTH,MAX_HEIGHT,max_episodes,max_days,training,write_data,track_norms,render,log_wandb,wandb_project,seed=run_seed,norms_module_type=norms_module_type,seasons=seasons,season_length=season_length,allotment_regrowth_delays=allotment_regrowth_delays,mixed_allotments=mixed_allotments,start_episode=start_episodes.get(agent_type, 1),commons_parameters=commons_parameters,training_config=training_config))
#########################################################################################
elif args.option == "graphs":
    graph_runs = ["current_run", "50_days", "200_days", "paper"]
    run_name = get_input(f"What run do you want to generate graphs for (paper reproduces the graphs in the paper) {graph_runs}: ", f"Invalid name of run. Please choose {graph_runs}: ", graph_runs,
                         PAPER_DEFAULTS["graph_run"])
    scenario = get_input(f"What type of scenario do you want to generate graphs for {HARVEST_SCENARIO_TYPES}: ", f"Invalid scenario. Please choose {HARVEST_SCENARIO_TYPES} ", HARVEST_SCENARIO_TYPES,
                         PAPER_DEFAULTS["test_scenario"])
    print("Graphs will be saved in data/results/current_run")
    if run_name == "paper":
        generate_paper_graphs(scenario)
    else:
        num_agents = int(get_input(f"How many agents {NUM_AGENTS_OPTIONS}: ", f"Invalid number of agents. Please choose {NUM_AGENTS_OPTIONS}: ", NUM_AGENTS_OPTIONS, PAPER_DEFAULTS["num_agents"]))
        seasons = get_bool(get_input("Did the run have seasons? (y, n): ", "Invalid choice. Please choose 'y' or 'n': ", ["y", "n"], PAPER_DEFAULTS["seasons"]))
        society_mix = get_input(f"What mix of society was it {SOCIETY_MIXES}: ", f"Invalid society mix. Please choose {SOCIETY_MIXES}: ", SOCIETY_MIXES, PAPER_DEFAULTS["society_mix"])
        mixed_allotments = "split"
        if scenario == "allotment" and society_mix == "heterogeneous":
            separate = get_bool(get_input("Did each agent type have separate allotments? (y, n): ", "Invalid choice. Please choose 'y' or 'n': ", ["y", "n"], "n"))
            mixed_allotments = "separate" if separate else "split"
        process_norms = get_bool(get_input("Did the run write rule-based norms to file? (y, n): ", "Invalid choice. Please choose 'y' or 'n': ", ["y", "n"], PAPER_DEFAULTS["track_norms"]))
        generate_graphs(scenario,run_name,num_agents,seasons,mixed_allotments=mixed_allotments,society_mix=society_mix,process_norms=process_norms)
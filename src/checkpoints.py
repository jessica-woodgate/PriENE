from src.exceptions import CheckpointExistsException
import csv
import glob
import json
import os
import re

#checkpoints trained before checkpoints were named by their settings, in data/model_variables/<run>/; 200_days is the paper's
RUN_OPTIONS = ["current_run", "50_days", "200_days"]
DEFAULT_CHECKPOINT = "200_days"
CHECKPOINTS_DIR = "data/model_variables/"
#results and checkpoints made before multi-seed runs, moved out of the way (archive_data/<environment>/<date>/results and
#.../model_variables): read, never written to. The paper's runs (ARCHIVED_RUNS) are read from there
ARCHIVE_DIR = "archive_data/harvest/2026-11-17/"
ARCHIVED_CHECKPOINTS_DIR = ARCHIVE_DIR+"model_variables/"
ARCHIVED_RESULTS_DIR = ARCHIVE_DIR+"results/"
ARCHIVED_RUNS = ["50_days", "200_days"]
PAPER_CHECKPOINTS = ARCHIVED_CHECKPOINTS_DIR+"200_days/"
#training saves into data/model_variables/trained/<name from its settings>/<n>_agents/<agent type>/, never overwriting a checkpoint;
#a mixed society saves into .../<n>_agents/<agent type>_with_baseline/<agent type or baseline>/, with AGENT_TYPES_FILE saying which agent is which type
TRAINED_DIR = CHECKPOINTS_DIR+"trained/"
SETTINGS_FILE = "settings.json"
AGENT_TYPES_FILE = "agent_types.json"
#beside each agent's networks: the last episode they were saved after, so a stopped training run can be continued from the next
PROGRESS_FILE = "progress.json"
MIXED_SUFFIX = "_with_baseline"

#checkpoint names: src/run_interface/naming.py (every name a run has), imported here so existing imports keep working
from src.run_interface.naming import fruit_market_checkpoint_name, training_checkpoint_name  # noqa: F401, E402

def training_checkpoint_path(name, num_agents, trained_dir=TRAINED_DIR):
    return trained_dir+name+"/"+str(num_agents)+"_agents/"

def society_checkpoint_path(checkpoint_path, society_mix, agent_type):
    """
    Folder holding a training run's <type>/agent_<id> checkpoints: checkpoint_path for a society of one type, or its own folder for
    agent_type trained with baseline agents, since baseline agents trained alongside each agent type learn differently
    """
    if society_mix == "homogeneous":
        return checkpoint_path
    return checkpoint_path+agent_type+MIXED_SUFFIX+"/"

def training_folder(checkpoint_path, society_mix, agent_type):
    """
    Folder a training run of agent_type saves every one of its agents into: <type>/ of a society of one type, or the mixed society's folder
    """
    if society_mix == "homogeneous":
        return checkpoint_path+agent_type+"/"
    return society_checkpoint_path(checkpoint_path, society_mix, agent_type)

def record_progress(agent_path, episode):
    #written beside it and moved into place, so a run stopped while recording leaves the last record whole
    writing_path = agent_path+PROGRESS_FILE+".writing"
    with open(writing_path, "w") as file:
        json.dump({"episode": episode}, file)
    os.replace(writing_path, agent_path+PROGRESS_FILE)

def finished_episode(folder, report_path=None):
    """
    Last episode a stopped training run (saving into folder) finished: the last every agent saved its networks after, and that its report
    has a row for, if it wrote one (runs saved before progress was recorded go by their report alone); None if neither says
    """
    episodes = []
    for path in glob.glob(folder+"**/"+PROGRESS_FILE, recursive=True):
        with open(path) as file:
            episodes.append(json.load(file)["episode"])
    if report_path is not None and os.path.exists(report_path):
        with open(report_path) as file:
            reported = [int(float(row["episode"])) for row in csv.DictReader(file)]
        if reported:
            episodes.append(reported[-1])
    return min(episodes) if episodes else None

def loading_checkpoint_path(checkpoint_path, society_mix, agent_type):
    """
    Folder a test run loads <type>/agent_<id> checkpoints from: for a mixed society, the agents trained together if checkpoint_path has
    them, otherwise each type's own agents (e.g. the paper's agents, each type trained in a society of its own type)
    """
    mixed_path = society_checkpoint_path(checkpoint_path, society_mix, agent_type)
    return mixed_path if os.path.isdir(mixed_path) else checkpoint_path

def record_agent_types(society_path, agents):
    """
    Write which type each agent is, as agent_<id>: type, beside a mixed society's checkpoints
    """
    with open(society_path+AGENT_TYPES_FILE, "w") as file:
        json.dump({f"agent_{agent.unique_id}": agent.agent_type for agent in sorted(agents, key=lambda a: a.unique_id)}, file, indent=4)

def recorded_agent_types(society_path):
    path = society_path+AGENT_TYPES_FILE
    if not os.path.exists(path):
        return None
    with open(path) as file:
        return json.load(file)

def prepare_training_checkpoints(checkpoint_path, agent_types, settings, society_mix="homogeneous", continuing=()):
    """
    Check no agent type would overwrite a checkpoint before any training starts (except the agent types in continuing, whose stopped runs
    are being continued), and record the settings next to the checkpoints (an existing record must match, so agent types trained
    separately, or a run and its continuation, share one set of settings)
    """
    folders = [training_folder(checkpoint_path, society_mix, agent_type) for agent_type in agent_types if agent_type not in continuing]
    existing = [folder for folder in folders if os.path.exists(folder)]
    if existing:
        raise CheckpointExistsException(", ".join(existing))
    settings_path = checkpoint_path+SETTINGS_FILE
    if os.path.exists(settings_path):
        with open(settings_path) as file:
            recorded = json.load(file)
        if recorded != settings:
            raise ValueError(f"{settings_path} records different settings {recorded} from this run's {settings}")
    else:
        os.makedirs(checkpoint_path, exist_ok=True)
        #written beside it and moved into place, so a run starting at the same time (e.g. another agent type's job) never reads it half-written
        writing_path = f"{settings_path}.{os.getpid()}.writing"
        with open(writing_path, "w") as file:
            json.dump(settings, file, indent=4)
        os.replace(writing_path, settings_path)

def resolve_checkpoint(value, trained_dir=TRAINED_DIR, checkpoints_dir=CHECKPOINTS_DIR):
    """
    Folder (holding <n>_agents folders) for a checkpoint chosen to test: "" for DEFAULT_CHECKPOINT, one of RUN_OPTIONS, a trained
    checkpoint's name, or a path to a folder; None if it is none of these
    """
    if value == "":
        value = DEFAULT_CHECKPOINT
    if value in ARCHIVED_RUNS:
        return ARCHIVED_CHECKPOINTS_DIR+value+"/"
    if value in RUN_OPTIONS:
        return checkpoints_dir+value+"/"
    if value in trained_checkpoints(trained_dir):
        return trained_dir+value+"/"
    if os.path.isdir(value):
        return value.rstrip("/")+"/"
    return None

def trained_checkpoints(trained_dir=TRAINED_DIR):
    return sorted(os.listdir(trained_dir)) if os.path.isdir(trained_dir) else []

def days_in_name(name):
    match = re.match(r"(\d+)_days", name)
    if match:
        return int(match.group(1))
    return None

def recorded_settings(checkpoint_path):
    """
    The settings recorded when the checkpoint in checkpoint_path was trained, or {} if it has none (e.g. the paper's checkpoints)
    """
    settings_path = checkpoint_path+SETTINGS_FILE
    if not os.path.exists(settings_path):
        return {}
    with open(settings_path) as file:
        return json.load(file)

def checkpoint_training_config(checkpoint_path):
    """
    The training config (as a dict) recorded when the checkpoint in checkpoint_path was trained, or None if it was trained with its
    scenario's own (which isn't recorded) or has no settings
    """
    return recorded_settings(checkpoint_path).get("training_config")

def checkpoint_max_days(checkpoint_name, checkpoint_path):
    """
    Days in each episode a checkpoint was trained with: from the run's name or the last folder of its path (e.g. 200_days), or from the
    settings recorded when it was trained (None if neither says)
    """
    max_days = days_in_name(os.path.basename(checkpoint_name.rstrip("/")))
    if max_days is not None:
        return max_days
    settings_path = checkpoint_path+SETTINGS_FILE
    if os.path.exists(settings_path):
        with open(settings_path) as file:
            return json.load(file)["max_days"]
    return None

def checkpoint_in_run_folder(path):
    """
    The checkpoint folder a training run made with --output-root saved into (its only folder in data/model_variables/trained/, or its
    checkpoint/ in a run folder's own layout), if path is such a run's folder (it has a run.json); None otherwise
    """
    if not path or not os.path.exists(os.path.join(path, "run.json")):
        return None
    if os.path.isdir(os.path.join(path, "checkpoint")):
        return os.path.join(path, "checkpoint", "")
    trained = sorted(glob.glob(os.path.join(path, "data", "model_variables", "trained", "*", "")))
    if len(trained) != 1:
        raise SystemExit(f"{path} is a run's folder, but holds {len(trained)} trained checkpoints, not 1: {trained}")
    return trained[0]

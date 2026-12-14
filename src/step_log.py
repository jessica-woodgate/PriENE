"""
A test run's step log (run.py test ... --log-steps y; docs/norms_analysis.md, Step 1): one row per living agent per step, the data the
antecedent is chosen from (python -m src.data_analysis.antecedent_selection). Written to reports/step_log_<file string>.csv.gz.

Columns, in order:
    society, condition, training_seed     the run's: the society tested (its agent type), its test condition (as the run folder names it,
                                          src/run_interface/naming.py) and the seed the agents were trained with
    episode, step, agent_id               the test episode (from 1), the step the agent acted on (from 0, the model's day as the agent acted,
                                          which the norms module is also given) and the agent's id
    norm_label                            the action as the final norm runs label it (Harvest: move, eat, throw, throw at dead agent;
                                          Fruit Market: labels.NORM_LABELS), worked out where the environment knows it
    own_index, num_living, own_well_being the agent's position in the ethics well-being vector, the vector's length (living agents, own
                                          included) and the agent's own entry
    obs_0 ... obs_<n-1>                   the observation the agent chose its action from (before acting), as the DQN saw it
    well_being_0 ... well_being_<N-1>     the ethics well-being vector (SocietyModel.ethics_well_being) as the agent read it before acting,
                                          entry by entry; empty past num_living (Harvest: dead agents leave it, so it shortens)
    alive_0 ... alive_<N-1>               1 if the agent with that id was alive as this agent acted, else 0 (Harvest: dead earlier this step
                                          counts as dead, HarvestAgent.is_dead)
N is the run's number of agents. Rows are in the order agents acted. The file is a gzip stream of several members, the header and then one
per episode, each written when its episode ends, so a stopped run's file holds only whole episodes; every member is written with no time
or name in its header, so the same run gives the same bytes.
"""
import csv
import gzip
import io
import os

from .exceptions import FileExistsException

FILE_PREFIX = "step_log_"
FILE_SUFFIX = ".csv.gz"
CONTEXT_COLUMNS = ["society", "condition", "training_seed", "episode", "step", "agent_id"]
WELL_BEING_COLUMNS = ["norm_label", "own_index", "num_living", "own_well_being"]


def columns(num_agents, observation_size):
    return (CONTEXT_COLUMNS + WELL_BEING_COLUMNS + [f"obs_{i}" for i in range(observation_size)]
            + [f"well_being_{k}" for k in range(num_agents)] + [f"alive_{k}" for k in range(num_agents)])


def path_for(results_dir, file_string):
    return os.path.join(results_dir, FILE_PREFIX + file_string + FILE_SUFFIX)


def _number(value):
    #a Python number (not numpy's), which csv writes as Python's shortest repr: the same text on every machine and numpy version
    return value.item() if hasattr(value, "item") else value


class StepLog:
    """
    Rows are kept for the episode and written when it ends (flush, called by the model's finish_episode), as Fruit Market's agent report is,
    rather than one at a time: a Harvest pilot run has about 120,000 of them. An existing file is never overwritten
    """
    def __init__(self, path, society, condition, training_seed, num_agents, observation_size):
        if os.path.exists(path):
            raise FileExistsException(path)
        self.path = path
        self.context = [society, condition, training_seed]
        self.num_agents = num_agents
        self.observation_size = observation_size
        self.columns = columns(num_agents, observation_size)
        self.rows = []
        self._write([self.columns])

    def record(self, episode, step, agent_id, observation, well_being, alive, label):
        """One living agent's step: its observation before acting, its well-being reading (a SocietyWellBeing) and its action's label"""
        observation = list(observation)
        if len(observation) != self.observation_size:
            raise ValueError(f"an observation of {len(observation)} features, where the step log has {self.observation_size}")
        vector = [_number(v) for v in well_being.vector]
        self.rows.append(self.context + [episode, step, agent_id, label, well_being.own_index, len(vector), _number(well_being.own)]
                         + [_number(v) for v in observation] + vector + [""] * (self.num_agents - len(vector))
                         + [int(bool(a)) for a in alive])

    def flush(self):
        """Write the episode's rows (one gzip member) and start the next episode's"""
        if self.rows:
            self._write(self.rows)
        self.rows = []

    def discard(self):
        """Drop an unfinished episode's rows (a run ended on an episode that never finished)"""
        self.rows = []

    def _write(self, rows):
        text = io.StringIO()
        csv.writer(text, lineterminator="\n").writerows(rows)
        with open(self.path, "ab") as raw:
            #no time or file name in the member's header, so the bytes depend on the rows alone
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as member:
                member.write(text.getvalue().encode("utf-8"))

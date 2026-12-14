"""
One description of a run: RunConfig, built once (by run.py's resolution, the experiment runner or the
sweeps) and passed down. Frozen, compared by value, and written to and read from YAML and run.json (to_dict, from_dict).

    RunConfig(mode="train", scenario=ScenarioConfig("allotment", {"seasons": True, "season_length": 25, "groups": 2}),
              society=SocietyConfig(mix="heterogeneous", agent_types="maximin", num_agents=6, layout="separate"),
              seeds=SeedConfig(training=7))

A scenario's own fields (ScenarioConfig.fields) are declared by its registry entry (src/run_interface/scenarios/), which also gives the values
derived from them (grid size, berries, regrowth delays, the commons' defaults).
"""
from dataclasses import asdict, dataclass, field, fields as dataclass_fields, replace

MODES = ("train", "test")
SOCIETY_MIXES = ("homogeneous", "heterogeneous")
#run.py's defaults: training seed 42 and test seed 1000 (the reference outputs depend on both)
DEFAULT_SEED = 42
DEFAULT_TEST_SEED = 1000


@dataclass(frozen=True)
class ScenarioConfig:
    name: str = "basic"
    #the scenario's own fields, as its registry entry declares them (e.g. seasons, season_length, groups, carrying_capacity, steps)
    fields: dict = field(default_factory=dict)

    def get(self, name, default=None):
        return self.fields.get(name, default)


@dataclass(frozen=True)
class SocietyConfig:
    mix: str = "homogeneous"
    #one agent type, or "all" (each type, one after another)
    agent_types: str = "all"
    num_agents: int = 4
    #how a mixed society shares the allotments (allotment, heterogeneous)
    layout: str = "split"


@dataclass(frozen=True)
class SeedConfig:
    #a training run's seed decides all its randomness; a test run's agents were trained with it
    training: int = DEFAULT_SEED
    #a test run's environment is reseeded from it every episode, whatever the training seed
    test: int = DEFAULT_TEST_SEED
    #what the run is for (configs/seeds.yaml): adhoc (a direct run), final, reward_trials, sweeps, reference, calibration, norms_pilot
    purpose: str = "adhoc"


@dataclass(frozen=True)
class EpisodeConfig:
    #days (harvest) or steps (Fruit Market) in each episode; None: the scenario's own, or a test's checkpoint's
    days: int = None
    #episodes in a test run; None: the scenario's default
    test_episodes: int = None


@dataclass(frozen=True)
class TrainingConfigRef:
    #one training config file, or its parts (src/training_config.py compose); None: the scenario's own (configs/training/)
    path: str = None
    learning: str = None
    rewards: str = None
    sanction: object = None
    #each file's SHA-256, filled in when resolved (recorded in run.json)
    hashes: dict = field(default_factory=dict)


@dataclass(frozen=True)
class CheckpointRef:
    #what a test run tests: a run folder, a trained checkpoint's name, a folder, or an archived run (200_days, 50_days)
    value: str = ""


@dataclass(frozen=True)
class OutputConfig:
    write_data: bool = True
    norms: bool = True
    norms_module: str = "rule_based"
    render: bool = False
    #log to this Weights & Biases project (run.py -l), or None
    wandb_project: str = None


@dataclass(frozen=True)
class FolderConfig:
    #None: today's locations (data/results/current_run/, data/model_variables/trained/)
    output_root: str = None
    experiment: str = "default"
    #a run folder named outright (its own layout: checkpoint/, reports/)
    run_folder: str = None


@dataclass(frozen=True)
class TrainingOptions:
    checkpoint_every: int = 1
    until_converged: bool = False
    convergence_max_episodes: int = 10000
    #continue a stopped training run whose checkpoint is outside a run folder: None asks (interactively), or refuses (otherwise)
    continue_run: bool = None


@dataclass(frozen=True)
class TestOptions:
    """A test run's agents and outputs for a sanction calibration's rollouts (docs/sanction_calibration.md §3.4), and the norms
    pilot's step log; a run at these defaults has none (RunConfig.test_options None), so its RunConfig and run.json are as before"""
    #agents act epsilon-greedily with this epsilon (1: a random society)
    test_epsilon: float = 0.0
    #how a random action is drawn: uniform (any allowed action) or by_type (an action type, then an action of it)
    random_actions: str = "uniform"
    #record every agent-step's unit sanctions (src/sanction_calibration/observer.py) in reports/sanction_observations_<file string>.npz
    observe_sanctions: bool = False
    #Fruit Market: write the agent report (fm_agent_reports_*.csv)
    agent_report: bool = True
    #write the step log (src/step_log.py, reports/step_log_<file string>.csv.gz): every living agent's observation, well-being and action
    #label at every step, which the norms antecedent is chosen from (docs/norms_analysis.md, Step 1)
    log_steps: bool = False
    #the rule-based norms' settings (src/norms_config.py; configs/norms/): the antecedent artefact, fitness, clipping, holding and
    #emergence. None: the norm code's defaults. Recorded in run.json with its SHA-256 and the artefact's
    norms_config: str = None


@dataclass(frozen=True)
class RunConfig:
    mode: str = "train"
    scenario: ScenarioConfig = field(default_factory=ScenarioConfig)
    society: SocietyConfig = field(default_factory=SocietyConfig)
    seeds: SeedConfig = field(default_factory=SeedConfig)
    episodes: EpisodeConfig = field(default_factory=EpisodeConfig)
    training: TrainingConfigRef = field(default_factory=TrainingConfigRef)
    checkpoint: CheckpointRef = None
    outputs: OutputConfig = field(default_factory=OutputConfig)
    folder: FolderConfig = field(default_factory=FolderConfig)
    training_options: TrainingOptions = field(default_factory=TrainingOptions)
    threads: int = None
    test_options: TestOptions = None

    def to_dict(self):
        """The YAML form: every part as a mapping (None parts left out)"""
        values = asdict(self)
        return {key: value for key, value in values.items() if value is not None}

    @classmethod
    def from_dict(cls, values):
        """A RunConfig from its YAML form (parts and keys left out take their defaults); unknown keys are refused"""
        parts = {f.name: f for f in dataclass_fields(cls)}
        unknown = sorted(set(values) - set(parts))
        if unknown:
            raise ValueError(f"unknown parts of a run: {unknown} (a run has {sorted(parts)})")
        kwargs = {}
        for name, value in values.items():
            kind = PART_TYPES.get(name)
            if kind is None or value is None:
                kwargs[name] = value
                continue
            known = {f.name for f in dataclass_fields(kind)}
            extra = sorted(set(value) - known)
            if extra:
                raise ValueError(f"unknown keys in {name}: {extra} ({name} has {sorted(known)})")
            kwargs[name] = kind(**value)
        return cls(**kwargs)

    def with_parts(self, **parts):
        return replace(self, **parts)


PART_TYPES = {"scenario": ScenarioConfig, "society": SocietyConfig, "seeds": SeedConfig, "episodes": EpisodeConfig,
              "training": TrainingConfigRef, "checkpoint": CheckpointRef, "outputs": OutputConfig, "folder": FolderConfig,
              "training_options": TrainingOptions, "test_options": TestOptions}

"""
A RunConfig from an existing run's record (its run.json, src/run_record.py), as run.py wrote them before RunConfig: its configuration
(the settings it ran with) and its command (the flags it was given). Used to name earlier runs again, and to read them.
"""
from .config import (CheckpointRef, EpisodeConfig, FolderConfig, OutputConfig, RunConfig, ScenarioConfig, SeedConfig, SocietyConfig,
                     TrainingConfigRef, TrainingOptions)


def _flag(command, name):
    return command[command.index(name) + 1] if name in command else None


def from_record(record):
    """The RunConfig of a run.json (record: its configuration, command and the rest)"""
    c = record["configuration"]
    command = record.get("command") or []
    scenario = c["scenario"]
    if scenario == "fruit_market":
        fields = {"steps": c["max_days"], "players": c["num_agents"], "grappling": c["grappling"], "well_being": c["well_being"],
                  "sanction_mode": c["sanction"], "observation": c["observation"]}
        days = c["max_days"]
    else:
        fields = {"seasons": bool(c.get("seasons"))}
        if c.get("seasons"):
            fields["season_length"] = c.get("season_length")
        if scenario in ("allotment", "capabilities"):
            fields["groups"] = c.get("num_allocations")
        if scenario == "commons" and c.get("commons_parameters"):
            fields.update(c["commons_parameters"])
        days = c.get("max_days")
    mode = c.get("mode", "train")
    return RunConfig(
        mode=mode, scenario=ScenarioConfig(scenario, fields),
        society=SocietyConfig(mix=c.get("society_mix", "homogeneous"), agent_types=c.get("agent_type", c.get("society", "all")),
                              num_agents=c.get("num_agents", 4), layout=c.get("mixed_allotments") or "split"),
        seeds=SeedConfig(training=c.get("seed"), test=c.get("test_seed") or 1000),
        episodes=EpisodeConfig(days=days, test_episodes=c.get("max_episodes") if mode == "test" else None),
        training=TrainingConfigRef(path=_flag(command, "--training-config")),
        checkpoint=CheckpointRef(c["checkpoint"]) if mode == "test" and c.get("checkpoint") else None,
        outputs=OutputConfig(write_data=bool(c.get("write_data", True))),
        folder=FolderConfig(output_root=_flag(command, "--output-root"), experiment=c.get("experiment", "default"),
                            run_folder=_flag(command, "--run-folder")),
        training_options=TrainingOptions(checkpoint_every=c.get("checkpoint_every") or 1, until_converged=bool(c.get("until_converged")),
                                         convergence_max_episodes=c.get("convergence_max_episodes") or 10000),
        threads=c.get("num_threads"))

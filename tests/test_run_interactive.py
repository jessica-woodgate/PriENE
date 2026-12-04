"""Interactive runs (src/run_interface/interactive.py): prompts from the fields, the summary, the saved YAML and the equivalent command"""
import json
import shlex

import yaml

from src.run_interface import interactive, resolve as rs


def scripted(answers):
    """read() giving answers in turn, then enter (the default) for any further prompt, and y to the confirmation (recording each prompt)"""
    asked = []

    def read(prompt):
        asked.append(prompt)
        if prompt.startswith("Run this?"):
            return "y"
        return answers.pop(0) if answers else ""
    return read, asked


def test_a_session_gives_the_same_run_and_yaml_as_its_equivalent_command(tmp_path):
    #allotment, seasons of 25, enter for 200 days, mixed, separate, maximin, 6 agents, a bad then a good number of allotments, seed 7
    answers = ["allotment", "y", "25", "", "heterogeneous", "maximin", "6", "x", "2", "separate", "7"]
    read, asked = scripted(answers)
    out = []
    session = interactive.session("train", read=read, write=out.append)
    assert session.config is not None, out
    assert session.config.scenario.fields == {"seasons": True, "season_length": 25, "groups": 2}
    assert session.config.society.layout == "separate" and session.config.society.num_agents == 6 and session.config.seeds.training == 7
    assert any("whole number" in line for line in out)
    #the RunConfig is recorded with the run, in its run folder's run.json
    saved = [line for line in out if line.startswith("Recorded with the run: ")][0].split(": ", 1)[1]
    assert "/runs/harvest/harvest_adhoc/train/allotment_" in saved and saved.endswith("/seed_7/maximin/run.json")
    command = [line for line in out if line.strip().startswith("or: ")][0].split("or: ", 1)[1]
    #run.py's own flag for the agent type (the field is agent_types)
    assert "--agent-type maximin" in command and "--agent-types" not in command
    #the command, resolved non-interactively, is the same run
    words = shlex.split(command)
    flags = {words[i][2:].replace("-", "_"): words[i + 1] for i in range(3, len(words) - 1, 2)}
    assert rs.resolve("train", flags=flags).config == session.config
    #and the run's record too (its run.json, holding the RunConfig as execute writes it), read from the run's folder
    (tmp_path / "run.json").write_text(json.dumps({"configuration": {"run_config": session.config.to_dict()}}))
    mode, values = rs.read_run_file(str(tmp_path))
    assert rs.resolve(mode, file_values=values).config == session.config
    #a RunConfig written as YAML is read the same way
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(session.config.to_dict(), sort_keys=False))
    assert rs.read_run_file(str(path)) == (mode, values)
    #only fields that apply were asked: no layout before the society was mixed, no Fruit Market field, no test field
    assert not any("steps" in prompt or "norms" in prompt for prompt in asked)


def test_an_answer_breaking_a_rule_is_refused_at_once(tmp_path):
    #3 allotments, then separate: refused at once (separate allotments need an even number), then split
    read, asked = scripted(["allotment", "", "", "heterogeneous", "maximin", "6", "3", "separate", "split"])
    out = []
    session = interactive.session("train", read=read, write=out.append)
    assert session.config is not None and session.config.society.layout == "split"
    assert any("separate allotments need an even number" in line for line in out)


def test_a_session_asks_only_what_isnt_given(tmp_path):
    read, asked = scripted([])
    session = interactive.session("train", flags={"scenario": "basic", "seed": "3", "num_agents": "4"}, read=read, write=lambda *a: None)
    assert session.config.seeds.training == 3 and not any("scenario" in p or "Training seed" in p for p in asked)


def test_the_summary_shows_every_condition_derived_values_seeds_and_what_the_run_will_do():
    r = rs.resolve("train", flags={"scenario": "allotment", "seasons": "y", "society_mix": "heterogeneous", "layout": "separate",
                                   "agent_types": "maximin", "num_agents": "6", "groups": "2", "seed": "7"})
    text = interactive.summary(r)
    for expected in ("Run (train)", "allotment", "layout", "separate", "flag", "grid 24 x 12", "berries 18", "regrowth delays 0-2",
                     "training 7 (adhoc)", "runs/harvest/harvest_adhoc/train/allotment_", "seed_7/maximin", "will", "start"):
        assert expected in text, expected


def test_the_summary_says_a_complete_run_does_nothing_and_a_stopped_one_continues(tmp_path):
    from src.run_record import write_status
    flags = {"scenario": "basic", "agent_types": "veto", "run_folder": str(tmp_path / "run")}
    (tmp_path / "run").mkdir()
    write_status(str(tmp_path / "run"), "complete")
    assert "do nothing" in interactive.summary(rs.resolve("train", flags=flags))
    write_status(str(tmp_path / "run"), "stopped")
    assert "continue" in interactive.summary(rs.resolve("train", flags=flags))
    assert "restart" in interactive.summary(rs.resolve("test", flags={**flags, "checkpoint": "200_days"}))


def test_a_session_with_problems_lists_them_and_runs_nothing(tmp_path):
    read, _ = scripted([""] * 20)
    out = []
    session = interactive.session("train", flags={"scenario": "basic", "groups": "3"}, read=read, write=out.append)
    assert session.config is None and out[0].startswith("Error: 1 problems") and "--groups: not a condition of basic" in out[1]
    assert not list(tmp_path.iterdir())


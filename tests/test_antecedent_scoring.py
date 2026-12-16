"""
The antecedent selection by balanced log-loss (src/data_analysis/antecedent_scoring.py, antecedent_selection.run_log_loss;
docs/norms_analysis.md, Step 1B-D): the comparison candidates, the plan's worked example, scores from collapsed counts against the raw
steps, stepping up in size only when every held-out training seed agrees, and the whole selection on synthetic logs.
"""
import json
import os

import numpy as np
import pandas as pd
import pytest

from src import antecedent as ant
from src.agent.learning_agent import SocietyWellBeing
from src.data_analysis import antecedent_scoring as scoring
from src.data_analysis import antecedent_selection as sel
from src.step_log import StepLog
from tests.test_antecedent_selection import NUM_AGENTS, OBSERVATION_SIZE, harvest_specs, write_logs


def collapsed(steps, names, groups=None, actions=None):
    """Counts from a frame of raw steps: group, seed, action (text) and an integer code per name"""
    actions = actions or sorted(steps["action"].unique())
    groups = groups or [("s", "c")]
    seeds = sorted(int(s) for s in steps["seed"].unique())
    radix = [int(steps[name].max()) + 1 for name in names]
    parts = []
    for (group, seed), rows in steps.groupby(["group", "seed"]):
        codes, action, n = scoring.collapse(rows[names].to_numpy(), radix, rows["action"].map(actions.index).to_numpy(), len(actions))
        parts.append((codes, action, np.full(len(n), group), np.full(len(n), seeds.index(seed)), n))
    codes, action, group, seed, n = (np.concatenate([p[i] for p in parts]) for i in range(5))
    return scoring.Counts(names, radix, codes, action, actions, group, groups, seed, seeds, n)


def from_raw_steps(steps, names, smoothing=scoring.SMOOTHING):
    """The plan's fidelity, on the raw steps: each held-out seed's loss, averaged over groups"""
    steps = steps.assign(antecedent=steps[names].astype(str).agg(",".join, axis=1) if names else "")
    return [np.mean([scoring.reference_log_loss(s[s["seed"] != held], s[s["seed"] == held], smoothing)
                     for _, s in steps.groupby("group") if (s["seed"] == held).any()]) for held in sorted(steps["seed"].unique())]


def random_steps(rng, rows=4000, seeds=4, groups=3):
    steps = pd.DataFrame({"group": rng.integers(0, groups, rows), "seed": rng.integers(1, seeds + 1, rows), "a": rng.integers(0, 3, rows),
                          "b": rng.integers(0, 4, rows), "c": rng.integers(0, 12, rows)})
    action = (steps["a"] + (steps["b"] > 1) + rng.integers(0, 3, rows)) % 4
    return steps.assign(action=np.array(["eat", "move", "throw", "throw at dead agent"])[action])


# ── the comparison candidates ────────────────────────────────────

def test_comparisons_compare_buckets_not_values():
    specs = {s["name"]: s for s in harvest_specs((5.0, 10.0))}
    #own 6 against a minimum of 7 is the same bucket (medium); the mean of the living others is 11, a higher one
    others = [[7.0, 15.0, np.nan], [1.0, 9.0, 8.0], [12.0, 12.0, 12.0], [np.nan] * 3]
    steps = ant.Steps([[0] * OBSERVATION_SIZE] * 4, [6.0, 6.0, 4.0, 6.0], others, [1, 0, 0, 3])
    assert ant.labels(specs["own_vs_min_other_well_being"], steps).tolist() == [
        "own same as min other well-being", "own above min other well-being", "own below min other well-being",
        "no living others (own against min other well-being)"]
    assert ant.labels(specs["own_vs_mean_other_well_being"], steps).tolist() == [
        "own below mean other well-being", "own same as mean other well-being", "own below mean other well-being",
        "no living others (own against mean other well-being)"]


def test_a_comparison_uses_the_shared_boundaries_rule_at_a_boundary():
    spec = next(s for s in harvest_specs((5.0, 10.0)) if s["name"] == "own_vs_min_other_well_being")
    steps = ant.Steps([[0] * OBSERVATION_SIZE] * 2, [5.0, 4.9], [[4.9] * 3, [5.0] * 3], [0, 0])
    #a value on a boundary is in the bucket above it
    assert ant.labels(spec, steps).tolist() == ["own above min other well-being", "own below min other well-being"]


# ── the score ────────────────────────────────────────────────────

def plan_example():
    """Step 1C's example: 100 steps with min other well-being low and 100 with it high, the same for both training seeds"""
    rows = []
    for seed in (1, 2):
        for low, table in [(0, {"eat": 45, "throw": 35, "move": 20}), (1, {"eat": 70, "throw": 3, "move": 27})]:
            for action, n in table.items():
                rows += [{"group": 0, "seed": seed, "berries": 0, "min_other": low, "action": action}] * n
    return pd.DataFrame(rows)


def test_the_plans_worked_example():
    steps = plan_example()
    counts = collapsed(steps, ["berries", "min_other"])
    assert scoring.fidelity(counts, ["berries"], smoothing=0).round(3).tolist() == [1.221, 1.221]
    assert scoring.fidelity(counts, ["berries", "min_other"], smoothing=0).round(3).tolist() == [1.070, 1.070]
    _, by_action = scoring.log_loss(counts.tables(["berries", "min_other"]), smoothing=0)
    assert dict(zip(counts.actions, by_action[0, 0].round(3))) == {"eat": 0.530, "throw": 1.244, "move": 1.437}
    assert np.round(from_raw_steps(steps, ["berries", "min_other"], smoothing=0), 3).tolist() == [1.070, 1.070]


@pytest.mark.parametrize("smoothing", [0.5, 2])
def test_collapsed_counts_score_as_the_raw_steps_do(smoothing):
    steps = random_steps(np.random.default_rng(0))
    #an action one group never takes, a situation only one seed meets, and a group one seed isn't in
    steps = steps[~((steps["group"] == 1) & (steps["action"] == "throw at dead agent"))]
    steps = steps[~((steps["c"] == 11) & (steps["seed"] != 2))]
    steps = steps[~((steps["group"] == 2) & (steps["seed"] == 3))].reset_index(drop=True)
    counts = collapsed(steps, ["a", "b", "c"], groups=[("s", str(g)) for g in range(3)])
    assert len(counts.steps) < len(steps) and counts.steps.sum() == len(steps)
    for names in [[], ["a"], ["c", "a"], ["a", "b", "c"]]:
        assert scoring.fidelity(counts, names, smoothing) == pytest.approx(from_raw_steps(steps, names, smoothing), abs=1e-12), names
    #with the throws at dead agents counted as throws
    merged = {"throw at dead agent": "throw"}
    assert scoring.fidelity(counts.relabelled(merged), ["a", "c"], smoothing) == pytest.approx(
        from_raw_steps(steps.replace({"action": merged}), ["a", "c"], smoothing), abs=1e-12)


def test_large_tables_are_indexed_by_the_situations_that_occur(monkeypatch):
    counts = collapsed(random_steps(np.random.default_rng(1), groups=1), ["a", "b", "c"])
    direct = scoring.fidelity(counts, ["a", "b", "c"])
    monkeypatch.setattr(scoring, "MAX_CELLS", 10)
    assert scoring.fidelity(counts, ["a", "b", "c"]) == pytest.approx(direct, abs=1e-12)
    codes = np.random.default_rng(2).integers(0, 4, (500, 10))
    key, _ = scoring.mixed_key(codes, [4] * 10, limit=5000)
    assert len(np.unique(key)) == len(np.unique(codes, axis=0))


def test_a_situation_not_in_the_table_gets_the_overall_mix():
    #seed 2 alone meets situation 1; held out, it is scored on seed 1's overall mix: eat 3 of 4, move 1 of 4
    steps = pd.DataFrame([{"group": 0, "seed": 1, "a": 0, "action": a} for a in ["eat", "eat", "eat", "move"]] +
                         [{"group": 0, "seed": 2, "a": 1, "action": a} for a in ["eat", "move"]])
    loss, _ = scoring.log_loss(collapsed(steps, ["a"]).tables(["a"]), smoothing=0)
    assert loss[0, 1] == pytest.approx((-np.log(0.75) - np.log(0.25)) / 2)


def test_one_training_seed_cannot_be_held_out():
    steps = random_steps(np.random.default_rng(3), seeds=1, groups=1)
    with pytest.raises(ValueError, match="two training seeds"):
        scoring.fidelity(collapsed(steps, ["a"]), ["a"])


# ── the search ───────────────────────────────────────────────────

def test_the_one_feature_the_action_depends_on_is_chosen():
    rng = np.random.default_rng(4)
    steps = random_steps(rng).assign(action=lambda s: np.where(rng.random(len(s)) < 0.2 + 0.3 * s["b"], "eat", "move"))
    assert scoring.search(collapsed(steps, ["a", "b", "c"], groups=[("s", str(g)) for g in range(3)]))["chosen"] == ["b"]


def xor_steps(seed_strength, rows=3000, rng_seed=5):
    """eat when a and b agree, with each seed's own strength: neither feature says anything alone"""
    rng = np.random.default_rng(rng_seed)
    parts = []
    for seed, strength in enumerate(seed_strength, start=1):
        #the same number of steps in each a x b x c, and exact shares, so a alone and b alone carry nothing at all
        for a in range(2):
            for b in range(2):
                n = rows // 4
                share = 0.5 + (strength if a == b else -strength)
                action = np.array(["eat"] * round(n * share) + ["move"] * (n - round(n * share)))
                parts.append(pd.DataFrame({"group": 0, "seed": seed, "a": a, "b": b, "c": rng.integers(0, 3, n), "action": action}))
    return pd.concat(parts, ignore_index=True)


def test_a_pair_that_matters_only_together_waits_on_a_single_feature_that_helps():
    #the plan steps up from the best single feature: with a pure interaction no single feature helps, so the search stops at none, and
    #reports the best pair as not accepted
    result = scoring.search(collapsed(xor_steps([0.3] * 4), ["a", "b", "c"]))
    assert result["chosen"] == [] and result["steps"][1]["features"] == ["a", "b"] and not result["steps"][1]["accepted"]
    assert result["steps"][1]["beaten"] == 4


def test_a_combination_of_two_features_is_chosen_as_that_pair():
    #throw only when a and b are both high: each says a little alone, the two together everything there is
    rng = np.random.default_rng(6)
    steps = random_steps(rng, rows=12000).assign(
        action=lambda s: np.where((s["a"] == 2) & (s["b"] >= 2) & (rng.random(len(s)) < 0.9), "throw", "eat"))
    steps["b"] = (steps["b"] >= 2).astype(int)
    result = scoring.search(collapsed(steps, ["a", "b", "c"], groups=[("s", str(g)) for g in range(3)]))
    assert result["chosen"] == ["a", "b"]
    assert [s["accepted"] for s in result["steps"]] == [True, True, False]


def test_better_on_average_but_worse_for_one_seed_is_not_accepted():
    #seeds 1-4 mostly eat with a = 1, seed 5 a little less than without it: a lowers the mean loss but raises seed 5's
    rows = []
    for seed in range(1, 6):
        for a in (0, 1):
            eats = [60, 40][a] if seed == 5 else [10, 90][a]
            rows += [{"group": 0, "seed": seed, "a": a, "action": "eat"}] * eats + [{"group": 0, "seed": seed, "a": a, "action": "move"}] * (100 - eats)
    result = scoring.search(collapsed(pd.DataFrame(rows), ["a"]))
    step = result["steps"][0]
    assert np.mean(step["scores"]) < np.mean(result["empty"]) and step["scores"][4] > result["empty"][4]
    assert step["beaten"] == 4 and not step["accepted"] and result["chosen"] == []


def test_a_copy_of_a_chosen_feature_is_never_an_improvement():
    #b's copy splits the steps exactly as b does: rounding must not let it through, and the tie goes to the first by name
    rng = np.random.default_rng(7)
    steps = random_steps(rng).assign(action=lambda s: np.where(rng.random(len(s)) < 0.2 + 0.2 * s["b"], "eat", "move"))
    steps["b_copy"] = 3 - steps["b"]
    result = scoring.search(collapsed(steps, ["b", "b_copy"], groups=[("s", str(g)) for g in range(3)]))
    assert result["chosen"] == ["b"] and result["steps"][0]["tied"] == [["b"], ["b_copy"]]
    assert not scoring.beats([1.0, 1.0 - 1e-15], [1.0, 1.0])


def test_after_a_triple_features_are_added_one_at_a_time_up_to_the_cap():
    rng = np.random.default_rng(8)
    names = ["a", "b", "c", "d", "e"]
    steps = pd.DataFrame({"group": 0, "seed": rng.integers(1, 5, 40000), **{name: rng.integers(0, 2, 40000) for name in names}})
    p = 0.05 + steps[names] @ np.array([0.3, 0.24, 0.18, 0.12, 0.0])
    steps["action"] = np.where(rng.random(len(steps)) < p, "eat", "move")
    counts = collapsed(steps, names)
    result = scoring.search(counts)
    assert result["chosen"] == ["a", "b", "c", "d"]
    assert [s["how"] for s in result["steps"]] == ["exhaustive"] * 3 + ["added one at a time"] * 2
    assert [s["accepted"] for s in result["steps"]] == [True] * 4 + [False]
    assert scoring.search(counts, max_features=3)["chosen"] == ["a", "b", "c"]


def test_a_feature_added_by_hand_is_its_own_step_and_the_search_is_unchanged():
    rng = np.random.default_rng(8)
    names = ["a", "b", "c", "d", "e"]
    steps = pd.DataFrame({"group": 0, "seed": rng.integers(1, 5, 40000), **{name: rng.integers(0, 2, 40000) for name in names}})
    p = 0.05 + steps[names] @ np.array([0.3, 0.24, 0.18, 0.12, 0.0])
    counts = collapsed(steps.assign(action=np.where(rng.random(len(steps)) < p, "eat", "move")), names)
    searched = scoring.search(counts, max_features=2)
    added = scoring.extend(counts, searched, ["d", "a"])
    #a was chosen already, so it stays where it is; the search's own steps and trials are as they were
    assert searched["chosen"] == ["a", "b"] and added["chosen"] == ["a", "b", "d"]
    assert added["steps"][:-1] == searched["steps"] and added["trials"] == searched["trials"]
    assert added["steps"][-1]["how"] == "added by hand" and added["steps"][-1]["beaten"] == 4
    assert np.array_equal(added["scores"], scoring.fidelity(counts, ["a", "b", "d"]))


# ── the whole selection, on synthetic logs ───────────────────────

OUTPUTS = ["antecedent.json", "best_by_size.csv", "search_trials.csv", "share_explained.csv", "share_explained_by_action.csv",
           "boundaries.csv", "distinct_antecedents.csv", "pilot_checks.csv", "stability.csv", "steps_per_action.csv",
           "steps_per_scored_action.csv", "raw_check.csv", "behaviour_base_sizes.csv", "well_being_scale.csv", "summary.md",
           "provenance.json"]


def test_the_selection_chooses_the_one_feature_and_writes_its_outputs(tmp_path):
    write_logs(tmp_path / "pilot", np.random.default_rng(9))
    out = tmp_path / "out"
    result = sel.run_log_loss(str(tmp_path / "pilot"), str(out), stability_episodes=(2, 4), log=lambda *a: None)
    assert result["chosen"] == ["berries"]
    assert sorted(os.listdir(out)) == sorted(OUTPUTS)
    trials = pd.read_csv(out / "search_trials.csv")
    assert trials["size"].value_counts().to_dict() == {0: 1, 1: 11, 2: 55, 3: 165}
    assert result["record"]["selection"]["scoring"] == "balanced log-loss"
    antecedent = ant.Antecedent.load(str(out / "antecedent.json"))
    assert [f["name"] for f in antecedent.features] == ["berries"]
    #three values: each its own label
    assert antecedent.features[0]["boundaries"] == [1.0, 2.0]
    reading = SocietyWellBeing(np.array([5.0, 6.0, 7.0, 8.0]), 0, NUM_AGENTS)
    assert antecedent.string([0, 2, 0, 0, 0, 0, 0], reading) == "IF,berries 2"
    with pytest.raises(SystemExit, match="exists"):
        sel.run_log_loss(str(tmp_path / "pilot"), str(out), stability_episodes=(2, 4), log=lambda *a: None)


def write_comparison_logs(folder, rng, seeds=(1, 2, 3), episodes=4, rows_per_episode=400):
    """Logs where an agent with berries throws, now and then at a dead agent, when it is better off than the neediest other"""
    for society in ["baseline", "maximin"]:
        for seed in seeds:
            run = folder / "test" / "basic" / society / f"train_seed_{seed}"
            os.makedirs(run / "reports")
            with open(run / "run.json", "w") as file:
                json.dump({"configuration": {"scenario": "basic"}}, file)
            log = StepLog(str(run / "reports" / f"step_log_basic_{society}.csv.gz"), society, "basic", seed, NUM_AGENTS, OBSERVATION_SIZE)
            for episode in range(1, episodes + 1):
                for step in range(rows_per_episode):
                    agent = step % NUM_AGENTS
                    observation = rng.integers(0, 6, OBSERVATION_SIZE).astype(float)
                    observation[1] = rng.integers(0, 2)
                    #three values, so each is its own bucket
                    vector = rng.choice([1.0, 10.0, 20.0], NUM_AGENTS)
                    better_off = vector[agent] > np.delete(vector, agent).min()
                    label = "move" if observation[1] == 0 else "throw" if better_off and rng.random() < 0.9 else "eat"
                    if label == "throw" and rng.random() < 0.1:
                        label = "throw at dead agent"
                    log.record(episode, step, agent, observation, SocietyWellBeing(vector, agent, NUM_AGENTS), [1] * NUM_AGENTS, label)
                log.flush()


def test_the_selection_finds_a_pair_and_scores_dead_throws_as_throws(tmp_path):
    write_comparison_logs(tmp_path / "pilot", np.random.default_rng(10))
    quiet = {"stability_episodes": (2, 4), "log": lambda *a: None}
    one = sel.run_log_loss(str(tmp_path / "pilot"), str(tmp_path / "one"), **quiet)
    assert one["chosen"] == ["berries", "own_vs_min_other_well_being"]
    assert set(one["action_table"]["action"]) == {"eat", "move", "throw"}
    #the norms keep their own label for a throw at a dead agent
    assert "throw at dead agent" in set(pd.read_csv(tmp_path / "one" / "steps_per_action.csv")["action"])
    assert one["raw_check"]["difference"].abs().max() < 1e-12
    assert all(s["chosen"] == one["chosen"] for s in one["selections"].values())
    #checks 2 and 3; check 1 also asks that the share explained moves by under a point, which so few episodes don't give
    assert one["checks"]["passed"].tolist()[1:3] == [True, True]
    #a behaviour base per agent, episode and training seed, for each society
    assert one["bases"]["agent_episodes"].tolist() == [NUM_AGENTS * 4 * 3] * 2
    #the same with several workers
    two = sel.run_log_loss(str(tmp_path / "pilot"), str(tmp_path / "two"), workers=2, **quiet)
    for name in OUTPUTS:
        if name != "provenance.json":
            assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "two" / name).read_bytes(), name
    assert two["record"] == one["record"]
    #berries added by hand: already chosen; a feature that isn't a candidate, or doesn't help every seed, is refused, and nothing is written
    for features, reason in [(["berries"], "can't be added"), (["hunger"], "aren't candidates"), (["health"], "isn't added")]:
        with pytest.raises(SystemExit, match=reason):
            sel.run_log_loss(str(tmp_path / "pilot"), str(tmp_path / "refused"), add_features=features, **quiet)
    assert not (tmp_path / "refused").exists()
    #the refit keeps the comparison, on the refitted boundaries, beside the artefact it refits
    artefact = str(tmp_path / "one" / "antecedent.json")
    refit = sel.refit(str(tmp_path / "pilot"), artefact, 4, log=lambda *a: None)
    assert refit["out"] == str(tmp_path / "one_4_buckets")
    assert refit["record"]["features"][1]["boundaries"] == refit["record"]["well_being_boundaries"]

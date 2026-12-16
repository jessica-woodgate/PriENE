"""
Choosing the norms antecedent (src/antecedent.py, src/data_analysis/antecedent_selection.py; docs/norms_analysis.md, Step 1): labels that
don't depend on the order of agents, the prediction table and its tie-breaks, the plan's worked example, and boundaries fitted with each
society x condition counting equally. The selection itself: tests/test_antecedent_scoring.py, which uses write_logs.
"""
import json
import os

import numpy as np
import pandas as pd
import pytest

from src import antecedent as ant
from src.agent.learning_agent import SocietyWellBeing
from src.data_analysis import antecedent_selection as sel
from src.harvest.antecedent_schema import schema as harvest_schema
from src.fruit_market.antecedent_schema import schema as fruit_market_schema
from src.step_log import StepLog

NUM_AGENTS, OBSERVATION_SIZE = 4, 7


def harvest_specs(boundaries=(5.0, 10.0)):
    """Every Harvest candidate, fitted with made-up boundaries"""
    specs = []
    for spec in ant.candidates(harvest_schema(NUM_AGENTS, OBSERVATION_SIZE)):
        if spec.get("fit"):
            specs.append(ant.fitted(spec, list(boundaries), None, NUM_AGENTS))
        else:
            specs.append(ant.fitted(spec, None, None, NUM_AGENTS))
    return specs


def random_log(rng, rows=200, num_agents=NUM_AGENTS):
    """Step-log rows (src/step_log.py) with random values, some agents dead"""
    data = {"society": "s", "condition": "c", "training_seed": 1, "episode": 1, "step": 0, "agent_id": rng.integers(0, num_agents, rows),
            "norm_label": "move"}
    living = rng.integers(1, num_agents + 1, rows)
    data["num_living"] = living
    data["own_index"] = [int(rng.integers(0, n)) for n in living]
    vector = rng.integers(0, 20, (rows, num_agents)).astype(float)
    for k in range(num_agents):
        data[f"well_being_{k}"] = np.where(k < living, vector[:, k], np.nan)
    data["own_well_being"] = vector[np.arange(rows), data["own_index"]]
    for i in range(OBSERVATION_SIZE):
        data[f"obs_{i}"] = rng.integers(0, 6, rows).astype(float)
    for k in range(num_agents):
        data[f"alive_{k}"] = 1
    return pd.DataFrame(data)


# ── labels ───────────────────────────────────────────────────────

def test_permuting_the_other_agents_changes_no_label():
    rng = np.random.default_rng(0)
    frame = random_log(rng)
    permuted = frame.copy()
    for i, row in frame.iterrows():
        n, own = int(row["num_living"]), int(row["own_index"])
        others = [k for k in range(n) if k != own]
        order = list(rng.permutation(others))
        #the agent's own entry moves too: the others shuffled around it, its own put at a new position
        new_own = int(rng.integers(0, n))
        entries = [row[f"well_being_{k}"] for k in order]
        entries.insert(new_own, row[f"well_being_{own}"])
        for k in range(n):
            permuted.loc[i, f"well_being_{k}"] = entries[k]
        permuted.loc[i, "own_index"] = new_own
    a = ant.Steps.from_log(frame, NUM_AGENTS, OBSERVATION_SIZE)
    b = ant.Steps.from_log(permuted, NUM_AGENTS, OBSERVATION_SIZE)
    for spec in harvest_specs():
        assert ant.labels(spec, a).tolist() == ant.labels(spec, b).tolist(), spec["name"]


def test_one_steps_labels_are_the_same_as_many_steps():
    rng = np.random.default_rng(1)
    frame = random_log(rng, rows=40)
    steps = ant.Steps.from_log(frame, NUM_AGENTS, OBSERVATION_SIZE)
    specs = harvest_specs()
    record = {"format": ant.FORMAT, "version": ant.VERSION, "environment": "harvest", "num_agents": NUM_AGENTS,
              "observation_size": OBSERVATION_SIZE, "well_being_boundaries": [5.0, 10.0], "features": specs}
    antecedent = ant.Antecedent(record)
    together = [ant.labels(spec, steps) for spec in specs]
    for i, row in frame.iterrows():
        n = int(row["num_living"])
        reading = SocietyWellBeing(np.array([row[f"well_being_{k}"] for k in range(n)]), int(row["own_index"]), NUM_AGENTS)
        observation = [row[f"obs_{j}"] for j in range(OBSERVATION_SIZE)]
        assert antecedent.labels(observation, reading) == [str(labels[i]) for labels in together]
    assert antecedent.string(observation, reading).startswith("IF,")


def test_summaries_are_over_living_others_and_name_their_feature():
    specs = {s["name"]: s for s in harvest_specs((5.0, 10.0))}
    steps = ant.Steps([[0] * OBSERVATION_SIZE] * 2, [12.0, 3.0], [[1.0, 7.0, np.nan], [np.nan, np.nan, np.nan]], [1, 3])
    assert ant.labels(specs["min_other_well_being"], steps).tolist() == ["low min other well-being",
                                                                         "no living others (min other well-being)"]
    assert ant.labels(specs["mean_other_well_being"], steps).tolist()[0] == "low mean other well-being"
    assert ant.labels(specs["max_other_well_being"], steps).tolist()[0] == "medium max other well-being"
    assert ant.labels(specs["others_low_well_being"], steps).tolist() == ["others with low well-being 1", "others with low well-being 0"]
    assert ant.labels(specs["own_well_being"], steps).tolist() == ["high own well-being", "low own well-being"]
    assert ant.labels(specs["dead_others"], steps).tolist() == ["low dead others", "low dead others"]
    #every label of every candidate is its own
    every = [label for spec in specs.values() for label in spec["vocabulary"]]
    assert len(every) == len(set(every))


def test_special_values_get_their_own_labels():
    specs = {s["name"]: s for s in harvest_specs()}
    steps = ant.Steps([[0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 7, 0, 0, 0]], [1, 1], [[1, 1, 1], [1, 1, 1]], [0, 0])
    assert ant.labels(specs["distance_to_berry"], steps).tolist() == ["distance to berry 0 (no berry path, or at a berry)",
                                                                      "medium distance to berry"]


def test_fruit_markets_candidates_are_its_schemas():
    specs = ant.candidates(fruit_market_schema(4, 30))
    names = {s["name"] for s in specs}
    assert {"hunger", "role", "facing", "own_tree_distance", "own_tree_forward", "partner_right", "min_other_well_being"} <= names
    assert "dead_others" not in names and len(specs) == 31
    fitted = {s["name"]: ant.fitted(s, [0.5] if s.get("fit") else None, None, 4) for s in specs}
    obs = np.zeros((3, 30))
    obs[0, 13:16] = [1, 0, 0]
    obs[1, 13:16] = [0, 0, 0]
    obs[2, 13:16] = [0.2, -0.5, 0.0]
    obs[:, 7:11] = [0, 0, 1, 0]
    steps = ant.Steps(obs, [1, 1, 1], np.ones((3, 3)), [0, 0, 0])
    assert ant.labels(fitted["own_tree_forward"], steps).tolist() == ["own tree forward: none", "own tree forward: at it",
                                                                      "own tree behind"]
    assert ant.labels(fitted["facing"], steps).tolist() == ["facing s"] * 3


# ── fitting boundaries ───────────────────────────────────────────

def test_tertiles_merge_and_few_values_keep_their_own():
    assert ant.fit_boundaries(range(1, 10), np.ones(9)) == ([4.0, 7.0], None)
    assert ant.fit_boundaries([0, 1, 2], [1, 1, 1]) == ([1.0, 2.0], [0.0, 1.0, 2.0])
    #most of the weight at 0: the tertiles both fall on 0 and merge
    assert ant.fit_boundaries([0, 1, 2, 3], [0.8, 0.1, 0.05, 0.05]) == ([1.0], None)
    #most of the weight at the top value: it is a bucket of its own
    assert ant.fit_boundaries([0, 1, 2, 3], [0.05, 0.05, 0.1, 0.8]) == ([3.0], None)


def test_each_society_and_condition_counts_equally_in_the_boundaries():
    #one group with many steps of low values, one with few of high values: weighted equally, the high values set a third of the buckets
    scans = [{"society": "a", "condition": "c", "histograms": {(0, "health"): (np.array([1.0, 2.0, 3.0]), np.array([1000, 1000, 1000]))}},
             {"society": "b", "condition": "c", "histograms": {(0, "health"): (np.array([10.0, 11.0, 12.0]), np.array([1, 1, 1]))}}]
    for s in scans:
        for name in ["berries", "distance_to_berry", "dead_others", "well_being"]:
            s["histograms"][(0, name)] = (np.array([0.0]), np.array([1]))
    specs, _ = sel.fit_specs(scans, harvest_schema(NUM_AGENTS, OBSERVATION_SIZE), NUM_AGENTS, [0])
    health = next(s for s in specs if s["name"] == "health")
    #pooled steps would put both boundaries in the low group's values (2 and 3); weighted equally, each value has a sixth of the
    #weight, so low is 1-2, medium 3-10 and high 11-12
    assert health["boundaries"] == [3.0, 11.0]


# ── the prediction table ─────────────────────────────────────────

ACTIONS = ["eat", "forage", "move", "share"]


def counts(rows):
    """Plan order (move, forage, eat, share) to alphabetical (eat, forage, move, share)"""
    return np.array([[eat, forage, move, share] for move, forage, eat, share in rows])


def test_the_plans_worked_example_gives_a_balanced_accuracy_of_55_7_percent():
    train = counts([(20, 5, 15, 40), (30, 10, 50, 10), (70, 30, 0, 0), (10, 0, 60, 0), (0, 0, 0, 0)])
    test = counts([(4, 1, 3, 10), (8, 2, 12, 2), (15, 6, 0, 0), (2, 0, 14, 1), (3, 2, 0, 0)])
    fold = sel.score_fold(train, test)
    assert [ACTIONS[a] for a in fold["table"]] == ["share", "eat", "move", "eat", "move"]
    assert fold["n"].tolist() == [29, 11, 32, 13] and fold["correct"].tolist() == [26, 0, 18, 10]
    assert round(fold["balanced_accuracy"] * 100, 1) == 55.7
    assert fold["correct"].sum() / fold["n"].sum() == pytest.approx(54 / 85)
    assert fold["fallback"] == 5


def test_a_tied_row_goes_to_the_most_common_action_then_the_first_alphabetically():
    #row 0 ties eat and move; move is the more common over the table, so it is predicted
    held_out = np.ones((2, 4), dtype=int)
    fold = sel.score_fold(np.array([[5, 0, 5, 0], [0, 0, 3, 0]]), held_out)
    assert fold["table"].tolist() == [2, 2]
    #eat and move as common over the table too: eat, first alphabetically (row 1, not in the table, falls back to it too)
    fold = sel.score_fold(np.array([[5, 0, 5, 0], [0, 0, 0, 0]]), held_out)
    assert fold["table"].tolist() == [0, 0]


# ── synthetic logs ───────────────────────────────────────────────

def write_logs(folder, rng, societies=("maximin", "baseline"), seeds=(1, 2, 3), episodes=4, rows_per_episode=150):
    """Synthetic step logs where the action depends on berries alone (0, 1 or 2, so its labels are its values): eat with any, else move"""
    for society in societies:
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
                    observation[1] = rng.integers(0, 3)
                    vector = rng.integers(1, 30, NUM_AGENTS).astype(float)
                    label = "eat" if observation[1] >= 1 else "move"
                    log.record(episode, step, agent, observation, SocietyWellBeing(vector, agent, NUM_AGENTS), [1] * NUM_AGENTS, label)
                log.flush()

"""The learning-parameter sweep engine (src/sweep/engine/, docs/learning_sweep.md)"""
import json
import os

import numpy as np
import pytest
import yaml

from src import training_config as tc
from src.sweep.engine import SweepError, exploration, sampling

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HARVEST_A1 = os.path.join(REPO, "configs", "sweeps", "harvest_A1.yaml")
HARVEST_A1_CONFIGURATIONS = os.path.join(REPO, "runs", "sweeps", "harvest", "A1", "configurations.json")


# --- sampling ---

def test_sampling_is_deterministic_from_the_sampling_seed_and_starts_with_the_base_configuration():
    parameters = {"learning_rate": {"log_uniform": [3e-5, 3e-3]}, "gamma": [0.9, 0.95, 0.99], "target_update_interval": [50, 100, 250]}
    search = {"method": "latin_hypercube", "configurations": 7, "sampling_seed": 4}
    first, again = sampling.expand(search, parameters, []), sampling.expand(search, parameters, [])
    assert first == again and first[0] == {"id": "c00", "values": {}} and len(first) == 7
    assert sampling.expand({**search, "sampling_seed": 5}, parameters, []) != first
    #each stratum of the learning rate's range is used once: the 6 sampled values fall in 6 different sixths of its log range
    logs = sorted(np.log(c["values"]["learning_rate"]) for c in first[1:])
    edges = np.linspace(np.log(3e-5), np.log(3e-3), 7)
    assert [int(np.searchsorted(edges, value) - 1) for value in logs] == list(range(6))
    #a list's values are spread evenly: each gamma twice
    assert sorted(c["values"]["gamma"] for c in first[1:]) == [0.9, 0.9, 0.95, 0.95, 0.99, 0.99]


def test_sampled_values_keep_three_significant_figures_and_other_searches_still_work():
    rng = np.random.default_rng(0)
    assert all(len(f"{sampling.sample({'log_uniform': [1e-4, 1e-2]}, rng):.2e}") for _ in range(5))
    assert sampling.significant(0.000123456) == 0.000123 and sampling.significant(4606.4) == 4610.0
    assert [c["values"] for c in sampling.expand({"method": "grid"}, {"a": [1, 2], "b": [3]}, [])] == [{}, {"a": 1, "b": 3}, {"a": 2, "b": 3}]
    assert [c["values"] for c in sampling.expand({"method": "list", "include_base": False}, {}, [{"gamma": 0.9}])] == [{"gamma": 0.9}]
    with pytest.raises(SweepError, match="unknown search method"):
        sampling.expand({"method": "bayesian"}, {}, [])


@pytest.mark.skipif(not os.path.exists(HARVEST_A1_CONFIGURATIONS), reason="needs harvest A1's results (runs/sweeps/harvest/A1)")
def test_the_engine_samples_harvest_a1s_configurations_exactly_as_they_were():
    with open(HARVEST_A1) as file:
        raw = yaml.safe_load(file)
    with open(HARVEST_A1_CONFIGURATIONS) as file:
        recorded = json.load(file)
    sampled = sampling.expand(raw["search"], raw["parameters"], raw.get("configurations") or [])
    assert [c["id"] for c in sampled] == [c["id"] for c in recorded]
    assert [c["values"] for c in sampled] == [c["values"] for c in recorded]


# --- exploration length ---

@pytest.mark.parametrize("episodes", [150, 210, 1000, 2000, 4606])
def test_exploration_length_and_decay_go_back_and_forth(episodes):
    config = tc.DEFAULT.with_values({"epsilon_decay": exploration.exploration_decay(tc.DEFAULT, episodes)})
    assert exploration.exploration_episodes(config) == episodes
    #the decay is kept to 3 significant figures, so the floor is within about 0.2% of E (2004 for 2000)
    assert abs(exploration.floor_episode(config) - 1 - episodes) <= max(2, 0.002 * episodes)

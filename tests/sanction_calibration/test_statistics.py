"""
Rollout statistics (src/sanction_calibration/statistics.py): one row per (seed, episode) summed over agents; G and S per agent, averaged
over episodes and seeds; per-step means pooled over agent-steps; t intervals as scipy's; the vectorised tables equal a loop.
"""
import numpy as np
import pytest
from scipy import stats as scipy_stats

from src.sanction_calibration import statistics
from src.sanction_calibration.observer import PARTS, PSI, SETUPS, SanctionObserver

HARMFUL = ("hold_attempts", "grapple_connects")


def synthetic(rng, episodes=4, agents=3, setups=SETUPS):
    """An observer's arrays with random contents"""
    s, p = len(setups), len(PARTS)
    return {"steps": rng.integers(5, 20, (episodes, agents)).astype(float), "G_ext": rng.normal(size=(episodes, agents)),
            "abs_r": rng.random((episodes, agents)) * 5, "S": rng.normal(size=(episodes, agents, s, p)),
            "abs": rng.random((episodes, agents, s, p)) * 3, "fired": rng.integers(0, 5, (episodes, agents, s, p)).astype(float),
            "self_only": rng.integers(0, 3, (episodes, agents, s)).astype(float),
            "harmful": rng.integers(0, 4, (episodes, agents, len(HARMFUL))).astype(float), "psi": rng.random((episodes, len(PSI))),
            "episodes": np.arange(1, episodes + 1), "setups": np.array(setups), "parts": np.array(PARTS),
            "harmful_names": np.array(HARMFUL), "psi_names": np.array(PSI)}


def test_rows_sum_over_agents_and_take_g_and_s_per_agent():
    arrays = synthetic(np.random.default_rng(1))
    table, columns, setups, harmful = statistics.rows(arrays)
    agents = arrays["steps"].shape[1]
    for e in range(table.shape[0]):
        assert table[e, columns["steps"]] == arrays["steps"][e].sum()
        assert table[e, columns["abs_r"]] == pytest.approx(arrays["abs_r"][e].sum())
        assert table[e, columns["G"]] == pytest.approx(arrays["G_ext"][e].mean())
        for i, s in enumerate(setups):
            for j, p in enumerate(PARTS):
                assert table[e, columns[f"S|{s}|{p}"]] == pytest.approx(arrays["S"][e, :, i, j].sum() / agents)
                assert table[e, columns[f"abs|{s}|{p}"]] == pytest.approx(arrays["abs"][e, :, i, j].sum())
                assert table[e, columns[f"fired|{s}|{p}"]] == arrays["fired"][e, :, i, j].sum()
            assert table[e, columns[f"self_only|{s}"]] == arrays["self_only"][e, :, i].sum()
        for k, h in enumerate(harmful):
            assert table[e, columns[f"harmful|{h}"]] == arrays["harmful"][e, :, k].sum()
        for k, name in enumerate(PSI):
            assert table[e, columns[f"psi|{name}"]] == arrays["psi"][e, k]


def test_a_saved_rollout_loads_as_its_table(tmp_path):
    observer = SanctionObserver(2, harmful=HARMFUL)
    rng = np.random.default_rng(2)
    for episode in range(1, 4):
        for _ in range(5):
            observer.set_before(rng.integers(0, 4, 2).astype(float))
            for agent in range(2):
                observer.observe(agent, agent, rng.integers(0, 4, 2).astype(float))
                observer.reward(agent, rng.normal())
        observer.end_episode(episode)
    path = str(tmp_path / "observations.npz")
    observer.save(path)
    table, columns, *_ = statistics.load_rollout(path)
    expected, *_ = statistics.rows(observer.arrays())
    np.testing.assert_array_equal(table, expected)


def _society(rng, seeds=3, episodes=4):
    rollouts = [statistics.rows(synthetic(rng, episodes)) for _ in range(seeds)]
    return statistics.society("baseline", rollouts, list(range(1, seeds + 1))), rollouts


def test_means_aggregate_agents_then_episodes_then_seeds():
    society, rollouts = _society(np.random.default_rng(3))
    columns = rollouts[0][1]
    g = [[table[e, columns["G"]] for e in range(table.shape[0])] for table, *_ in rollouts]
    assert society.mean("G") == pytest.approx(np.mean([np.mean(seed) for seed in g]))
    steps = sum(table[:, columns["steps"]].sum() for table, *_ in rollouts)
    abs_r = sum(table[:, columns["abs_r"]].sum() for table, *_ in rollouts)
    assert society.per_step("abs_r") == pytest.approx(abs_r / steps)


def test_intervals_are_scipys_t_intervals_over_episodes_and_over_seeds():
    society, _ = _society(np.random.default_rng(4))
    found = statistics.summary(society, "G")
    by_seed = society.column("G").mean(axis=1)
    by_episode = society.column("G").mean(axis=0)
    for values, interval in [(by_seed, found["ci_seeds"]), (by_episode, found["ci_episodes"])]:
        expected = scipy_stats.t.interval(0.95, len(values) - 1, loc=values.mean(), scale=scipy_stats.sem(values))
        assert interval == pytest.approx(list(expected))
    per_step = statistics.summary(society, "abs_r", per_step=True)
    ratios = society.column("abs_r").sum(axis=1) / society.column("steps").sum(axis=1)
    expected = scipy_stats.t.interval(0.95, len(ratios) - 1, loc=ratios.mean(), scale=scipy_stats.sem(ratios))
    assert per_step["ci_seeds"] == pytest.approx(list(expected))
    assert per_step["mean"] == pytest.approx(society.per_step("abs_r"))


def test_one_seed_has_no_seed_interval_and_rollouts_must_match():
    rng = np.random.default_rng(5)
    random_society = statistics.society("random", [statistics.rows(synthetic(rng))])
    assert statistics.summary(random_society, "G")["ci_seeds"] is None
    with pytest.raises(ValueError, match="number of episodes"):
        statistics.society("baseline", [statistics.rows(synthetic(rng, 4)), statistics.rows(synthetic(rng, 5))])
    with pytest.raises(ValueError, match="columns"):
        statistics.society("baseline", [statistics.rows(synthetic(rng)), statistics.rows(synthetic(rng, setups=("average",)))])


def test_the_report_has_every_setup_part_harmful_count_and_psi():
    society, _ = _society(np.random.default_rng(6))
    found = statistics.report(society)
    assert set(found["per_setup"]) == set(SETUPS)
    assert all(set(found["per_setup"][s]) == {*PARTS, "self_only_rate"} for s in SETUPS)
    assert set(found["harmful"]) == set(HARMFUL) and set(found["psi"]) == set(PSI)
    assert found["episodes"] == 4 and found["seeds"] == [1, 2, 3]

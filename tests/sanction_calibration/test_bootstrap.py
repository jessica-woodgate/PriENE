"""
The hierarchical bootstrap (src/sanction_calibration/bootstrap.py) and the rollout statistics (src/sanction_calibration/statistics.py).
"""
import numpy as np
import pytest
from scipy import stats as scipy_stats

from src.sanction_calibration.bootstrap import Resamples, Resampled
from src.sanction_calibration.observer import SanctionObserver
from src.sanction_calibration.statistics import Society, columns_for, rows, society, summary, t_interval
from src.sanction_calibration.rules import calibrate


def random_society(name, rng, seeds, episodes, setups=("average",)):
    columns = columns_for(setups)
    X = rng.uniform(0, 10, size=(len(seeds) if seeds else 1, episodes, len(columns)))
    X[..., columns["steps"]] = rng.integers(50, 100, size=X.shape[:2])
    return Society(name, seeds, X, columns, setups)


def test_resampled_sums_equal_a_loop():
    rng = np.random.default_rng(1)
    societies = {"a": random_society("a", rng, [1, 2, 3], 7), "r": random_society("r", rng, None, 7)}
    boot = Resamples(societies, 40, seed=3, paired=True)
    for name, s in societies.items():
        sums, weights = boot.sums(s, chunk=7)
        for b in range(40):
            expected = sum(boot.seed_counts[name][b, i] * boot.episode_counts[name][b, e] * s.X[i, e]
                           for i in range(s.X.shape[0]) for e in range(s.X.shape[1]))
            assert sums[b] == pytest.approx(expected)
            assert weights[b] == boot.seed_counts[name][b].sum() * boot.episode_counts[name][b].sum()


def test_paired_resamples_share_episodes_and_unpaired_ones_dont():
    rng = np.random.default_rng(2)
    societies = {n: random_society(n, rng, [1, 2], 9) for n in ["a", "b"]}
    societies["random"] = random_society("random", rng, None, 9)
    paired = Resamples(societies, 50, seed=4, paired=True)
    assert all((paired.episode_counts[n] == paired.episode_counts["a"]).all() for n in societies)
    unpaired = Resamples(societies, 50, seed=4, paired=False)
    assert not (unpaired.episode_counts["a"] == unpaired.episode_counts["b"]).all()
    #the random society has no training seeds to resample
    assert (paired.seed_counts["random"] == 1).all() and paired.seed_counts["a"].sum(axis=1).tolist() == [2] * 50


def test_resamples_are_deterministic_for_a_seed():
    rng = np.random.default_rng(5)
    societies = {"a": random_society("a", rng, [1, 2], 6)}
    one, two = Resamples(societies, 30, seed=9, paired=True), Resamples(societies, 30, seed=9, paired=True)
    assert (Resampled(societies["a"], one).mean("G") == Resampled(societies["a"], two).mean("G")).all()


def test_the_baseline_society_is_drawn_last_where_it_was_as_selfish():
    #the artefacts' societies (average_ candidates, random, and baseline, once selfish) draw as they did, unpaired as Fruit Market's
    rng = np.random.default_rng(6)
    made = {n: random_society(n, rng, None if n == "random" else [1, 2, 3], 8) for n in ["average_f1", "baseline", "random"]}
    def old(name):
        return "selfish" if name == "baseline" else name
    renamed = {old(n): Society(old(n), s.seeds, s.X, s.columns, s.setups) for n, s in made.items()}
    now, then = Resamples(made, 40, seed=7, paired=False), Resamples(renamed, 40, seed=7, paired=False)
    for name in made:
        assert ((now.seed_counts[name] == then.seed_counts[old(name)]).all()
                and (now.episode_counts[name] == then.episode_counts[old(name)]).all())


def test_the_interval_covers_a_known_f_at_about_the_nominal_rate():
    #Rule A on societies whose E|r| and E|u| per step are known: the true f is 0.25
    columns = columns_for(("average",))
    covered, trials = 0, 60
    for trial in range(trials):
        rng = np.random.default_rng(100 + trial)
        def soc(name, seeds, abs_r_rate, abs_u_rate):
            X = np.zeros((len(seeds) if seeds else 1, 30, len(columns)))
            steps = rng.integers(500, 900, size=X.shape[:2]).astype(float)
            X[..., columns["steps"]] = steps
            #a seed effect and episode noise around the true rates
            seed_effect = rng.normal(1, 0.05, size=(X.shape[0], 1))
            X[..., columns["abs_r"]] = steps * abs_r_rate * seed_effect * rng.normal(1, 0.1, size=X.shape[:2])
            for p in ["u", "u_self", "u_others"]:
                X[..., columns[f"abs|average|{p}"]] = steps * abs_u_rate * rng.normal(1, 0.1, size=X.shape[:2])
            return Society(name, seeds, X, columns, ("average",))
        societies = {"baseline": soc("baseline", [1, 2, 3, 4, 5], 0.15, 0.6), "random": soc("random", None, 0.3, 0.9)}
        ci = calibrate(societies, ("average",), {}, resamples=400, seed=trial)["A"]["per_setup"]["average"]["f_ci"]
        covered += ci[0] <= 0.25 <= ci[1]
    #a percentile bootstrap over 5 seeds is somewhat narrow; it must still cover most of the time
    assert covered / trials >= 0.75


def test_rows_sum_agents_and_average_g_and_s_over_them():
    observer = SanctionObserver(2)
    for episode in [1, 2, 3]:
        for agent in [0, 1]:
            observer.set_before(np.array([4.0, 4.0]))
            observer.observe(agent, agent, np.array([10.0, 4.0]) if agent == 0 else np.array([4.0, 4.0]))
            observer.reward(agent, 1.0 if agent == 0 else -3.0)
        observer.end_episode(episode)
    table, columns, setups, _ = rows(observer.arrays())
    assert table.shape[0] == 3
    assert (table[:, columns["steps"]] == 2).all() and (table[:, columns["abs_r"]] == 4).all()
    assert (table[:, columns["G"]] == -1).all()
    assert (table[:, columns["S|utilitarian|u"]] == 0.5).all() and (table[:, columns["abs|utilitarian|u"]] == 1).all()
    s = society("baseline", [rows(observer.arrays())] * 2, seeds=[1, 2])
    assert s.per_step("abs_r") == 2 and s.mean("G") == -1


def test_summary_intervals_match_scipy():
    rng = np.random.default_rng(7)
    s = random_society("a", rng, [1, 2, 3, 4], 10)
    out = summary(s, "G")
    by_seed = s.column("G").mean(axis=1)
    half = scipy_stats.t.ppf(0.975, 3) * by_seed.std(ddof=1) / 2
    assert out["ci_seeds"] == pytest.approx([by_seed.mean() - half, by_seed.mean() + half])
    assert out["mean"] == pytest.approx(s.column("G").mean())
    assert t_interval([1.0])[1] is None


def test_rollouts_of_different_lengths_are_refused():
    observer = SanctionObserver(1)
    observer.set_before(np.array([1.0]))
    observer.observe(0, 0, np.array([1.0]))
    observer.end_episode(1)
    one = rows(observer.arrays())
    observer.set_before(np.array([1.0]))
    observer.observe(0, 0, np.array([1.0]))
    observer.end_episode(2)
    with pytest.raises(ValueError, match="number of episodes"):
        society("s", [one, rows(observer.arrays())], seeds=[1, 2])

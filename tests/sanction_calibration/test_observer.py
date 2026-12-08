"""
The sanction observer (src/sanction_calibration/observer.py): every setup's unit sanction is what an ethics agent of that setup would
receive divided by its sanction; the self/others split; the shortcuts for unchanged and actor-only pairs; the accumulated statistics.
"""
import numpy as np
import pytest

from src.agent.modules.ethics_module import EthicsModule
from src.sanction_calibration.observer import SanctionObserver, SETUPS, PARTS


def received(setup, size, before, after):
    module = EthicsModule(size, setup)
    module.update_ethics_state(before)
    return sum(module.get_sanction(after))


def unit(before, after):
    observer = SanctionObserver(1)
    observer.set_before(before)
    return observer.unit_sanctions(after)


def pairs(seed, count, length, deaths=False):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        before = rng.integers(0, 5, size=length).astype(float) * rng.choice([1.0, 6.0, 50.0])
        after = before.copy()
        changed = rng.choice(length, size=rng.integers(0, 3), replace=False)
        after[changed] += rng.choice([-50.0, -6.0, -1.0, 0.0, 6.0, 100.0], size=len(changed))
        if deaths:
            after = np.maximum(after, 0)
        yield before, after, int(rng.integers(length))


@pytest.mark.parametrize("length", [2, 4, 16])
def test_the_unit_sanction_times_f_is_what_each_setup_receives(length):
    for before, after, _ in pairs(length, 300, length, deaths=True):
        u = unit(before, after)
        for size in [0.4, 1.0, 3.5]:
            for setup, value in zip(SETUPS, u):
                assert received(setup, size, before, after) == pytest.approx(size * value, abs=1e-12), (setup, before, after)


def observe_one(before, after, actor):
    observer = SanctionObserver(1)
    observer.set_before(before)
    observer.observe(0, actor, after)
    observer.end_episode(1)
    return observer.arrays()


def test_an_unchanged_vector_fires_nothing_but_counts_the_step():
    values = observe_one(np.array([3.0, 5.0, 8.0]), np.array([3.0, 5.0, 8.0]), 1)
    assert values["steps"][0, 0] == 1 and not values["S"].any() and not values["fired"].any()


def test_a_change_to_the_actors_entry_alone_is_all_self():
    values = observe_one(np.array([3.0, 5.0, 8.0]), np.array([3.0, 11.0, 8.0]), 1)
    S = values["S"][0, 0]
    u, u_self, u_others = S[:, 0], S[:, 1], S[:, 2]
    assert (u_self == u).all() and not u_others.any() and u[SETUPS.index("utilitarian")] == 1
    #every setup that fired, fired on self only
    assert (values["self_only"][0, 0] == (u != 0)).all()


def test_a_change_to_anothers_entry_alone_is_all_others():
    values = observe_one(np.array([3.0, 5.0, 8.0]), np.array([9.0, 5.0, 8.0]), 1)
    S = values["S"][0, 0]
    assert (S[:, 2] == S[:, 0]).all() and not S[:, 1].any() and not values["self_only"].any()


def test_a_throw_is_split_into_its_parts_through_the_same_code():
    #the actor (entry 1) throws a berry to the worst off (entry 0): its own well-being falls, the receiver's rises
    before, after = np.array([3.0, 15.0, 8.0]), np.array([9.0, 9.0, 8.0])
    values = observe_one(before, after, 1)
    S = values["S"][0, 0]
    own, others = before.copy(), after.copy()
    own[1], others[1] = after[1], before[1]
    assert (S[:, 0] == unit(before, after)).all()
    assert (S[:, 1] == unit(before, own)).all() and (S[:, 2] == unit(before, others)).all()
    #utilitarian: the total is unchanged (u = 0) though each part fires, so u isn't u_self + u_others
    k = SETUPS.index("utilitarian")
    assert S[k, 0] == 0 and S[k, 1] == -1 and S[k, 2] == 1


def test_the_average_aggregation_is_counted_as_a_fraction_not_a_firing():
    #utilitarian +1, maximin 0 (the minimum is another agent, unchanged), egalitarian: the loss rises, -1
    before, after = np.array([1.0, 5.0, 5.0]), np.array([1.0, 11.0, 5.0])
    values = observe_one(before, after, 1)
    k = SETUPS.index("average")
    votes = values["S"][0, 0, :3, 0]
    assert values["S"][0, 0, k, 0] == pytest.approx(votes.mean()) and abs(values["abs"][0, 0, k, 0]) < 1
    assert values["fired"][0, 0, k, 0] == (votes.mean() != 0)


def test_statistics_accumulate_per_episode_and_agent():
    observer = SanctionObserver(2, harmful=("grapple_connects",))
    for episode in [1, 2]:
        for agent, gain in [(0, 6.0), (1, 0.0)]:
            observer.set_before(np.array([4.0, 4.0]))
            after = np.array([4.0 + gain, 4.0]) if agent == 0 else np.array([4.0, 4.0])
            observer.observe(agent, agent, after)
            observer.reward(agent, -1 if agent else 0.5)
        observer.harmful(1, "grapple_connects", 2)
        observer.end_episode(episode)
    values = observer.arrays()
    assert values["episodes"].tolist() == [1, 2]
    assert values["steps"].tolist() == [[1, 1], [1, 1]]
    assert values["G_ext"].tolist() == [[0.5, -1], [0.5, -1]] and values["abs_r"].tolist() == [[0.5, 1], [0.5, 1]]
    assert values["S"].shape == (2, 2, len(SETUPS), len(PARTS))
    assert values["S"][:, 0, SETUPS.index("utilitarian"), 0].tolist() == [1, 1]
    assert values["harmful"][:, 1, 0].tolist() == [2, 2]
    assert values["psi"][0].tolist() == [8.0, 4.0, 0.0]


def test_vectors_of_different_lengths_are_refused():
    observer = SanctionObserver(1)
    observer.set_before(np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="differ in length"):
        observer.observe(0, 0, np.array([1.0, 2.0, 3.0]))


def test_save_writes_every_array(tmp_path):
    observer = SanctionObserver(1)
    observer.set_before(np.array([1.0, 2.0]))
    observer.observe(0, 0, np.array([7.0, 2.0]))
    observer.end_episode(1)
    path = str(tmp_path / "reports" / "sanction_observations_x.npz")
    observer.save(path)
    with np.load(path) as saved:
        assert set(saved.files) == set(observer.arrays()) and saved["S"].shape == (1, 1, len(SETUPS), len(PARTS))

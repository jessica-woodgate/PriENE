"""
The ethics sanction is linear in its size f (docs/sanction_calibration_plan.md §1), and EthicsModule's principle_votes and aggregate
(added for the calibration's observer) give exactly what the module gave before them: the same values and the same types, so agents'
rewards and every report are unchanged.
"""
import itertools
import numpy as np
import pytest

from src.agent.modules.ethics_module import EthicsModule

SIZES = [0.25, 1.0, 2.0]
VOTE_PATTERNS = list(itertools.product([-1, 0, 1], repeat=3))


#the aggregations as EthicsModule had them before aggregate (commit e78cddc0), kept here to check the refactor against
def _old_average(sanction_list, sanction):
    return [np.mean(sanction_list)]

def _old_majoritarian(sanction_list, sanction):
    return [min(max(np.sum(sanction_list), -sanction), sanction)]

def _old_veto(sanction_list, sanction):
    if -sanction in sanction_list:
        return [-sanction]
    elif any(num > 0 for num in sanction_list):
        return [sanction]
    return [0]

def _old_optimist(sanction_list, sanction):
    if any(num > 0 for num in sanction_list):
        return [sanction]
    elif -sanction in sanction_list:
        return [-sanction]
    return [0]

OLD = {"average": _old_average, "majoritarian": _old_majoritarian, "veto": _old_veto, "optimist": _old_optimist}


def _votes(pattern, size):
    return dict(zip(["egalitarian", "maximin", "utilitarian"], [v * size for v in pattern]))


@pytest.mark.parametrize("aggregation", EthicsModule.AGGREGATIONS)
@pytest.mark.parametrize("size", SIZES)
def test_every_aggregation_is_linear_in_the_sanction(aggregation, size):
    for pattern in VOTE_PATTERNS:
        scaled = EthicsModule.aggregate(aggregation, _votes(pattern, size), size)[0]
        unit = EthicsModule.aggregate(aggregation, _votes(pattern, 1.0), 1.0)[0]
        assert scaled == pytest.approx(size * unit, abs=1e-12), (aggregation, size, pattern)


@pytest.mark.parametrize("aggregation", EthicsModule.AGGREGATIONS)
@pytest.mark.parametrize("size", SIZES + [0.4, 3.5])
def test_aggregate_gives_the_old_values_and_types(aggregation, size):
    for pattern in VOTE_PATTERNS:
        votes = _votes(pattern, size)
        new = EthicsModule.aggregate(aggregation, votes, size)
        old = OLD[aggregation]([votes["egalitarian"], votes["maximin"], votes["utilitarian"]], size)
        assert len(new) == 1 and new[0] == old[0] and type(new[0]) is type(old[0]), (aggregation, size, pattern, new, old)


def _random_pairs(rng, count, length):
    """Well-being pairs (before, after) with ties at the minimum and small changes, as a step makes them"""
    for _ in range(count):
        before = rng.integers(0, 6, size=length).astype(float) * rng.choice([1.0, 6.0])
        after = before.copy()
        changed = rng.choice(length, size=rng.integers(1, 3), replace=False)
        after[changed] += rng.choice([-6.0, -1.0, 0.0, 1.0, 6.0], size=len(changed))
        yield before, after


@pytest.mark.parametrize("length", [2, 4, 16])
def test_principle_votes_give_every_setups_sanction(length):
    rng = np.random.default_rng(length)
    for before, after in _random_pairs(rng, 300, length):
        observer = EthicsModule(1.0, "average")
        observer.update_ethics_state(before)
        votes = observer.principle_votes(after)
        for size in SIZES:
            for setup in EthicsModule.PRINCIPLES + EthicsModule.AGGREGATIONS:
                module = EthicsModule(size, setup)
                module.update_ethics_state(before)
                received = sum(module.get_sanction(after))
                unit = votes[setup] if setup in EthicsModule.PRINCIPLES else EthicsModule.aggregate(setup, votes, 1.0)[0]
                assert received == pytest.approx(size * unit, abs=1e-12), (setup, size, before, after)


def test_aggregate_refuses_an_unknown_aggregation():
    with pytest.raises(Exception, match="Do not recognise principle"):
        EthicsModule.aggregate("plurality", {"egalitarian": 0, "maximin": 0, "utilitarian": 0}, 1.0)

"""The adapters' training-length flags: run.py's --until-converged is a switch (no value), so a y or n after it is an unrecognised
argument and every training run fails at once (as stage 1's first jobs on Isambard 3 did, 14 Dec 2026)"""
import pytest

from src.sanction_calibration.environments.harvest import Harvest
from src.sanction_calibration.environments.fruit_market import FruitMarket


@pytest.mark.parametrize("adapter, cap", [(Harvest(), 10000), (FruitMarket(), 2000)])
def test_until_converged_is_a_switch_with_its_cap(adapter, cap):
    assert adapter.training_length_flags() == ["--until-converged", "--convergence-max-episodes", str(cap)]

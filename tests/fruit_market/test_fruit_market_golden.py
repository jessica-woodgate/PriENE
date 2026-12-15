"""
Fruit Market behaves exactly as it did before the shared Melting Pot layer was extracted from it (tests/fruit_market/golden.py says what
is compared and how to record it again). Runs without Melting Pot: the substrate is the stand-in.
"""
import os

import pytest

from tests.fruit_market import golden


@pytest.fixture(scope="module")
def produced():
    return golden.outputs()


def recorded_paths():
    found = []
    for root, _, names in os.walk(golden.FOLDER):
        found += [os.path.relpath(os.path.join(root, name), golden.FOLDER) for name in names]
    return sorted(found)


def test_the_same_outputs_are_produced(produced):
    assert sorted(produced) == recorded_paths()


@pytest.mark.parametrize("path", recorded_paths())
def test_each_output_is_unchanged(produced, path):
    with open(os.path.join(golden.FOLDER, path)) as file:
        assert produced[path] == file.read(), f"{path} differs from the golden output"


def test_the_runs_exercise_what_they_should(produced):
    """The golden runs aren't trivially empty: ethics agents are sanctioned, players trade, harvest and grapple"""
    import io
    import pandas as pd
    agents = pd.read_csv(io.StringIO(produced["models/test_average_norms/fm_agent_reports_test_average_norms.csv"]))
    assert agents["ethics_sanction"].abs().sum() > 0
    assert agents["trade_partner"].notna().any() and agents["harvested"].notna().any() and agents["grapple_action"].notna().any()
    joint = pd.read_csv(io.StringIO(produced["models/test_joint_preference_view/fm_agent_reports_test_joint_preference_view.csv"]))
    assert joint["ethics_sanction"].abs().sum() > 0

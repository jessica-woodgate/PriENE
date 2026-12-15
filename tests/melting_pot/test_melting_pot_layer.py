"""
The shared Melting Pot layer (src/melting_pot/): Melting Pot stays optional (everything but building a substrate works without it, and a
run without it says how to install it), its scenario list agrees with the registry, and its geometry, actions and sanction vectors.
"""
import os
import subprocess
import sys

import numpy as np
import pytest

from src.melting_pot import SCENARIOS, environment_of, geometry, actions, guard
from src.melting_pot.sanction import attributed_pair, before_vector, pair_after, step_vectors
from src.melting_pot.scenario import is_melting_pot
from src.run_interface import scenarios

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_the_melting_pot_scenarios_are_the_registrys():
    assert set(SCENARIOS) == {name for name, s in scenarios.SCENARIOS.items() if is_melting_pot(s)}
    assert environment_of("commons_harvest") == "commons_harvest" and environment_of("commons") == "harvest"


def test_without_melting_pot_everything_but_a_substrate_works_and_a_run_says_how_to_install_it():
    #a fresh interpreter in which meltingpot can't be imported
    code = """
import sys
sys.modules["meltingpot"] = None
from src.melting_pot import guard
assert not guard.available()
from src.run_interface import scenarios, resolve, naming
from src.commons_harvest.model import CommonsHarvestModel
from src.fruit_market.model import FruitMarketModel
from src.commons_harvest import features, labels, scripted, antecedent_schema
from src.sweep.environments import ENVIRONMENTS
from src.sanction_calibration import environments
environments.get("commons_harvest")
print(scenarios.describe("commons_harvest").splitlines()[0])
for name in ("fruit_market", "commons_harvest"):
    r = resolve.resolve("train", {"scenario": name, "steps": 3, "players": 2, "agent_types": "baseline"})
    assert not r.problems, r.problems
    from src.run_interface.execute import execute_melting_pot
    execute_melting_pot(r.config)
try:
    CommonsHarvestModel("homogeneous", 2, "baseline", 1, 3, True, "c/", False, False)
except guard.MeltingPotMissing as error:
    print("model:", error)
"""
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    assert "The fruit_market scenario needs Melting Pot" in out.stdout
    assert "The commons_harvest scenario needs Melting Pot" in out.stdout
    assert out.stdout.count("pip install --no-deps -r requirements-meltingpot.txt") == 3
    assert "model: The commons_harvest scenario needs Melting Pot" in out.stdout


def test_the_install_hint_names_the_scenario_and_the_requirements():
    assert guard.install_hint("commons_harvest").startswith("The commons_harvest scenario needs Melting Pot")
    assert "requirements-meltingpot.txt" in str(guard.MeltingPotMissing("x"))


# ── geometry and actions ────────────────────────────────────────

@pytest.mark.parametrize("orientation, offset, expected", [(0, (0, -2), (2, 0)), (0, (1, 0), (0, 1)), (1, (1, 0), (1, 0)),
                                                           (2, (0, 1), (1, 0)), (3, (0, -1), (0, 1)), (3, (1, 0), (-1, 0))])
def test_offsets_are_egocentric(orientation, offset, expected):
    assert geometry.egocentric(offset, orientation) == expected


def test_view_target_features_and_step_towards():
    view = (1, 2, 0)
    assert geometry.in_view((5, 5), 0, (5, 3), view) and not geometry.in_view((5, 5), 0, (5, 6), view)
    assert geometry.target_features((5, 5), 0, [], 10) == [1.0, 0.0, 0.0]
    assert geometry.target_features((5, 5), 0, [(5, 5)], 10) == [0.0, 0.0, 0.0]
    assert geometry.target_features((5, 5), 0, [(7, 5)], 10) == [0.2, 0.0, 1.0]
    assert geometry.target_features((5, 5), 0, [(7, 5)], 10, view) == [1.0, 0.0, 0.0]
    assert actions.step_towards((5, 5), 0, (5, 2)) == 1 and actions.step_towards((5, 5), 0, (7, 5)) == 4
    assert actions.step_towards((5, 5), 0, (3, 5)) == 3 and actions.step_towards((5, 5), 0, (5, 7)) == 2
    assert actions.step_towards((5, 5), 0, (5, 5)) == actions.NOOP


def test_action_masks_and_the_action_set_check():
    assert actions.action_mask(8, ()) is None
    assert list(actions.action_mask(8, (7,))) == [True] * 7 + [False]
    components = [actions.movement_components(i, ["fireZap"]) for i in range(7)]
    actions.check_action_set(components, components, "x")
    from src.exceptions import HarvestException
    with pytest.raises(HarvestException):
        actions.check_action_set(components[::-1], components, "x")


# ── the sanction's vectors ──────────────────────────────────────

def test_sanction_vectors_are_built_from_the_steps_two():
    def vector(records):
        return np.array([r[0] for r in records], dtype=float)

    def passive(records):
        return [(r[0] - 1,) for r in records]
    before, after = [(5,), (5,), (5,)], [(7,), (4,), (9,)]
    assert list(before_vector("joint", vector, passive, before)) == [5, 5, 5]
    before_vec, after_vec = step_vectors("attributed", vector, passive, before, after)
    assert list(before_vec) == [4, 4, 4]
    assert list(attributed_pair(before_vec, after_vec, 0)) == [7, 4, 4]
    assert list(attributed_pair(before_vec, after_vec, 0, (2,))) == [7, 4, 9]
    assert list(pair_after("joint", before_vec, after_vec, 0, (2,))) == [7, 4, 9]

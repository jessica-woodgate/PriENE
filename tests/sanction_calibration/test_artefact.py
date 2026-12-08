"""
The calibration artefact (src/sanction_calibration/artefact.py): written and read back whole; an incomplete one or another schema is
refused; a rule's f is taken per setup or shared, at the artefact's lambda or another; flagged and impossible values are refused.
"""
import json

import pytest

from src.sanction_calibration import artefact
from src.sanction_calibration.observer import SETUPS


def _entry(f_unit, flags=()):
    return {"f_unit": f_unit, "f": f_unit * 0.5, "f_ci": [f_unit * 0.4, f_unit * 0.6], "flags": list(flags)}


def content(**changes):
    per_setup = {s: _entry(0.1 * (i + 1)) for i, s in enumerate(SETUPS)}
    rules = {rule: {"per_setup": dict(per_setup), "others_only": dict(per_setup),
                    "shared": dict(per_setup["average"], reference_setup="average")} for rule in artefact.RULES}
    values = {"environment": "harvest", "config_hash": "c" * 64, "scenario": {"scenario": "basic", "days": 200},
              "scenario_hash": artefact.scenario_hash({"scenario": "basic", "days": 200}),
              "lambda": 0.5, "rules": rules, "societies": {}, "seeds": {"training": [1, 2], "test": 5000}, "code": {"commit": "abc"}}
    values.update(changes)
    return values


def test_an_artefact_is_written_and_read_back_whole(tmp_path):
    path = str(tmp_path / "calibration" / "harvest.json")
    written = artefact.write(path, content())
    assert written["schema"] == artefact.SCHEMA and "created" in written
    assert artefact.read(path) == json.loads(json.dumps(written))
    assert not (tmp_path / "calibration" / "harvest.json.writing").exists()


def test_a_missing_incomplete_or_other_schema_artefact_is_refused(tmp_path):
    with pytest.raises(artefact.ArtefactError, match="no such calibration artefact"):
        artefact.read(str(tmp_path / "none.json"))
    incomplete = content()
    del incomplete["scenario_hash"]
    with pytest.raises(artefact.ArtefactError, match="scenario_hash"):
        artefact.write(str(tmp_path / "a.json"), incomplete)
    path = tmp_path / "b.json"
    path.write_text(json.dumps({**content(), "schema": 99}))
    with pytest.raises(artefact.ArtefactError, match="schema 99"):
        artefact.read(str(path))
    path.write_text("{not json")
    with pytest.raises(artefact.ArtefactError, match="isn't a calibration artefact"):
        artefact.read(str(path))


def test_digests_treat_whole_numbers_alike_and_order_doesnt_matter():
    assert artefact.digest({"a": 1, "b": [2, 3]}) == artefact.digest({"b": [2.0, 3.0], "a": 1.0})
    assert artefact.digest({"a": True}) != artefact.digest({"a": 1})
    assert artefact.scenario_hash({"days": 200}) != artefact.scenario_hash({"days": 201})


def test_sanction_values_shared_and_per_setup_at_the_artefacts_lambda_or_another():
    c = content()
    assert artefact.sanction_values(c, "A", "shared") == {"sanction": pytest.approx(0.1 * (SETUPS.index("average") + 1) * 0.5)}
    found = artefact.sanction_values(c, "B", "per_setup", lam=2.0)
    assert found["sanction_by_setup"] == {s: pytest.approx(0.1 * (i + 1) * 2.0) for i, s in enumerate(SETUPS)}
    assert found["sanction"] == pytest.approx(found["sanction_by_setup"]["average"])


def test_entries_name_what_the_artefact_has():
    c = content()
    with pytest.raises(artefact.ArtefactError, match="rule 'C'"):
        artefact.entry(c, "C", "shared")
    with pytest.raises(artefact.ArtefactError, match="scope 'everyone'"):
        artefact.entry(c, "A", "everyone")
    with pytest.raises(artefact.ArtefactError, match="setup 'kantian'"):
        artefact.entry(c, "A", "per_setup", "kantian")
    assert artefact.entry(c, "A", "per_setup", "veto", part="others_only") == c["rules"]["A"]["others_only"]["veto"]


@pytest.mark.parametrize("flag, refused", [("denominator_clamped", True), ("gap_ci_includes_zero", True), ("never_fires", True),
                                           ("nonpositive_numerator", True), ("anchor_is_largest_fc", False), ("anchor_is_sanction_only", False)])
def test_flagged_results_are_refused_unless_allowed(flag, refused):
    c = content()
    c["rules"]["B"]["per_setup"]["veto"] = _entry(0.3, [flag])
    if refused:
        with pytest.raises(artefact.ArtefactError, match=flag):
            artefact.sanction_values(c, "B", "per_setup")
        assert artefact.sanction_values(c, "B", "per_setup", allow_flagged=True)["sanction_by_setup"]["veto"] == pytest.approx(0.15)
    else:
        assert artefact.sanction_values(c, "B", "per_setup")["sanction_by_setup"]["veto"] == pytest.approx(0.15)


@pytest.mark.parametrize("f_unit", [float("inf"), float("nan"), -0.1])
def test_impossible_sanctions_are_refused_even_when_flags_are_allowed(f_unit):
    c = content()
    c["rules"]["A"]["per_setup"]["maximin"] = _entry(f_unit)
    with pytest.raises(artefact.ArtefactError, match="can't be a sanction"):
        artefact.sanction_values(c, "A", "per_setup", allow_flagged=True)

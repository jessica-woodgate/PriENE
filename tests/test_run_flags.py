"""
Every condition the run interface knows (every scenario's registry fields and the run's own, src/run_interface/resolve.py) has a run.py
flag: run.py's described flow reads each field from its flag (described_run), so a field without one would be silently ignored.
"""
import os
import subprocess
import sys

import pytest

from src.run_interface import resolve, scenarios

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def help_text():
    out = subprocess.run([sys.executable, "run.py", "train", "--help"], cwd=REPO, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    return out.stdout


def every_field():
    fields = {f.name: f for f in resolve.RUN_FIELDS}
    for scenario in scenarios.SCENARIOS.values():
        fields.update({f.name: f for f in scenario.fields})
    return sorted(fields.values(), key=lambda f: f.name)


#run.py flags spelled otherwise than their field's, read by their dest (described_run)
ALIASES = {"continue_run": "--continue"}


@pytest.mark.parametrize("field", every_field(), ids=lambda f: f.name)
def test_every_field_has_a_run_py_flag(help_text, field):
    flag = ALIASES.get(field.name, field.flag)
    assert any(word.strip(",[]") == flag for word in help_text.split()), f"run.py has no {flag} flag for {field.name}"

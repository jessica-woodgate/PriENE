"""
The calibration artefact (docs/sanction_calibration_plan.md §4.6): one JSON file per environment (calibration/<env>.json) with every
statistic, seed, candidate result and rule's f, the flags, the code version and the hashes that tie it to the training config and
scenario it was calibrated on. src/training_config.py reads f from it for a sanction part with mode: calibrated (lookup, below).

Only json and hashlib are imported at module level, so reading an artefact (every training run with a calibrated sanction) stays cheap.
"""
import datetime
import hashlib
import json
import os

SCHEMA = 1
RULES = ("A", "B")
SCOPES = ("shared", "per_setup")
REQUIRED = ("schema", "environment", "config_hash", "scenario", "scenario_hash", "lambda", "rules", "societies", "seeds", "code")


class ArtefactError(ValueError):
    pass


def _normalised(value):
    """Numbers as floats (bools kept), so 1 and 1.0 in two files hash alike; mappings sorted by json.dumps"""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, dict):
        return {str(k): _normalised(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalised(v) for v in value]
    return value


def digest(value):
    return hashlib.sha256(json.dumps(_normalised(value), sort_keys=True).encode()).hexdigest()


def scenario_hash(settings):
    """The hash of the scenario settings a calibration ran in (the adapter's scenario_settings)"""
    return digest(settings)


def write(path, content):
    """Write an artefact (adding its schema and when it was written), beside path first and then moved over it"""
    content = {"schema": SCHEMA, "created": datetime.datetime.now().isoformat(timespec="seconds"), **content}
    check(content, path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    writing = path + ".writing"
    with open(writing, "w") as file:
        json.dump(content, file, indent=1, allow_nan=True)
    os.replace(writing, path)
    return content


def read(path):
    if not os.path.exists(path):
        raise ArtefactError(f"{path}: no such calibration artefact (python run.py calibrate <spec> --compute writes it)")
    with open(path) as file:
        try:
            content = json.load(file)
        except json.JSONDecodeError as error:
            raise ArtefactError(f"{path} isn't a calibration artefact: {error}") from None
    check(content, path)
    return content


def check(content, path=""):
    missing = [key for key in REQUIRED if key not in content]
    if missing:
        raise ArtefactError(f"{path} isn't a whole calibration artefact: it has no {missing}")
    if content["schema"] != SCHEMA:
        raise ArtefactError(f"{path} has schema {content['schema']}; this code reads schema {SCHEMA}")


def file_sha256(path):
    from src.freezing import sha256
    return sha256(path)


def entry(content, rule, scope, setup=None, part="per_setup"):
    """A rule's result for a scope (and setup, for per_setup), or an error saying what the artefact has"""
    if rule not in RULES:
        raise ArtefactError(f"rule {rule!r} isn't one of {list(RULES)}")
    if scope not in SCOPES:
        raise ArtefactError(f"scope {scope!r} isn't one of {list(SCOPES)}")
    results = content["rules"][rule]
    if scope == "shared":
        found = results.get("shared")
        if found is None:
            raise ArtefactError(f"the artefact has no rule {rule} result for the shared scope")
        return found
    by_setup = results.get(part) or {}
    if setup not in by_setup:
        raise ArtefactError(f"the artefact has no rule {rule} result for setup {setup!r}; it has {sorted(by_setup)}")
    return by_setup[setup]


def sanction_values(content, rule, scope, lam=None, allow_flagged=False, blocking=None):
    """
    The training config's sanction values a calibrated sanction part gives: {"sanction": f} for the shared scope, or {"sanction": the
    reference setup's f, "sanction_by_setup": {setup: f}} per setup; f at λ (default the artefact's). A result with a flag that makes it
    unusable is refused unless allow_flagged
    """
    from .rules import BLOCKING_FLAGS
    blocking = BLOCKING_FLAGS if blocking is None else blocking
    lam = content["lambda"] if lam is None else lam

    def f_of(found, where):
        bad = sorted(set(found.get("flags", [])) & set(blocking))
        if bad and not allow_flagged:
            raise ArtefactError(f"rule {rule}'s result for {where} is flagged {bad}; give allow_flagged: true to train with it anyway")
        value = found["f_unit"] * lam
        if not (value == value) or value in (float("inf"), float("-inf")) or value < 0:
            raise ArtefactError(f"rule {rule}'s f for {where} is {value}, which can't be a sanction")
        return value

    shared = entry(content, rule, "shared")
    reference = f_of(shared, f"the shared scope ({shared.get('reference_setup')})")
    if scope == "shared":
        return {"sanction": reference}
    by_setup = {setup: f_of(found, setup) for setup, found in content["rules"][rule]["per_setup"].items()}
    return {"sanction": reference, "sanction_by_setup": by_setup}

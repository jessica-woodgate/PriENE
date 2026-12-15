"""
The rule-based norms' settings (docs/norms_analysis.md, Steps 1 to 3): which antecedent NormsModule writes, how fitness decays, how
large a behaviour base may grow, how many uses make a behaviour held, and how many living agents a norm needs. One NormsConfig is shared by every agent of a run, so every
agent describes situations, and ranks its behaviours, alike.

A norms config file (configs/norms/*.yaml) gives any of these keys; a key left out takes its default:
    antecedent           "legacy" (default): the positional antecedent the agents registered before the norms analysis (one bucket per
                         feature, a well-being bucket per other agent, in id order), kept so old runs' norm strings can be reproduced;
                         or the path of an antecedent artefact (antecedent.json, written by src/data_analysis/antecedent_selection.py)
    antecedent_sha256    optional: the artefact's SHA-256, checked when it is loaded, so a config names one artefact and no other
    decay_rate           λ, the decay of each use's weight per step in fitness (default 0.95: a use halves in weight in about 14 steps)
    n_max_behaviours     the behaviour base's cap: clipping keeps the fittest this many (default 100)
    clipping_frequency   clip every this many steps (default 10)
    min_uses             uses after the burn-in before a behaviour counts as held, towards a norm's adoption (default 1; 2 is the
                         sensitivity check)
    norm_burn_in_days    the steps at the start of an episode in which no norm can emerge, and whose uses don't count towards holding
                         (default 3, Step 3: the first norm can emerge on day 4): every agent starts an episode
                         alike, so what they all do first describes the start state. Behaviour bases still record those steps. 0: no burn-in
    hold_window          W, a behaviour is actively held for this many steps from each use (default 14, Step 2: the steps over which a use
                         keeps at least half its fitness weight). It describes norms; it never decides whether one emerges
    min_agents_for_norm  living agents needed for a norm to emerge (default 3, Step 3): a norm needs a society, and with 2 alive the 90%
                         threshold is reached by two policies agreeing. Each model reads it into its own min_agents_for_norm
    recipient_label      Harvest only (default false): label a throw to a living agent "throw to neediest" or "throw to other", by
                         whether the recipient's well-being is in the same bucket as the neediest living other's (Step 1, Recipient label),
                         instead of the single "throw". It splits throw norms in two, so it is a sensitivity check; it needs an antecedent
                         artefact, whose well-being boundaries decide the buckets
Unknown keys are refused, so a misspelt setting never silently takes its default.

Two more keys say where things are:
    extends              the path of another norms config, relative to this file: its settings are taken, and this file's keys replace
                         theirs. A sensitivity alternative (docs/norms_analysis.md, Sensitivity checks) extends the main config and gives
                         only the one setting it changes, so it can't drift from the main config in any other
    antecedent           a relative path is relative to the repository, not to wherever the run happens to be working: a run works in
                         its own run folder (src/run_interface/execute.py), and a repository-relative path also reads the same on Isambard

A run is given a norms config by run.py's --norms-config (a norms_test experiment's norms_config), and records it in run.json
(run_record): the file, its SHA-256, and every setting with the artefact's SHA-256.
"""
import hashlib
import json
import os
from dataclasses import asdict, dataclass, fields
from functools import lru_cache

import yaml

from .antecedent import Antecedent

LEGACY = "legacy"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTENDS = "extends"


def repo_path(path):
    """A path as the norms configs give it: absolute as it is, relative to the repository otherwise"""
    return path if os.path.isabs(path) else os.path.join(REPO, path)


class NormsConfigError(ValueError):
    pass


@dataclass(frozen=True)
class NormsConfig:
    antecedent: str = LEGACY
    antecedent_sha256: str = None
    decay_rate: float = 0.95
    n_max_behaviours: int = 100
    clipping_frequency: int = 10
    min_uses: int = 1
    min_agents_for_norm: int = 3
    norm_burn_in_days: int = 3
    hold_window: int = 14
    recipient_label: bool = False

    def __post_init__(self):
        if not isinstance(self.antecedent, str) or not self.antecedent:
            raise NormsConfigError(f"antecedent must be '{LEGACY}' or the path of an antecedent.json, got {self.antecedent!r}")
        if not (isinstance(self.decay_rate, (int, float)) and 0 < self.decay_rate <= 1):
            raise NormsConfigError(f"decay_rate must be in (0, 1], got {self.decay_rate!r}")
        for name, least in [("n_max_behaviours", 1), ("clipping_frequency", 1), ("min_uses", 1), ("min_agents_for_norm", 1),
                            ("norm_burn_in_days", 0), ("hold_window", 1)]:
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < least:
                raise NormsConfigError(f"{name} must be a whole number of at least {least}, got {value!r}")
        if not isinstance(self.recipient_label, bool):
            raise NormsConfigError(f"recipient_label must be true or false, got {self.recipient_label!r}")
        if self.recipient_label and self.legacy_antecedent:
            raise NormsConfigError("recipient_label buckets well-being with the antecedent artefact's boundaries, which the legacy antecedent "
                                   "has none of: name an antecedent artefact")

    @property
    def legacy_antecedent(self):
        return self.antecedent == LEGACY

    def load_antecedent(self, num_agents, observation_size):
        """
        The artefact this config names, checked against its recorded hash (if any) and against the run it describes: an antecedent fitted
        for another number of agents or another observation reads the wrong features, so it is refused rather than silently mislabelling
        """
        if self.legacy_antecedent:
            raise NormsConfigError("the legacy antecedent has no artefact")
        artefact = _load_artefact(self.antecedent)
        if self.antecedent_sha256 is not None and artefact[0] != self.antecedent_sha256:
            raise NormsConfigError(f"{self.antecedent} has SHA-256 {artefact[0]}, not the config's {self.antecedent_sha256}")
        antecedent = artefact[1]
        recorded = (antecedent.record["num_agents"], antecedent.record["observation_size"])
        if recorded != (num_agents, observation_size):
            raise NormsConfigError(f"{self.antecedent} was fitted for {recorded[0]} agents observing {recorded[1]} features, not "
                                   f"{num_agents} observing {observation_size}")
        return antecedent

    def record(self):
        """What a run records of its norms settings: every setting, with the artefact's hash when there is one"""
        values = asdict(self)
        if not self.legacy_antecedent:
            digest = _load_artefact(self.antecedent)[0]
            if self.antecedent_sha256 is not None and digest != self.antecedent_sha256:
                raise NormsConfigError(f"{self.antecedent} has SHA-256 {digest}, not the config's {self.antecedent_sha256}")
            values["antecedent_sha256"] = digest
        return values


@lru_cache(maxsize=None)
def _load_artefact(path):
    #read once per process however many agents share it: (SHA-256 of the file, Antecedent)
    try:
        with open(repo_path(path), "rb") as file:
            content = file.read()
    except FileNotFoundError:
        raise NormsConfigError(f"antecedent {path}: no such file (a relative path is relative to the repository, {REPO})") from None
    return hashlib.sha256(content).hexdigest(), Antecedent(json.loads(content))


def settings(path, _seen=()):
    """
    A norms config file's settings, as a mapping, with those of the file it extends (recursively) underneath its own. Refuses a file
    that isn't a mapping, unknown settings, and a file that extends itself
    """
    path = os.path.abspath(path)
    if path in _seen:
        raise NormsConfigError(f"{path}: extends itself (through {' -> '.join(_seen)})")
    with open(path) as file:
        values = yaml.safe_load(file) or {}
    if not isinstance(values, dict):
        raise NormsConfigError(f"{path}: a norms config is a mapping of settings")
    known = {f.name for f in fields(NormsConfig)}
    unknown = sorted(set(values) - known - {EXTENDS})
    if unknown:
        raise NormsConfigError(f"{path}: unknown settings {unknown} (a norms config has {sorted(known)}, and {EXTENDS})")
    base = values.pop(EXTENDS, None)
    if base is None:
        return values
    if not isinstance(base, str):
        raise NormsConfigError(f"{path}: {EXTENDS} is the path of another norms config")
    return {**settings(os.path.join(os.path.dirname(path), base), _seen + (path,)), **values}


def load(path):
    """A NormsConfig from a norms config file (see the module docstring)"""
    return NormsConfig(**settings(path))


def run_record(path):
    """What a run records of the norms config it was given (run.json's norms_config): the file as given, its SHA-256 (the file alone,
    not the one it extends, whose settings are in settings), and every setting, with the antecedent artefact's SHA-256"""
    with open(path, "rb") as file:
        digest = hashlib.sha256(file.read()).hexdigest()
    return {"file": path, "sha256": digest, "settings": load(path).record()}


DEFAULT = NormsConfig()

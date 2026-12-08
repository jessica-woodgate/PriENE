"""
From the calibration's rollouts to its artefact (docs/sanction_calibration_plan.md §4.4-§4.6): each complete rollout's observations as a
society's statistics, both rules' f for every setup and scope with bootstrap intervals, and the artefact recording them with everything
that ties them to their inputs. With only stage 1's rollouts, Rule B is left out (it needs stage 2's candidates).

    content = compute(spec)                     # written to spec.artefact
    content = compute(spec, lam=0.5)            # every f at another lambda, from the same rollouts
"""
import dataclasses
import glob
import os

from src import training_config as tc
from . import artefact, environments, plan, statistics
from .rules import calibrate

OBSERVATIONS = "sanction_observations_"


class ComputeError(ValueError):
    pass


def observations(folder):
    """A rollout's observations (.npz) in its run folder's reports/"""
    found = glob.glob(os.path.join(folder, "reports", OBSERVATIONS + "*.npz"))
    if len(found) != 1:
        raise ComputeError(f"{folder} has {len(found)} observation files (one expected)")
    return found[0]


def _complete(spec, runs):
    return all(plan.state(spec, run) == "complete" for _, run in runs)


def load_societies(spec):
    """Every society whose rollouts are all complete, by name, with each rollout's observation file and its SHA-256"""
    societies, files = {}, {}
    for name, runs in plan.rollout_societies(spec).items():
        if not _complete(spec, runs):
            continue
        paths = [observations(run.folder(spec)) for _, run in runs]
        seeds = [seed for seed, _ in runs]
        societies[name] = statistics.society(name, [statistics.load_rollout(p) for p in paths], None if seeds == [None] else seeds)
        for (_, run), path in zip(runs, paths):
            files[run.id] = artefact.file_sha256(path)
    return societies, files


def compute(spec, lam=None, write=True):
    lam = spec.lam if lam is None else lam
    adapter = environments.get(spec.environment)
    societies, files = load_societies(spec)
    random_name = f"random_{spec.random_actions}"
    for needed in ("selfish", random_name):
        if needed not in societies:
            raise ComputeError(f"the {needed} society's rollouts aren't all complete (python run.py calibrate {spec.path} --status)")
    setup = spec.reference_setup
    labels = [plan.candidate_label(value) for value in spec.candidates] + ["sanction_only"]
    candidates = {label: f"{setup}_{label}" for label in labels if f"{setup}_{label}" in societies}
    if candidates and len(candidates) < len(labels):
        missing = sorted(set(labels) - set(candidates))
        raise ComputeError(f"Rule B needs every candidate; {missing} aren't complete")
    #by the names the rules read them by (the bootstrap keys each by its own name)
    used = {"selfish": societies["selfish"], "random": dataclasses.replace(societies[random_name], name="random"),
            **{name: societies[name] for name in candidates.values()}}
    results = calibrate(used, spec.setups, {setup: candidates} if candidates else {}, reference_setup=setup, lam=lam,
                        epsilon=spec.denominator_epsilon, resamples=spec.bootstrap_resamples, seed=spec.bootstrap_seed,
                        paired=adapter.paired_episodes)
    scenario = spec.scenario_settings()
    from src.freezing import git_state
    from src.run_record import package_versions
    commit, dirty = git_state()
    content = {"environment": spec.environment, "spec": spec.raw, "spec_sha256": spec.sha256,
               "config_hash": tc.calibration_hash(tc.load(spec.training_config)), "scenario": scenario,
               "scenario_hash": artefact.scenario_hash(scenario), "code": {"commit": commit, "dirty": dirty, "packages": package_versions()},
               "seeds": {"training": list(spec.training_seeds), "test_seed": spec.test_seed, "episodes": spec.episodes,
                         "bootstrap_seed": spec.bootstrap_seed, "resamples": spec.bootstrap_resamples,
                         "paired_episodes": adapter.paired_episodes},
               "societies": {name: statistics.report(society) for name, society in societies.items()},
               "random_society": random_name, "candidates": {setup: candidates}, "rules": results, "lambda": lam,
               "ratio_B_over_A": _ratios(results), "rollouts": files}
    return artefact.write(spec.artefact, content) if write else content


def _ratios(results):
    ratios = {}
    for setup, b in (results["B"].get("per_setup") or {}).items():
        a = results["A"]["per_setup"].get(setup)
        if a and a["f"]:
            ratios[setup] = b["f"] / a["f"]
    return ratios


def summary_lines(content):
    """The artefact's f per rule, setup and scope, with intervals and flags, as lines to print"""
    lines = [f"lambda {content['lambda']:g}; random society: {content['random_society']}"]
    for rule in ("A", "B"):
        results = content["rules"][rule]
        if not results.get("per_setup"):
            lines.append(f"Rule {rule}: not computed (needs stage 2's candidates)")
            continue
        lines.append(f"Rule {rule}:")
        for setup, entry in results["per_setup"].items():
            ci = entry["f_ci"]
            interval = f"[{ci[0]:.4g}, {ci[1]:.4g}]" if ci else "[-]"
            extra = f" anchor {entry['anchor']}" if "anchor" in entry else ""
            flags = f" flags {entry['flags']}" if entry["flags"] else ""
            lines.append(f"  {setup:<13} f {entry['f']:.4g} {interval}{extra}{flags}")
        shared = results.get("shared")
        if shared:
            lines.append(f"  shared ({shared['reference_setup']}): f {shared['f']:.4g}")
    return lines

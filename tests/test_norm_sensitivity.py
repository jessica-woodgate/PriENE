"""
The norms sensitivity checks (docs/norms_analysis.md, Sensitivity checks): the four alternatives' norms configs each change only their own
setting, the experiment files run every society and seed in one condition, the quartile refit keeps the features and only refits their
boundaries, a norms config reaches runs (run.py --norms-config, norms_test) and is recorded, and the comparison
(src/data_analysis/norm_sensitivity.py) flags a change in the order of societies, in which societies' sharing is mostly need-based, and
in the emergence curves, on hand-made results.
"""
import json
import os
import shutil

import numpy as np
import pandas as pd
import pytest
import yaml

from src import antecedent as ant
from src import norms_config
from src import norms_test as nt
from src.data_analysis import antecedent_selection as sel
from src.data_analysis import norm_sensitivity as ns
from src.data_analysis.shared import norms as na
from src.data_analysis.shared.provenance import file_sha256
from src.norms_config import NormsConfig, NormsConfigError
from src.run_interface import execute, resolve
from src.society_model import SocietyModel
from tests.test_antecedent_selection import write_logs
from tests.test_loading import write_run
from tests.test_norm_analysis import ARTEFACT, NEED, NOT_NEED, norm, write_norms
from tests.test_norms_test import pilot_file, verified_final

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NORMS = os.path.join(REPO, "configs", "norms")
EXPERIMENTS = os.path.join(REPO, "configs", "experiments")
ALTERNATIVES = {"decay_099": {"decay_rate"}, "quartiles": {"antecedent", "antecedent_sha256"}, "no_clipping": {"n_max_behaviours"},
                "two_uses": {"min_uses"}}
#the names' endings: the first configs' (an antecedent with a feature added by hand), and the search-only antecedent's
VERSIONS = ["", "_v3"]
#the two-agent minimum was added with the search-only antecedent
CHECKS = [(version, name, own) for version in VERSIONS
          for name, own in sorted({**ALTERNATIVES, **({"two_agents": {"min_agents_for_norm"}} if version == "_v3" else {})}.items())]


# ── the switches: one setting each ───────────────────────────────

def test_the_final_config_differs_from_the_first_only_in_its_antecedent_which_is_the_searchs():
    first, final = (norms_config.settings(os.path.join(NORMS, f"harvest_final{version}.yaml")) for version in VERSIONS)
    assert {key for key in set(first) | set(final) if first.get(key) != final.get(key)} == {"antecedent", "antecedent_sha256"}
    assert final["antecedent"] == "runs/harvest/harvest_norms_pilot/analysis/antecedent_selection_v3/antecedent.json"


@pytest.mark.parametrize("version, name, own", CHECKS)
def test_each_alternative_changes_only_its_own_setting(version, name, own):
    main = norms_config.settings(os.path.join(NORMS, f"harvest_final{version}.yaml"))
    alternative = norms_config.settings(os.path.join(NORMS, f"harvest_sensitivity{version}", f"{name}.yaml"))
    changed = {key for key in set(main) | set(alternative) if main.get(key) != alternative.get(key)}
    assert changed and changed <= own, changed
    #every setting of a full config, so the alternative is a whole config, not a partial one
    assert NormsConfig(**alternative) != NormsConfig(**main)


@pytest.mark.parametrize("version", VERSIONS)
def test_the_alternatives_values_are_the_plans(version):
    load = lambda name: NormsConfig(**norms_config.settings(os.path.join(NORMS, f"harvest_sensitivity{version}", f"{name}.yaml")))
    main = NormsConfig(**norms_config.settings(os.path.join(NORMS, f"harvest_final{version}.yaml")))
    assert (main.decay_rate, main.n_max_behaviours, main.min_uses, main.min_agents_for_norm) == (0.95, 100, 1, 3)
    assert load("decay_099").decay_rate == 0.99
    #a Harvest base holds at most one behaviour per step of a 200-step episode, so a cap of 200 never clips
    assert load("no_clipping").n_max_behaviours >= 200
    assert load("two_uses").min_uses == 2
    #the main artefact's own refit, not an earlier selection's
    assert load("quartiles").antecedent == main.antecedent.replace("/antecedent.json", "_4_buckets/antecedent.json")
    assert (main.norm_burn_in_days, main.hold_window) == (3, 14)


def test_extends_takes_the_base_and_replaces_only_what_is_given(tmp_path):
    (tmp_path / "base.yaml").write_text("antecedent: legacy\ndecay_rate: 0.9\nmin_uses: 1\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "alt.yaml").write_text("extends: ../base.yaml\nmin_uses: 2\n")
    assert norms_config.load(str(tmp_path / "sub" / "alt.yaml")) == NormsConfig(decay_rate=0.9, min_uses=2)
    (tmp_path / "loop.yaml").write_text("extends: loop.yaml\n")
    with pytest.raises(NormsConfigError, match="extends itself"):
        norms_config.load(str(tmp_path / "loop.yaml"))
    (tmp_path / "typo.yaml").write_text("extends: base.yaml\ndecay: 0.9\n")
    with pytest.raises(NormsConfigError, match="unknown settings"):
        norms_config.load(str(tmp_path / "typo.yaml"))


def test_a_relative_antecedent_is_the_repositorys_and_a_wrong_hash_is_refused(tmp_path):
    assert norms_config.repo_path("runs/x.json") == os.path.join(REPO, "runs", "x.json")
    assert norms_config.repo_path(str(tmp_path)) == str(tmp_path)
    path = tmp_path / "antecedent.json"
    path.write_text(json.dumps({"format": ant.FORMAT, "version": ant.VERSION, "environment": "harvest", "num_agents": 4,
                                "observation_size": 7, "well_being_boundaries": [], "features": []}))
    with pytest.raises(NormsConfigError, match="not the config's"):
        NormsConfig(antecedent=str(path), antecedent_sha256="0" * 64).record()
    with pytest.raises(NormsConfigError, match="no such file"):
        NormsConfig(antecedent="runs/no/such/antecedent.json").record()


# ── the experiment files ─────────────────────────────────────────

def _experiment(name):
    with open(os.path.join(EXPERIMENTS, f"{name}.yaml")) as file:
        return yaml.safe_load(file)


@pytest.mark.parametrize("version", VERSIONS)
def test_the_sensitivity_experiments_run_every_network_in_one_condition_once_per_alternative(version):
    final, harvest_final = _experiment(f"harvest_norms_final{version}"), _experiment("harvest_final")
    assert final["kind"] == nt.KIND and set(final) == nt.KEYS
    assert (final["purpose"], final["test_seed"], final["test_episodes"]) == ("final", 4000, 500)
    assert final["tests"] == harvest_final["tests"] and final["norms_config"] == f"configs/norms/harvest_final{version}.yaml"
    for name in [name for checked, name, _ in CHECKS if checked == version]:
        alternative = _experiment(f"harvest_norms_sensitivity_{name}{version}")
        assert alternative["name"] == f"harvest_norms_sensitivity_{name}{version}"
        assert alternative["norms_config"] == f"configs/norms/harvest_sensitivity{version}/{name}.yaml"
        assert os.path.exists(os.path.join(REPO, alternative["norms_config"]))
        #only the name, the norms config, the episodes and the one condition differ from the final runs
        differ = {key for key in nt.KEYS if alternative[key] != final[key]}
        assert differ == {"name", "norms_config", "test_episodes", "tests"}, differ
        assert alternative["test_episodes"] == 200
        assert alternative["tests"] == [{"scenario": "colours", "seasons": "n"}] and alternative["tests"][0] in harvest_final["tests"]
        assert alternative["societies"] == harvest_final["societies"] and alternative["seeds"] == harvest_final["seeds"]


# ── quartiles ────────────────────────────────────────────────────

def test_quartiles_split_at_the_quarters_and_tertiles_are_unchanged():
    values, weights = np.arange(100.0), np.full(100, 0.01)
    assert ant.fit_boundaries(values, weights, 4) == ([25.0, 50.0, 75.0], None)
    assert ant.fit_boundaries(values, weights) == ant.fit_boundaries(values, weights, 3) == ([34.0, 67.0], None)
    assert ant.fit_boundaries([1, 2, 3, 4], [1, 1, 1, 1], 4) == ([2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0])
    spec = {"display": "health"}
    assert ant.bucket_labels(spec, [1, 2, 3], None) == ["low health", "lower medium health", "upper medium health", "high health"]
    with pytest.raises(ValueError):
        ant.fit_boundaries(values, weights, 5)


def test_the_refit_keeps_the_chosen_features_and_refits_only_their_boundaries(tmp_path):
    rng = np.random.default_rng(7)
    write_logs(tmp_path / "pilot", rng, episodes=2, rows_per_episode=90)
    main = sel.run_log_loss(str(tmp_path / "pilot"), str(tmp_path / "main"), stability_episodes=(1, 2), log=lambda *a: None)
    artefact = str(tmp_path / "main" / "antecedent.json")
    refit = sel.refit(str(tmp_path / "pilot"), artefact, 4, str(tmp_path / "quartiles"), log=lambda *a: None)
    record = refit["record"]
    assert [f["name"] for f in record["features"]] == main["chosen"]
    assert len(main["record"]["well_being_boundaries"]) == 2 and len(record["well_being_boundaries"]) == 3
    assert record["fitted"]["buckets"] == 4 and main["record"]["fitted"]["buckets"] == 3
    assert record["selection"]["refitted_from_sha256"] == file_sha256(artefact)
    ant.Antecedent.load(str(tmp_path / "quartiles" / "antecedent.json"))
    for name in ["antecedent.json", "boundaries.csv", "summary.md", "provenance.json"]:
        assert (tmp_path / "quartiles" / name).exists(), name
    with pytest.raises(SystemExit, match="exists"):
        sel.refit(str(tmp_path / "pilot"), artefact, 4, str(tmp_path / "quartiles"), log=lambda *a: None)


# ── a norms config reaches the runs ──────────────────────────────

FLAGS = {"scenario": "basic", "seasons": False, "society_mix": "homogeneous", "agent_types": "baseline", "num_agents": 4, "days": 10}


def test_norms_config_is_a_test_option_read_before_the_run(tmp_path):
    path = tmp_path / "norms.yaml"
    path.write_text("decay_rate: 0.99\n")
    r = resolve.resolve("test", flags={**FLAGS, "norms_config": str(path)})
    assert r.values["norms_config"] == str(path) and not any("--norms-config" in p for p in r.problems)
    assert resolve.build("test", r.values).test_options.norms_config == str(path)
    #a test run without one records no test options, as before
    assert resolve.build("test", resolve.resolve("test", flags=FLAGS).values).test_options is None
    missing = resolve.resolve("test", flags={**FLAGS, "norms_config": str(tmp_path / "none.yaml")})
    assert any(p.startswith("--norms-config") for p in missing.problems)
    bayesian = resolve.resolve("test", flags={**FLAGS, "norms_module": "bayesian", "norms_config": str(path)})
    assert any("--norms-config" in p for p in bayesian.problems)
    assert any("--norms-config" in p for p in resolve.resolve("train", flags={**FLAGS, "norms_config": str(path)}).problems)


def test_the_run_sets_the_norms_config_for_its_models_and_puts_the_old_one_back(tmp_path):
    path = tmp_path / "norms.yaml"
    path.write_text("decay_rate: 0.99\nmin_uses: 2\n")
    config = resolve.build("test", resolve.resolve("test", flags={**FLAGS, "norms_config": str(path)}).values)
    norms, record = execute.norms_config_of(config)
    assert norms == NormsConfig(decay_rate=0.99, min_uses=2)
    assert record["settings"]["decay_rate"] == 0.99 and record["file"] == str(path) and len(record["sha256"]) == 64
    before = SocietyModel.norms_config
    with execute.norms_settings(norms):
        assert SocietyModel.norms_config == norms
    assert SocietyModel.norms_config is before
    assert execute.norms_config_of(resolve.build("test", resolve.resolve("test", flags=FLAGS).values)) == (None, None)


def test_a_test_run_given_a_norms_config_records_it_and_acts_as_without(tmp_path):
    import glob
    from src import training_config as tc
    from src.run_record import read_run_record
    from tests.test_run_paths import run_py, training_run
    from tests.test_step_log import CONDITION
    config = tmp_path / "short.yaml"
    tc.save(tc.load(os.path.join(tc.CONFIG_DIR, "harvest.yaml")).with_values({"max_training_episodes": 2}), str(config))
    run_py(tmp_path, ["train", "-s", "42", "--days", "10", "--training-config", str(config), *CONDITION, "--yes"])
    trained = training_run(tmp_path)
    norms = tmp_path / "norms.yaml"
    norms.write_text("decay_rate: 0.99\nmin_uses: 2\n")
    reports = {}
    for name, extra in [("configured", ["--norms-config", str(norms)]), ("plain", [])]:
        folder = tmp_path / name
        run_py(tmp_path, ["test", "-s", "42", "--checkpoint", trained, "--test-episodes", "3", "--norms", "y", *CONDITION, "--yes",
                          "--run-folder", str(folder), *extra])
        reports[name] = {os.path.basename(p): open(p, "rb").read() for p in sorted(glob.glob(str(folder / "reports" / "*")))}
    recorded = read_run_record(str(tmp_path / "configured"))["configuration"]
    assert recorded["norms_config"]["settings"]["decay_rate"] == 0.99 and recorded["norms_config"]["settings"]["min_uses"] == 2
    assert "norms_config" not in read_run_record(str(tmp_path / "plain"))["configuration"]
    #the norms config changes only the norms: the agent and episode reports are the same
    same = [n for n in reports["plain"] if not n.endswith(("_emerged_norms.json", "_norm_episodes.csv"))]
    assert same and all(reports["configured"][n] == reports["plain"][n] for n in same)


def _repo_relative(path):
    return os.path.relpath(str(path), REPO)


def test_a_norms_test_passes_freezes_and_checks_its_norms_config(tmp_path):
    training, repo = verified_final(tmp_path)
    config = tmp_path / "norms.yaml"
    config.write_text("decay_rate: 0.99\n")
    experiment = nt.load(pilot_file(tmp_path, training, norms_config=_repo_relative(config)))
    command = nt.plan(experiment)[0]["command"]
    assert command[command.index("--norms-config") + 1] == "{repo}/" + _repo_relative(config)
    manifest = nt.freeze(experiment, repo=repo, log=lambda *a: None)
    assert manifest["norms_config"]["settings"]["decay_rate"] == 0.99
    assert manifest["norms_config"]["file"] == _repo_relative(config)
    nt.check_frozen(experiment, repo=repo)
    config.write_text("decay_rate: 0.9\n")
    with pytest.raises(nt.NormsTestError, match="norms config"):
        nt.check_frozen(experiment, repo=repo)


def test_a_norms_test_refuses_an_unpinned_artefact_an_absolute_path_and_norms_off(tmp_path):
    training, _ = verified_final(tmp_path)
    artefact = tmp_path / "antecedent.json"
    artefact.write_text(json.dumps({"format": ant.FORMAT, "version": ant.VERSION, "environment": "harvest", "num_agents": 4,
                                    "observation_size": 7, "well_being_boundaries": [], "features": []}))
    unpinned = tmp_path / "unpinned.yaml"
    unpinned.write_text(f"antecedent: {artefact}\n")
    with pytest.raises(nt.NormsTestError, match="antecedent_sha256"):
        nt.load(pilot_file(tmp_path, training, norms_config=_repo_relative(unpinned)))
    with pytest.raises(nt.NormsTestError, match="relative to the repository"):
        nt.load(pilot_file(tmp_path, training, norms_config=str(unpinned)))
    legacy = tmp_path / "legacy.yaml"
    legacy.write_text("min_uses: 2\n")
    with pytest.raises(nt.NormsTestError, match="only for rule-based"):
        nt.load(pilot_file(tmp_path, training, norms_config=_repo_relative(legacy), norms="n"))


# ── the comparison, on hand-made results ─────────────────────────

SEEDS = [1, 2, 3]


def results(emerged, need=None, first=None):
    """A hand-made result: per society (a, b), every seed's two episodes have emerged[society] norms, one cooperative in a's; with need
    {society: need-based share}; first {society: (first norm step, first cooperative step)}, every episode's window ending at 10"""
    rows = []
    for society, count in emerged.items():
        for seed in SEEDS:
            for episode in [1, 2]:
                cooperative = 1 if society == "a" else 0
                steps = (first or {}).get(society, (2, 3 if cooperative else None))
                rows.append({"test_condition": "c", "society": society, "training_seed": seed, "episode": episode,
                             "emerged_norms": count, "cooperative_norms": cooperative, "any_cooperative": cooperative,
                             "cooperative_proportion": cooperative / count, "norms_per_100_steps": count * 10.0,
                             "mean_reward_per_use": 1.0, "mean_adoption": 3.0, "first_norm_step": steps[0],
                             "first_cooperative_step": steps[1], "norm_window_end": 10})
    shares = None
    if need is not None:
        shares = pd.DataFrame([{"test_condition": "c", "society": s, "training_seed": seed, ns.NEED_METRIC: share}
                               for s, share in need.items() for seed in SEEDS])
    return {"episodes": pd.DataFrame(rows).astype({"first_cooperative_step": float}), "need_shares": shares}


def conclusion(table, item):
    rows = table[table["item"] == item]
    assert len(rows) == 1, item
    return rows.iloc[0]


def test_a_swap_in_the_order_of_societies_is_flagged_and_an_unchanged_order_is_not():
    main = results({"a": 3, "b": 1}, need={"a": 0.8, "b": 0.2})
    alternative = results({"a": 1, "b": 3}, need={"a": 0.8, "b": 0.2})
    compared = ns.compare(main, alternative, "alt")
    conclusions = compared["conclusions"]
    swapped = conclusion(conclusions, "order on emerged_norms")
    assert swapped["changed"] and swapped["main_conclusion"] == "a > b" and swapped["alternative_conclusion"] == "b > a"
    assert "a vs b" in swapped["detail"] and "3/3" in swapped["detail"]
    assert not conclusion(conclusions, "order on cooperative_norms")["changed"]
    assert not conclusion(conclusions, f"order on {ns.NEED_METRIC}")["changed"]
    pair = compared["pairs"].set_index("metric").loc["emerged_norms"]
    assert bool(pair["swapped"]) and (pair["main_a_higher"], pair["alternative_a_higher"], pair["main_seeds"]) == (3, 0, 3)
    order = compared["order"].set_index("metric").loc["emerged_norms"]
    assert not order["same_order"] and order["main_top"] == "a" and order["alternative_top"] == "b"
    #the same results: no conclusion changes
    assert not ns.compare(main, main, "same")["conclusions"]["changed"].any()


def test_a_society_whose_sharing_stops_being_mostly_need_based_is_flagged():
    main = results({"a": 2, "b": 2}, need={"a": 0.8, "b": 0.2})
    alternative = results({"a": 2, "b": 2}, need={"a": 0.4, "b": 0.2})
    conclusions = ns.compare(main, alternative, "alt")["conclusions"]
    flipped = conclusion(conclusions, "a mostly need-based")
    assert flipped["changed"] and (flipped["main_conclusion"], flipped["alternative_conclusion"]) == ("yes", "no")
    assert not conclusion(conclusions, "b mostly need-based")["changed"]
    #a is still above b, so the order on the share is unchanged
    assert not conclusion(conclusions, f"order on {ns.NEED_METRIC}")["changed"]


def test_a_change_in_the_emergence_curves_is_flagged():
    main = results({"a": 2, "b": 2}, first={"a": (2, 3), "b": (2, None)})
    #b's episodes now have a cooperative norm at step 4, and a's first norms come later
    alternative = results({"a": 2, "b": 2}, first={"a": (5, 6), "b": (2, 4)})
    compared = ns.compare(main, alternative, "alt")
    emergence = compared["emergence"].set_index(["society", "kind"])
    assert emergence.loc[("b", "cooperative norm"), "changed"] and emergence.loc[("b", "cooperative norm"), "max_curve_gap"] == 1
    assert not emergence.loc[("a", "cooperative norm"), "changed"]
    assert emergence.loc[("a", "any norm"), "main_median_step"] == 2 and emergence.loc[("a", "any norm"), "alternative_median_step"] == 5
    conclusions = compared["conclusions"]
    assert conclusion(conclusions, "b, cooperative norm: 50% reached in most seeds")["changed"]
    #b now has a cooperative norm in every episode, as a had: by the last step their shares are equal, and the order changes
    by_horizon = conclusion(conclusions, "order on emergence_share_by_horizon_cooperative_norm")
    assert by_horizon["changed"] and (by_horizon["main_conclusion"], by_horizon["alternative_conclusion"]) == ("a > b", "a = b")


# ── the comparison, end to end ───────────────────────────────────

def harvest_experiment(root, name, throws, settings, artefact, changed_report=False):
    """A small Harvest norms experiment in root/name: baseline and veto, three seeds of three 10-day episodes; veto's runs have the
    need-based throw in throws[veto] episodes, baseline's in throws[baseline]; its manifest records a norms config with settings"""
    folder = root / name
    os.makedirs(folder)
    (folder / "manifest.json").write_text(json.dumps({"norms_config": {"settings": {**settings, "antecedent": str(artefact)}}}))
    condition = "colours_4agents_10days"
    for society in ["baseline", "veto"]:
        for seed in SEEDS:
            agent_rows, episode_rows = [], []
            for episode in range(1, 4):
                for agent in range(4):
                    agent_rows += [{"agent_id": agent, "episode": episode, "day": day, "berries": 0,
                                    "berries_consumed": 3 + agent + seed if day == 10 else 0, "days_left_to_live": 5 + seed + agent}
                                   for day in range(1, 11)]
                episode_rows.append({"episode": episode, "num_emerged_norms": 1, "seed": 1000, "epsilon": 0,
                                     "mean_reward": 1.0 + (0.5 if changed_report and episode == 2 else 0)})
            episodes = {str(e): [norm(NEED if e <= throws[society] else NOT_NEED)] for e in range(1, 4)}
            timing = {e: (2, 2, 10) for e in range(1, 4)}
            run = folder / "test" / condition / society / f"train_seed_{seed}"
            write_run(str(run), "test", society, seed, condition, agent_rows, episode_rows)
            write_norms(str(run / "data" / "results" / "current_run"), f"colours_{society}", episodes, timing)
    return str(folder)


def test_the_comparison_writes_which_conclusions_change_and_never_overwrites(tmp_path):
    artefact = tmp_path / "antecedent.json"
    artefact.write_text(json.dumps(ARTEFACT))
    main = harvest_experiment(tmp_path, "main_runs", {"baseline": 1, "veto": 3}, {"decay_rate": 0.95}, artefact)
    #with the alternative, baseline's throws are need-based in every episode and veto's in one: the need-based order swaps
    alternative = harvest_experiment(tmp_path, "harvest_norms_sensitivity_x", {"baseline": 3, "veto": 1}, {"decay_rate": 0.99}, artefact)
    out = tmp_path / "out"
    written = ns.run(main, [alternative], str(out), log=lambda *a: None)
    for name in ["conclusions.csv", "society_order.csv", "society_pairs.csv", "need_based.csv", "emergence.csv", "run_values.csv",
                 "runs_compared.csv", "settings.csv", "summary.md", "provenance.json"]:
        assert (out / name).exists(), name
    conclusions = pd.read_csv(out / "conclusions.csv")
    need_order = conclusions[conclusions["item"] == f"order on {ns.NEED_METRIC}"].iloc[0]
    assert need_order["changed"] and need_order["main_conclusion"] == "veto > baseline"
    assert need_order["alternative_conclusion"] == "baseline > veto"
    emerged = conclusions[conclusions["item"] == "order on emerged_norms"].iloc[0]
    assert not emerged["changed"] and emerged["main_conclusion"] == "baseline = veto"
    settings = pd.read_csv(out / "settings.csv", dtype=str)
    assert settings[["setting", "main", "alternative_value"]].values.tolist() == [["decay_rate", "0.95", "0.99"]]
    assert (written["runs"]["episodes_differing"] == 0).all() and len(written["runs"]) == 6
    summary = (out / "summary.md").read_text()
    assert "harvest_norms_sensitivity_x" in summary and "decay_rate 0.95 -> 0.99" in summary and "every episode report column" in summary
    #every file sorted and the same on a second run
    again = ns.run(main, [alternative], str(tmp_path / "again"), log=lambda *a: None)
    for name in ["conclusions.csv", "society_pairs.csv", "run_values.csv", "emergence.csv"]:
        assert (out / name).read_bytes() == (tmp_path / "again" / name).read_bytes(), name
    with pytest.raises(SystemExit, match="exists"):
        ns.run(main, [alternative], str(out), log=lambda *a: None)
    assert again is not None


def test_episodes_the_alternative_played_differently_are_reported(tmp_path):
    artefact = tmp_path / "antecedent.json"
    artefact.write_text(json.dumps(ARTEFACT))
    main = harvest_experiment(tmp_path, "main_runs", {"baseline": 1, "veto": 3}, {}, artefact)
    alternative = harvest_experiment(tmp_path, "alt", {"baseline": 1, "veto": 3}, {}, artefact, changed_report=True)
    written = ns.run(main, [alternative], str(tmp_path / "out"), log=lambda *a: None)
    assert (written["runs"]["episodes_differing"] == 1).all()
    assert "episodes differ" in (tmp_path / "out" / "summary.md").read_text()


def test_only_the_alternatives_episodes_of_the_main_runs_are_compared(tmp_path):
    artefact = tmp_path / "antecedent.json"
    artefact.write_text(json.dumps(ARTEFACT))
    main = harvest_experiment(tmp_path, "main_runs", {"baseline": 2, "veto": 3}, {}, artefact)
    alternative = harvest_experiment(tmp_path, "alt", {"baseline": 2, "veto": 3}, {}, artefact)
    #the alternative ran two episodes: the main runs' third is left out
    for report in (tmp_path / "alt").rglob("model_episode_reports_*.csv"):
        table = pd.read_csv(report)
        table[table["episode"] <= 2].to_csv(report, index=False)
    for report in (tmp_path / "alt").rglob("agent_reports_*.csv"):
        table = pd.read_csv(report)
        table[table["episode"] <= 2].to_csv(report, index=False)
    written = ns.run(main, [alternative], str(tmp_path / "out"), log=lambda *a: None)
    assert set(written["runs"]["episodes"]) == {2} and (written["runs"]["episodes_compared"] == 2).all()
    values = written["values"]
    need = values[(values["metric"] == ns.NEED_METRIC) & (values["society"] == "baseline") & (values["experiment"] == ns.MAIN)]
    #baseline's throw was need-based in episodes 1 and 2 and not in episode 3: all need-based over the first two (half over all three)
    assert len(need) == 3 and np.allclose(need["value"], 1.0)

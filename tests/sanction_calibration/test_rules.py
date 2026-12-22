"""
Rule A and Rule B (src/sanction_calibration/rules.py) on synthetic statistics: the worked examples of docs/sanction_calibration.md,
λ, the clamp and flags, the anchor, scopes and the self/others report.
"""
import numpy as np
import pytest

from src.sanction_calibration.rules import rule_a, rule_b, calibrate, scaled, BLOCKING_FLAGS
from src.sanction_calibration.statistics import Society, columns_for

SETUPS = ("utilitarian", "average")


def test_rule_a_worked_example():
    assert rule_a(0.15, 0.6) == pytest.approx(0.25)
    assert rule_a(0.15, 0.6, lam=3) == pytest.approx(0.75)
    assert rule_a(0.15, 0.0) == np.inf


def test_rule_b_worked_example():
    f, anchor, gap, numerator = rule_b(60, 15, [[35.0]], -45)
    assert f == pytest.approx(0.5625) and gap == 80 and numerator == 45 and anchor == 0
    assert rule_b(60, 15, [[35.0]], -45, lam=0.3)[0] == pytest.approx(0.16875)


def test_rule_b_clamps_a_zero_or_negative_gap_to_a_finite_f():
    for s_anchor in [-45.0, -50.0]:
        f, _, gap, _ = rule_b(60, 15, [[s_anchor]], -45, epsilon=1e-9)
        assert np.isfinite(f) and gap <= 0


def test_rule_b_anchor_is_the_candidate_with_the_largest_s():
    f, anchor, gap, _ = rule_b(60, 15, [[10.0], [35.0], [20.0]], -45)
    assert anchor == 1 and gap == 80


def make(name, rng, seeds, episodes, steps, abs_r, G, S, abs_u, setups=SETUPS, noise=0.0):
    """A society whose every row has these values (plus noise), for every setup and part alike"""
    columns = columns_for(setups)
    X = np.zeros((len(seeds) if seeds else 1, episodes, len(columns)))
    X[..., columns["steps"]] = steps
    X[..., columns["abs_r"]] = abs_r * steps
    X[..., columns["G"]] = G + noise * rng.standard_normal(X.shape[:2])
    for s in setups:
        for p in ["u", "u_self", "u_others"]:
            X[..., columns[f"S|{s}|{p}"]] = S + noise * rng.standard_normal(X.shape[:2])
            X[..., columns[f"abs|{s}|{p}"]] = abs_u * steps
            X[..., columns[f"fired|{s}|{p}"]] = abs_u * steps
    return Society(name, seeds, X, columns, setups)


def worked(noise=0.0, anchor_S=35.0):
    rng = np.random.default_rng(0)
    societies = {"baseline": make("baseline", rng, [1, 2, 3], 20, 800, 0.15, 60, -45, 0.6, noise=noise),
                 "random": make("random", rng, None, 20, 800, 0.3, 15, -45, 0.9, noise=noise),
                 "c_f1": make("c_f1", rng, [1, 2, 3], 20, 800, 0.2, 40, 10, 0.7, noise=noise),
                 "c_f10": make("c_f10", rng, [1, 2, 3], 20, 800, 0.2, 30, anchor_S, 0.8, noise=noise),
                 "c_so": make("c_so", rng, [1, 2, 3], 20, 800, 0.0, 0, 20, 0.8, noise=noise)}
    candidates = {s: {"f1": "c_f1", "f10": "c_f10", "sanction_only": "c_so"} for s in SETUPS}
    return societies, candidates


def test_calibrate_gives_the_worked_examples_for_every_setup_and_scope():
    societies, candidates = worked()
    results = calibrate(societies, SETUPS, candidates, resamples=200)
    for setup in SETUPS:
        assert results["A"]["per_setup"][setup]["f"] == pytest.approx(0.25)
        b = results["B"]["per_setup"][setup]
        assert b["f"] == pytest.approx(0.5625) and b["anchor"] == "f10" and b["runner_up"] == "sanction_only"
        #without noise every resample gives the same f and anchor
        assert b["f_ci"] == pytest.approx([0.5625, 0.5625]) and b["anchor_share"]["f10"] == 1
        assert "anchor_is_largest_fc" in b["flags"] and not set(b["flags"]) & BLOCKING_FLAGS
    assert results["A"]["shared"]["f"] == pytest.approx(0.25) and results["A"]["shared"]["reference_setup"] == "average"


def test_lambda_scales_f_and_its_interval():
    societies, candidates = worked(noise=2.0)
    one = calibrate(societies, SETUPS, candidates, resamples=300, lam=1.0)
    three = calibrate(societies, SETUPS, candidates, resamples=300, lam=3.0)
    for rule in "AB":
        a, b = one[rule]["per_setup"]["average"], three[rule]["per_setup"]["average"]
        assert b["f"] == pytest.approx(3 * a["f"]) and b["f_unit"] == pytest.approx(a["f_unit"])
        assert b["f_ci"] == pytest.approx([3 * v for v in a["f_ci"]])
        assert scaled(a, 3.0)["f"] == pytest.approx(b["f"]) and scaled(a, 3.0)["f_ci"] == pytest.approx(b["f_ci"])


def lower_other_candidates(societies):
    for name in ["c_f1", "c_so"]:
        societies[name].X[..., [societies[name].columns[f"S|{s}|{p}"] for s in SETUPS for p in ["u", "u_self", "u_others"]]] = -60


def test_a_gap_at_or_below_zero_is_clamped_and_flagged():
    societies, candidates = worked(anchor_S=-50.0)
    lower_other_candidates(societies)
    b = calibrate(societies, SETUPS, candidates, resamples=100)["B"]["per_setup"]["average"]
    assert np.isfinite(b["f"]) and {"denominator_clamped", "gap_ci_includes_zero"} <= set(b["flags"])


def test_a_noisy_gap_spanning_zero_is_flagged():
    societies, candidates = worked(noise=40.0, anchor_S=-44.0)
    lower_other_candidates(societies)
    b = calibrate(societies, SETUPS, candidates, resamples=500)["B"]["per_setup"]["average"]
    assert b["anchor"] == "f10" and b["gap_ci"][0] < 0 < b["gap_ci"][1] and "gap_ci_includes_zero" in b["flags"]


def test_a_baseline_society_no_better_than_random_is_flagged():
    societies, candidates = worked()
    societies["random"].X[..., societies["random"].columns["G"]] = 70
    assert "nonpositive_numerator" in calibrate(societies, SETUPS, candidates, resamples=50)["B"]["per_setup"]["average"]["flags"]


def test_a_setup_that_never_fires_is_flagged_for_rule_a():
    societies, candidates = worked()
    s = societies["baseline"]
    s.X[..., [s.columns[f"abs|utilitarian|{p}"] for p in ["u", "u_self", "u_others"]]] = 0
    entry = calibrate(societies, SETUPS, candidates, resamples=50)["A"]["per_setup"]["utilitarian"]
    assert entry["flags"] == ["never_fires"] and entry["f"] == np.inf


def test_without_candidates_only_rule_a_is_computed():
    societies, _ = worked()
    results = calibrate({k: societies[k] for k in ["baseline", "random"]}, SETUPS, {}, resamples=50)
    assert results["B"]["per_setup"] == {} and results["B"]["shared"] is None and results["A"]["shared"] is not None


def test_others_only_uses_the_others_part():
    societies, candidates = worked()
    s = societies["baseline"]
    s.X[..., s.columns["abs|average|u_others"]] = 0.3 * 800
    results = calibrate(societies, SETUPS, candidates, resamples=50)
    assert results["A"]["others_only"]["average"]["f"] == pytest.approx(0.5)
    assert results["A"]["per_setup"]["average"]["f"] == pytest.approx(0.25)

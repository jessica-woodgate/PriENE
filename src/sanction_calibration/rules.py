"""
The calibration rules (docs/sanction_calibration.md §4.5), on societies' statistics (src/sanction_calibration/statistics.py), with
bootstrap uncertainty (src/sanction_calibration/bootstrap.py):

    Rule A (per-step matching):  f = λ · E|r_t|[baseline] / E|u_t|[baseline]
    Rule B (gap matching):       f = λ · (G[baseline] - G[random]) / max(S[anchor] - S[baseline], ε)

E|·| are means per agent-step, zeros included; G the environment return and S the unit-sanction sum per agent per episode; the anchor is,
for each setup, the candidate society (trained with that setup) with the largest S. ε only keeps the division defined: a gap below it is
flagged (denominator_clamped), as is one whose bootstrap interval includes 0 (gap_ci_includes_zero).

Every f is computed for part u (the sanction as received) and, for reporting only, u_others (others_only). Scope per_setup gives each
setup its own f; shared gives every setup the reference setup's.
"""
import numpy as np

from .bootstrap import Resamples, Resampled

LOW, HIGH = 2.5, 97.5


def rule_a(abs_r, abs_u, lam=1.0):
    """λ E|r| / E|u| (elementwise; inf where E|u| is 0)"""
    abs_r, abs_u = np.asarray(abs_r, dtype=float), np.asarray(abs_u, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return lam * np.where(abs_u > 0, abs_r / np.where(abs_u > 0, abs_u, 1), np.inf)


def rule_b(g_baseline, g_random, s_candidates, s_baseline, lam=1.0, epsilon=1e-9):
    """
    λ (G_baseline - G_random) / max(S_anchor - S_baseline, ε), elementwise over resamples; s_candidates stacks the candidates' S along
    axis 0. Returns f, the anchor's index (into s_candidates), the gap S_anchor - S_baseline and the numerator
    """
    s_candidates = np.asarray(s_candidates, dtype=float)
    anchor = np.argmax(s_candidates, axis=0)
    s_anchor = np.max(s_candidates, axis=0)
    gap = s_anchor - np.asarray(s_baseline, dtype=float)
    numerator = np.asarray(g_baseline, dtype=float) - np.asarray(g_random, dtype=float)
    return lam * numerator / np.maximum(gap, epsilon), anchor, gap, numerator


def _interval(values):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return None, None
    return float(np.median(finite)), [float(np.percentile(finite, LOW)), float(np.percentile(finite, HIGH))]


def _includes_zero(interval):
    #the gap isn't clearly positive: its interval reaches 0 (or lies wholly below it)
    return interval is None or interval[0] <= 0


def _f_entry(f_point, f_boot, lam):
    median, interval = _interval(f_boot)
    return {"f_unit": float(f_point / lam) if lam else float("nan"), "f": float(f_point), "f_boot_median": median, "f_ci": interval}


def calibrate(societies, setups, candidates, *, reference_setup="average", lam=1.0, epsilon=1e-9, resamples=10000, seed=5001,
              paired=True):
    """
    Every rule's f, for every setup and scope, from societies (by name: "baseline", "random", and the candidates) with bootstrap
    intervals. candidates maps each setup to its candidates, {label: society name} (labels f1, f3, ..., sanction_only); a setup without
    candidates gets no Rule B (stage 1). With lam 0, f_unit (the f at λ = 1) can't be recovered, so give lam > 0 and scale afterwards
    """
    baseline = societies["baseline"]
    boot = Resamples(societies, resamples, seed, paired)
    resampled = {name: Resampled(s, boot) for name, s in societies.items()}
    rs = resampled["baseline"]
    results = {"A": {"per_setup": {}, "others_only": {}}, "B": {"per_setup": {}, "others_only": {}}}
    for setup in setups:
        for part, key in [("u", "per_setup"), ("u_others", "others_only")]:
            abs_name = f"abs|{setup}|{part}"
            point = rule_a(baseline.per_step("abs_r"), baseline.per_step(abs_name), lam)
            boot_f = rule_a(rs.per_step("abs_r"), rs.per_step(abs_name), lam)
            entry = _f_entry(point, boot_f, lam)
            entry["flags"] = ["never_fires"] if baseline.per_step(abs_name) == 0 else []
            results["A"][key][setup] = entry
            if "random" in societies and candidates.get(setup):
                results["B"][key][setup] = _rule_b_entry(societies, resampled, setup, part, candidates[setup], lam, epsilon)
    for rule in results:
        reference = results[rule]["per_setup"].get(reference_setup)
        results[rule]["shared"] = dict(reference, reference_setup=reference_setup) if reference else None
    return results


def _rule_b_entry(societies, resampled, setup, part, setup_candidates, lam, epsilon):
    labels = list(setup_candidates)
    s_name = f"S|{setup}|{part}"
    baseline, random_ = societies["baseline"], societies["random"]
    point_s = [societies[setup_candidates[label]].mean(s_name) for label in labels]
    f, anchor, gap, numerator = rule_b(baseline.mean("G"), random_.mean("G"), point_s, baseline.mean(s_name), lam, epsilon)
    boot_s = np.stack([resampled[setup_candidates[label]].mean(s_name) for label in labels])
    boot_f, boot_anchor, boot_gap, _ = rule_b(resampled["baseline"].mean("G"), resampled["random"].mean("G"), boot_s,
                                              resampled["baseline"].mean(s_name), lam, epsilon)
    entry = _f_entry(f, boot_f, lam)
    shares = {label: float(np.mean(boot_anchor == i)) for i, label in enumerate(labels)}
    order = np.argsort(point_s)[::-1]
    gap_median, gap_ci = _interval(boot_gap)
    entry.update({"anchor": labels[int(anchor)], "anchor_share": shares, "runner_up": labels[int(order[1])] if len(labels) > 1 else None,
                  "candidate_S": dict(zip(labels, map(float, point_s))), "numerator": float(numerator), "denominator": float(gap),
                  "gap_ci": gap_ci})
    flags = []
    if gap < epsilon:
        flags.append("denominator_clamped")
    if _includes_zero(gap_ci):
        flags.append("gap_ci_includes_zero")
    fc = {label: float(label[1:]) for label in labels if label.startswith("f")}
    if fc and entry["anchor"] == max(fc, key=fc.get):
        flags.append("anchor_is_largest_fc")
    if entry["anchor"] == "sanction_only":
        flags.append("anchor_is_sanction_only")
    if numerator <= 0:
        flags.append("nonpositive_numerator")
    entry["flags"] = flags
    return entry


#flags that make a result unusable for training (src/training_config.py refuses them unless allow_flagged); the rest are warnings
BLOCKING_FLAGS = {"never_fires", "denominator_clamped", "gap_ci_includes_zero", "nonpositive_numerator"}


def scaled(entry, lam):
    """An entry's f (and interval) at another λ, from its f_unit: f is linear in λ"""
    if entry is None:
        return None
    ratio = lam / (entry["f"] / entry["f_unit"]) if entry["f_unit"] else float("nan")
    out = dict(entry)
    out["f"] = entry["f_unit"] * lam
    for name in ["f_boot_median"]:
        out[name] = None if entry[name] is None else entry[name] * ratio
    out["f_ci"] = None if entry["f_ci"] is None else [v * ratio for v in entry["f_ci"]]
    return out

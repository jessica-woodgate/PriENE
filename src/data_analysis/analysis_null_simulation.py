"""
Null simulation (docs/data_analysis.md): societies with no true difference, each trained once per seed and tested on the same test
episodes. How often does each test find a difference at p < 0.05? A test that holds its level does so 5% of the time.

    python -m src.data_analysis.analysis_null_simulation                     # 200 repetitions, 2 societies; a few minutes
    python -m src.data_analysis.analysis_null_simulation --societies 8 --no-mixed   # as harvest_final: each society against the first

Each episode's value is the seed's effect (shared by every society's run with that seed) + the run's own level (each trained network's)
+ the episode's effect (shared, as every run sees the same test episodes) + noise. The rates depend on these variance components
(SD_SEED, SD_RUN, SD_EPISODE, SD_NOISE): the more a run's own level varies against the noise, the more often the tests that treat
episodes as replicates find differences that aren't there. They are set here, not estimated from any experiment's results.

The tests (with more than 2 societies, each society against the first; the rate is per comparison, before any correction):
    main test -- the analysis's step 2: run means, mean ~ society + seed (run_level_contrasts)
    paired t on run means, Welch t on run means -- a simpler test of the same means, and one that ignores the seeds' pairing
    mixed model with a run term (t on the runs' residual df, and z) -- a model of the episodes that knows which run each is from
    mixed model without a run term (z) -- the analysis before docs/data_analysis.md
    episode-level ANOVA -- the original paper's, every episode a replicate
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from src.data_analysis.shared.statistics import per_seed, run_level_contrasts

SD_SEED, SD_RUN, SD_EPISODE, SD_NOISE = 0.5, 1.0, 0.5, 3.0
REFERENCE = "society_0"


def simulate(rng, societies=2, seeds=5, episodes=100):
    """One experiment's episode-level data (the analysis's long table) with no difference between societies"""
    seed_effect = rng.normal(0, SD_SEED, seeds)
    episode_effect = rng.normal(0, SD_EPISODE, episodes)
    rows = []
    for society in range(societies):
        for seed in range(seeds):
            value = seed_effect[seed] + rng.normal(0, SD_RUN) + episode_effect + rng.normal(0, SD_NOISE, episodes)
            rows.append(pd.DataFrame({"test_condition": "null", "metric": "value", "society": f"society_{society}", "training_seed": seed + 1,
                                      "episode": np.arange(1, episodes + 1), "value": value}))
    return pd.concat(rows, ignore_index=True)


def mixed_model(data, run_effect=True):
    """
    value ~ society + (1 | training_seed) + (1 | society:training_seed) + (1 | episode), REFERENCE the reference society. Training seeds and
    test episodes are shared by every society, so both are crossed random effects; society:training_seed is the trained run, whose
    episodes share one network: without it (run_effect False) the episodes of a run count as independent replicates. All three are fitted
    as variance components of one group. Returns the fit
    """
    import statsmodels.formula.api as smf
    data = data.assign(group=1, run=data["society"] + "|" + data["training_seed"].astype(str))
    components = {"training_seed": "0 + C(training_seed)", "run": "0 + C(run)", "episode": "0 + C(episode)"}
    if not run_effect:
        del components["run"]
    model = smf.mixedlm(f"value ~ C(society, Treatment(reference='{REFERENCE}'))", data, groups="group", re_formula="0", vc_formula=components)
    #with the run term, lbfgs can stop far from the best fit and still report convergence (e.g. a spurious episode variance when episodes
    #have none): fitted with Powell too, and the better (higher restricted likelihood) kept
    fits = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for method in (["lbfgs", "powell"], ["powell"]):
            try:
                fits.append(model.fit(reml=True, method=method))
            except (np.linalg.LinAlgError, ValueError):
                if method == ["powell"] and not fits:
                    raise
    return max(fits, key=lambda f: f.llf)


def mixed_model_p_values(fit, societies, df=None):
    """The Wald test of each society's difference from REFERENCE: p from t on df (the run-level residual df: few runs inform a society's
    effect, so a normal z is too liberal), or from the normal if df is None"""
    p = []
    for society in societies:
        name = next(n for n in fit.fe_params.index if f"[T.{society}]" in n)
        z = abs(fit.fe_params[name]) / np.sqrt(fit.cov_params().loc[name, name])
        p.append(2 * (stats.t.sf(z, df) if df else stats.norm.sf(z)))
    return p


def p_values(data, mixed=True):
    """Each test's p-values for each society against the first (REFERENCE)"""
    others = sorted(set(data["society"]) - {REFERENCE})
    pairs = [(other, REFERENCE) for other in others]
    seed_means = per_seed(data)
    wide = seed_means.pivot(index="training_seed", columns="society", values="mean")
    p = {"main test (run means, seed as block)": list(run_level_contrasts(seed_means, pairs=lambda societies: pairs)["p"]),
         "paired t on run means": [stats.ttest_rel(wide[a], wide[b]).pvalue for a, b in pairs],
         "Welch t on run means": [stats.ttest_ind(wide[a], wide[b], equal_var=False).pvalue for a, b in pairs],
         "episode-level ANOVA (the original paper's)": [stats.f_oneway(data[data["society"] == a]["value"], data[data["society"] == b]["value"]).pvalue
                                                        for a, b in pairs]}
    if mixed:
        runs = data[["society", "training_seed"]].drop_duplicates()
        df = len(runs) - runs["society"].nunique() - (runs["training_seed"].nunique() - 1)
        fit = mixed_model(data)
        p["mixed model with a run term, t"] = mixed_model_p_values(fit, others, df)
        p["mixed model with a run term, z"] = mixed_model_p_values(fit, others)
        p["mixed model without a run term, z"] = mixed_model_p_values(mixed_model(data, run_effect=False), others)
    return p


def false_positive_rates(reps=200, societies=2, seeds=5, episodes=100, mixed=True, seed=1):
    """Each test's share of comparisons with p < 0.05 over reps simulated experiments with no difference"""
    rng = np.random.default_rng(seed)
    hits, comparisons = {}, 0
    for _ in range(reps):
        for test, values in p_values(simulate(rng, societies, seeds, episodes), mixed).items():
            hits[test] = hits.get(test, 0) + sum(value < 0.05 for value in values)
        comparisons += societies - 1
    return {test: count / comparisons for test, count in hits.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reps", type=int, default=200)
    parser.add_argument("--societies", type=int, default=2)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--no-mixed", action="store_true", help="Leave out the mixed models (the slow part)")
    args = parser.parse_args()
    rates = false_positive_rates(args.reps, args.societies, args.seeds, args.episodes, not args.no_mixed)
    print(f"{args.reps} experiments, {args.societies} societies x {args.seeds} seeds x {args.episodes} episodes, no true difference; "
          f"SDs: seed {SD_SEED}, run {SD_RUN}, episode {SD_EPISODE}, noise {SD_NOISE}")
    for test, rate in rates.items():
        print(f"{test:45s} false-positive rate {rate:.3f}")


if __name__ == "__main__":
    main()

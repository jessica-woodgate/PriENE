# Analysis code audit

**Status: Checkpoint 2, 16 Dec 2026. The work is done, on the branch `refactor/analysis-consolidation` (not merged or pushed).** First
come the decisions, then the result. Sections 1–6 are the audit as written before any change, at commit `2b5303e8`: their file names
and line numbers are the old ones.

## Decisions at Checkpoint 1

1. **`analysis_2` is the one analysis method.** `multiseed_analysis` makes it, and whatever it took from `analysis_1` is computed by the same
   command and written in `analysis_2`. The rest of `analysis_1`'s method is removed (recoverable from the tag `pre-analysis-cleanup`).
   The existing `analysis_1/` results stay where they are.
2. **`analysis_2`'s results are in git.**
3. **PriENE is chosen by Borda count over well-being (days left to live) and berries:** one vote per metric, M1–M4 of each (8 votes), each
   ranking the aggregations by their mean over the training seeds. Before, 12 metrics voted (also days alive and M5). Ranking by mean
   rank, as the code does, is the same as a Borda count, so only the metrics change. The existing tie-break stays.
   - No single condition's PriENE changes.
   - **Over all conditions together, veto and optimist tie 17–17**, and the tie-break (standardised advantage, +0.02 against −0.02)
     gives optimist. Before, it was veto.
4. **`legacy_analysis.py` is deleted;** the paper's supplement won't use it.
5. **Fruit Market and Commons Harvest have no main metrics for now.**
6. `run.py graphs` and its classes, `--scoring accuracy` and `throw_rate_diagnostic.py` are deleted (decided at Checkpoint 2).

## Checkpoint 2: the result

### How to run each analysis

All are `python -m src.data_analysis.<command>`, from the project's folder.

| Analysis | Command | Writes, in the experiment's `analysis/` |
|---|---|---|
| Main analysis | `multiseed_analysis configs/experiments/harvest_final.yaml --workers 8` (about 6 min) | `analysis_2/` |
| Paper's tables and figures | `paper_outputs configs/experiments/harvest_final.yaml` | `analysis_2/analysis_episode_mean/latex/paper/` |
| Norms | `norm_analysis runs/harvest/harvest_norms_final --antecedent runs/harvest/harvest_norms_pilot/analysis/antecedent_selection_v2_plus_distance_to_berry/antecedent.json --workers 8` | `analysis_norms/` |
| Check on PriENE's choice | `aggregation_voting runs/harvest/harvest_final` | `analysis_2/analysis_voting_check/` |
| Norm experiments' checks | `norms_reproduction`, `norm_sensitivity` (as before) | `reproduction/`, `norm_sensitivity/` |
| Tests' false-positive rates | `analysis_null_simulation` | prints them |

`--out` writes anywhere else.

### What changed

- **`multiseed_analysis` is the `analysis_2` method,** and computes what `analysis_2` used to read from `analysis_1`. `descriptive_analysis`
  is merged into it.
- **PriENE is chosen on 8 votes,** as decided. The plan (`docs/data_analysis.md`, *Deviations*) records the change.
- **Norms have a command of their own,** which works for every environment. `multiseed_analysis` works for an environment that declares main
  metrics, and stops with a message for Fruit Market and Commons Harvest.
- **The paper's scripts are in `paper_outputs`,** which takes PriENE's identity, the degrees of freedom and the standard errors from the
  analysis rather than fixing or working them out. It also makes `table_borda.tex`, which had no generator.
- **Removed:** `legacy_analysis`, `descriptive_analysis`, and from `multiseed_analysis` the other ways of computing the metrics, mixed models
  (now in the simulation), learning curves and summaries.
- **Removed after Checkpoint 2:** `run.py graphs` with `DataAnalysis`, `society_analysis.py` and `NormProcessing` (`merge_episode_norms` stays,
  as the norm analysis uses it); the first antecedent selection (`--scoring accuracy`); `throw_rate_diagnostic.py`. Their results in `runs/`
  are kept. `git show pre-analysis-cleanup:<file>` recovers any of it.
- One copy each of the functions listed in section 2.3 that the kept analyses use. `src/data_analysis` went from 8,688 to 6,083 lines.

### Final structure

```
src/data_analysis/
  multiseed_analysis.py, paper_outputs.py, norm_analysis.py          the analyses
  aggregation_voting.py, norms_reproduction.py, norm_sensitivity.py, analysis_null_simulation.py     checks
  antecedent_selection.py, antecedent_scoring.py                     upstream of the norm experiments
  norm_processing.py                                                 merges a norm over a run's episodes (shared/norms.py uses it)
  run_manifest.py                                                    lists an experiment's files
  shared/         loading, statistics, selection, step_metrics, tables, plotting, norms, norm_plots, societies, provenance
  environments/   what is specific to harvest, fruit_market and commons_harvest
```

### Verification

The baseline is every command in section 1, run from the tag on the full data. The new results come from commit `b46da1b7`, with nothing
uncommitted.

| What | Result |
|---|---|
| `analysis_2`, figures and tables | 543 files byte-identical, all 504 PNGs among them. The 32 PDFs differ in bytes and weren't compared further; they are the same figures as PNGs |
| `analysis_2`, numbers | within 6e-15 (relative): the last digit, as values aren't written to CSV and read back any more |
| `analysis_2`, intended differences | PriENE's rows for `all_conditions` (veto → optimist), the columns recording the votes, the README, the list of checks |
| Numbers that came from `analysis_1` | identical (160,000 episode rows; all run means and tests), apart from the same `all_conditions` rows |
| Norms | all 132 tables and figures identical; `episodes.csv` has extra columns |
| Reproduction and sensitivity checks | identical |
| Simulation | p values within 3e-15 |
| Paper's comparison and significance tables | identical. The box plots' numbers are too. The Borda and Condorcet tables now have 8 votes, as decided |
| Antecedent selection and its quartile refit, after the later deletions, on the real pilot | every file identical, except `provenance.json` |
| Reference outputs, after removing the `graphs` step | its 110 hashes removed; the same run's other 273 are unchanged |
| Test suite, after the later deletions | 1,884 passed, 2 expected failures |

### Results: where they are

- **`analysis_2/` holds the new results** (approved on 16 Dec 2026). They were made in a folder called `analysis_2_new/` and copied over, so
  the two provenance files name that folder. The version of 15 Dec 2026, with the 12-vote choice, is in git: commit `f4fb8fdc`.
- Files only the old version had were kept, unchanged: `analysis_voting/`, `analysis_voting_berries_wellbeing/`, and in
  `analysis_episode_mean/latex/paper/` the three original scripts and the `preview*` files. The previews of the voting tables show the old
  12 votes, and running `make_voting_tables.py` would write the old tables again: use `paper_outputs`.
- `analysis_1/` and `harvest_norms_final/analysis/` are untouched.

### Flagged, not changed

1. **PriENE's choice is not stable over training seeds.** With each seed on its own, the chosen aggregation is chosen in 0 to 2 of the 5
   (0 in basic_noseasons), and majoritarian in up to 4. This was nearly the same with 12 votes. The paper should say so.
2. **`all_conditions` is a tie,** settled by a standardised advantage of +0.02 against −0.02.
3. **Significance is corrected over different sets of pairs** (section 6, point 1): unchanged.
4. **The paper's M5 is the analysis's M6** ("all agents survive"): unchanged.
5. **The paper's box plots and tables cover `harvest_final`'s scenarios only;** `paper_outputs` names them.
6. Section 6's points 2 and 3 are resolved. Point 5 is too for `analysis_2/`, but still holds for `analysis_1/` and the two
   voting folders.

Short names used below: `msa` = `src/data_analysis/multiseed_analysis.py`, `desc` = `src/data_analysis/descriptive_analysis.py`. Other
files without a path are in `src/data_analysis/`.

## 1. What produces the reference outputs

The reference folders are `runs/harvest/harvest_final/analysis/analysis_2/` and `runs/harvest/harvest_norms_final/analysis/`.

**They come from two methods, not one, and both are canonical.** `analysis_2` is made by `desc`, but it reads `analysis_1`, which `msa`
makes. `harvest_norms_final` is made by `msa` and has `analysis_1`'s layout. So `msa` can't be treated as an older method.

| Output | Command (`python -m src.data_analysis.…`) | Recorded commit | Clean? |
|---|---|---|---|
| `analysis_1/` (input to `analysis_2`) | `multiseed_analysis configs/experiments/harvest_final.yaml --aggregations veto optimist average majoritarian --workers 4` | 34ccdd65 | no |
| `analysis_2/` (three `analysis_*_mean/` folders, README, checks) | `descriptive_analysis configs/experiments/harvest_final.yaml --workers 6` | f09a63da | no |
| `analysis_2/analysis_voting/` | `aggregation_voting runs/harvest/harvest_final` | f09a63da | no |
| `analysis_2/analysis_voting_berries_wellbeing/` | the same with `--metrics` (M1–M4 of days left and berries, and M6) and `--out` | 27d98b5f | no |
| `analysis_2/analysis_episode_mean/latex/paper/` | three scripts stored **in that results folder**: `make_paper_tables.py`, `make_paper_boxplots.py`, `make_voting_tables.py` | none | not in git |
| `harvest_norms_final/analysis/` | `multiseed_analysis runs/harvest/harvest_norms_final --aggregations … --antecedent <pilot>/analysis/antecedent_selection_v2_plus_distance_to_berry/antecedent.json --workers 8` | cf6fd122 | yes |
| `…/analysis/reproduction/` | `norms_reproduction runs/harvest/harvest_norms_final --workers 8` | cf6fd122 | yes |
| `…/analysis/norm_sensitivity/` (finished today, 09:47) | `norm_sensitivity runs/harvest/harvest_norms_final <the four sensitivity experiments> --workers 8` | 2b5303e8 | yes |

**Import chain**

```
desc ──> msa ──> environments/{harvest, fruit_market, commons_harvest} ──> norm_analysis ──> norm_processing
  │       │                        │                                          └──> src/agent/modules/norms_module, src/antecedent
  │       │                        └──> src/inequality, src/harvest/norm_labels, society_analysis (legacy class only)
  │       └──> src/run_record, src/experiments, src/final_runs (which runs are expected)
  └──> legacy_analysis.read_original  (canonical code inside a legacy file)
aggregation_voting ──> desc, msa          norms_reproduction ──> msa          norm_sensitivity ──> msa, norm_analysis, environments
```

**Checks made (read only)**

- Every output listed in the `provenance.json` of `analysis_1`, `analysis_2`, both voting folders, `harvest_norms_final` and its
  `reproduction/` still has its recorded SHA-256. `analysis_2`'s inputs from `analysis_1` are also unchanged.
- `src/data_analysis` is identical at cf6fd122 and now, so the current code is the code that made `harvest_norms_final`.
- `analysis_1` and `analysis_2` were made from uncommitted code. Whether today's code reproduces them **isn't known yet**; the Phase 2
  baseline will show it. `docs/data_analysis.md` already says `analysis_1`'s norm results will differ.
- I re-ran the three paper scripts into a scratch folder. All their `.tex` files and `voting_results.csv` are identical. The two
  significance CSVs agree to 1e-15 (last digit), and the two ties CSVs have the same rows in a different order.
- `table_borda.tex` has no generator: its header says its points match `voting_results.csv`, but no script writes it.

## 2. Inventory

### 2.1 `src/data_analysis/` (8,688 lines)

| File | Lines | What it does | Class |
|---|---|---|---|
| `multiseed_analysis.py` | 2206 | Loading, run means, tests, choosing PriENE, calculations, plots, tables, summaries, provenance, CLI | **Canonical** |
| `descriptive_analysis.py` | 870 | `analysis_2` | **Canonical** |
| `aggregation_voting.py` | 519 | Borda, Condorcet, Copeland and Schulze votes | **Canonical** |
| `norm_analysis.py` | 696 | Norm metrics, emergence, content, outcomes | **Canonical** |
| `norm_processing.py` lines 1–102 | 102 | `merge_episode_norms`, `active_holding` | **Canonical** |
| `norm_processing.py:105` `NormProcessing` | 112 | Norm files of a single run, for `run.py graphs` | **Legacy** |
| `norms_reproduction.py` | 228 | Checks a norms experiment against `harvest_final` | **Canonical** |
| `norm_sensitivity.py` | 527 | Compares the sensitivity experiments | **Canonical** |
| `environments/__init__.py`, `fruit_market.py`, `commons_harvest.py` | 180 | Environment registry and norm definitions | **Canonical** |
| `environments/harvest.py` lines 1–380 | 380 | Harvest's metrics (the learning sweep uses them too) | **Canonical** |
| `environments/harvest.py` from 383 (`is_ignored`, `HARVEST_NORMS`, `NORM_PLOTS`, `DataAnalysis` at 405) | 143 | The original paper's per-run analysis | **Legacy** |
| `society_analysis.py` | 243 | Base class of `DataAnalysis`; episode ANOVA, Tukey, Cohen's d | **Legacy** |
| `legacy_analysis.py` | 547 | Earlier paper's procedure, "for comparison only" | **Legacy**, except `read_original` (459), which `desc` uses |
| `antecedent_selection.py` | 1154 | Chooses the norm antecedent; makes an input of `harvest_norms_final` | **Canonical** (upstream), except the next row |
| `antecedent_selection.py:960` `run_accuracy` (`--scoring accuracy`) and its helpers | about 200 | The superseded first selection | **Unclear**: kept on purpose so the first pilot selection can be reproduced |
| `antecedent_scoring.py` | 208 | Log-loss scoring for the above | **Canonical** (upstream) |
| `throw_rate_diagnostic.py` | 266 | One-off diagnostic of the pilot | **Unclear**: finished its job, but `docs/norms_analysis.md` cites it; no tests |
| `analysis_null_simulation.py` | 92 | False-positive rates of the tests | **Unclear**: makes no reference output, but `docs/data_analysis.md` quotes its 55–59% |
| `run_manifest.py` | 211 | Lists and exports an experiment's files | **Unclear**: a file tool rather than analysis; tested |

### 2.2 Elsewhere

| Where | What | Class |
|---|---|---|
| `…/latex/paper/make_paper_tables.py`, `make_paper_boxplots.py`, `make_voting_tables.py` | The paper's tables and figures | **Canonical**, but only in gitignored `runs/`: if deleted, they're gone |
| `run.py:9, 58–98, 280, 486, 696–712` | The `graphs` option, which runs `DataAnalysis` | **Legacy** |
| `src/sweep/` | The learning sweep's own metrics and reports | Not this pipeline: leave. It imports `msa.episode_metrics` |
| `src/sanction_calibration/{statistics,bootstrap}.py` | Calibration statistics | Not this pipeline: leave |
| `src/inequality.py`, `src/run_record.py`, `src/antecedent.py`, `src/convergence.py` | Shared helpers | Keep where they are |
| `runs/harvest/harvest_reward_trials/comparisons/throw05_forage07/compare.py` | Reward-trial comparison with its own copy of Gini and the metrics | **Legacy**, stored with its results: leave |
| `…/comparison_with_penalty10/compare.py` and `to_remove/hoarding_ablation/comparison/compare.py` | Two copies of one script, differing only in two paths | **Legacy**, and broken: both import `src/sweep/harvest_summary.py`, which no longer exists. Leave |
| `benchmarks/` | Speed benchmarks | Not analysis |

There are no notebooks. `archive_data/` holds data only.

### 2.3 Duplicates

| What | Copies | Keep |
|---|---|---|
| Provenance record, with its own `git()` | `msa:1521`, `norms_reproduction.py:193`, `norm_sensitivity.py:500`, `antecedent_selection.py:674` | one function; each caller keeps its fields |
| SHA-256 of a file | `msa:1513`, `antecedent_selection.py:433`, `src/freezing.py:27`, `src/sanction_calibration/artefact.py:77` | one for the analysis; leave the last two |
| Society colours | `msa:2116` `society_styles`, `norm_analysis.py:608` `_society_styles`, `throw_rate_diagnostic.py:34` | `msa`'s, with markers as an option |
| Holm correction | `msa:376`, `make_paper_tables.py` `holm` | `msa` |
| Borda, Condorcet, Copeland | `aggregation_voting.py:139–182`, `make_voting_tables.py` | `aggregation_voting` |
| Standard error of a difference | `msa:405` `run_level_contrasts`; `make_paper_tables.py` `common_se` works it back from a rounded-up p value | `msa`, if it matches to tolerance |
| Cohen's d | `msa:816`, `society_analysis.py:221`, `legacy_analysis.py:68` (zero variance gives NaN in one and 0 in another) | `msa` |
| Significance verdict and cross-tabulation | `msa:1915`, `msa:1976`; `legacy_analysis.py:212`, `:351` | `msa` |
| Collecting runs | `msa:253–325`, `desc:75–106`, `msa:869` `norm_runs`, `norm_sensitivity.py:291` `complete_runs` | one loader; each caller keeps its own columns |
| Box plot legend | `msa:1256`, `desc:292`, and inline in `msa:978` | one, with options |
| Axis tidying and line panels | `desc:268, 276`; `norm_analysis.py:620`; inline in `msa:2124` | one |
| Markdown tables | `msa:1504`, `src/sweep/engine/report.py:12` | `msa`'s; leave the sweep's |
| Safe ratio | `norm_processing.py:16`, `norm_analysis.py:72` | one |
| Norm counts per episode | `norm_analysis.py:94`, `norm_processing.py:144` (legacy) | the first |
| Per-episode metrics | `environments/harvest.py:157`, `environments/harvest.py:466–510` (legacy) | the first |
| Fruit Market and Commons Harvest modules | `environments/fruit_market.py`, `environments/commons_harvest.py`: near-identical | both, as short declarations over one shared function |

## 3. Other inconsistencies

**Structure**
- `msa` does every job in one file. `norm_analysis` imports it inside functions (611, 630, 667) because `msa` imports `norm_analysis`.
- `desc` and `aggregation_voting` read canonical data through `legacy_analysis`.
- `make_paper_boxplots.py` runs the first part of `make_paper_tables.py` with `exec`, and writes to a fixed `/tmp` folder.

**Naming**
- "First" and "second" analysis, `analysis_1`, `analysis_2`, "current", "original", "legacy" and "multiseed" describe history, not content.
- **M5 and M6 change meaning.** M5 is episode length in `msa`; agents alive or share of episodes still running in `desc`; mean days lived
  in the sweep. "All agents survive" is **M6 in the analysis and M5 in the paper tables**.
- `well-being`, `days_left` and `ag_wellbeing` are one quantity. `baseline` is `self-int.` in the paper. `day` and `step` are both used.
- `per_seed.csv`'s `mean` column holds a 10th percentile for the `agent_p10` calculation.
- The experiment argument is `experiment`, `experiment_folder` or `main`. Entry functions are `analyse` or `run`. Typo:
  `proccess_and_display_data`.

**Hard-coded**
- Environment: `desc` imports `environments.harvest` directly (30), so it can't run on anything else. `msa:1288` parses Harvest's condition names.
- Society lists: `msa:1173`, `desc:54–55`, `legacy_analysis.py:46`, `throw_rate_diagnostic.py:33`, `run.py:25–26`, `src/experiments.py:54`,
  `src/final_runs.py:71`, `src/run_interface/scenarios/base.py:7–8`, in several orders.
- Numbers: `0.05` is written out on 23 lines of `msa` (code and text). Text says "6 pairs", "16 comparisons" (`desc:546–547`), "28 pairs" and "5 × 500"
  whatever the data. The paper scripts fix `DF = 28`, the conditions and which aggregation is PriENE in each.
- Paths: `throw_rate_diagnostic.py:24` fixes the pilot's folder.

**Dead code**
- No caller in `src/`, only tests: `msa.to_long` (336), `msa.norms_by_seed` (885), `antecedent_selection.fidelity_reference` (373; a test
  oracle, so keep).
- No caller at all: `environments.norm_report_metrics` (107).
- `--no-mixed-model` (`msa:2190`) does nothing; it's kept so earlier commands still run.
- No unused imports were found in `src/data_analysis` by a small script of mine (no linter is installed).

**Output formats**
- LaTeX tables come in three styles (`msa`, `desc`, the paper scripts).
- The best society is green in `msa` (`#81c784`), grey in `desc` (`#ededed`) and blue in the paper. Resolution is 100, 110, 130, 180 or 200 dpi.
- `table_a`/`table_b` CSVs carry their note as a last data row.
- Some commands refuse to overwrite an existing folder (`norms_reproduction`, `norm_sensitivity`, `antecedent_selection`). `msa`, `desc` and
  `aggregation_voting` overwrite it.

## 4. Proposed structure

Each analysis keeps its current command, so the docs, frozen experiment files and recorded provenance stay correct. The shared work moves
out of those files.

```
src/data_analysis/
  multiseed_analysis.py      command: main analysis (analysis_1, harvest_norms_final)
  descriptive_analysis.py    command: analysis_2
  aggregation_voting.py      command: voting
  paper_outputs.py           command: the paper's tables and figures (new file, existing code)
  norms_reproduction.py      command: reproduction check
  norm_sensitivity.py        command: sensitivity comparison
  antecedent_selection.py, antecedent_scoring.py     commands upstream of the norm experiments
  analysis_null_simulation.py, run_manifest.py       unchanged
  environments/              metric definitions per environment: harvest, fruit_market, commons_harvest
  shared/
    loading.py               find experiments and runs, read reports, collect tables, read a finished analysis
    statistics.py            run means, intervals, Holm, contrasts, ANOVA, mixed models, Cohen's d
    selection.py             choosing PriENE, best society and ties
    calculations.py          the ways of computing the metrics, and comparing them
    norms.py                 norm metrics, emergence, content, outcomes
    plotting.py              colours, society order, legends, panels, saving
    tables.py                CSV, Markdown, HTML and LaTeX tables
    summaries.py             text of summary.md
    provenance.py            checksums, git state, versions
```

| Now | Goes to |
|---|---|
| `msa` 135–325, 869, 1003; `legacy_analysis.read_original`; the loader in `desc` | `shared/loading.py` |
| `msa` 328–475, 598–854 | `shared/statistics.py` |
| `msa` 479–592, 1144 | `shared/selection.py` |
| `msa` 1567–1724, 1900–1976, 2100 | `shared/calculations.py` |
| `msa` 892–978; `norm_analysis.py`; `norm_processing.py` 1–102 | `shared/norms.py`, with plots in `shared/plotting.py` |
| `msa` 1165–1418, 2116–2166; `desc` 255–445 | `shared/plotting.py` |
| `msa` 1022–1070, 1504; `desc` 524–595 | `shared/tables.py` |
| `msa` 1074–1140, 1422–1500, 1985–2097 | `shared/summaries.py` |
| `msa` 1513–1555 and the other three `provenance` functions | `shared/provenance.py` |
| The three paper scripts | copied to `paper_outputs.py`; the originals stay in the results |

**Environments.** An environment module declares its variables, metrics, direction of better, tables, condition labels and number of agents.
`desc`, voting and the paper tables take these from the experiment's environment. Fruit Market and Commons Harvest declare no main metrics
today, so for them these commands would stop with a clear message until you choose some (decision 8).

**Unchanged:** metric definitions, statistical results, file and column names in the outputs, the sweep, the calibration code, and everything in `runs/`.

**Proposed deletions**, each in its own commit, recoverable from the tag `pre-analysis-cleanup`:

| What | Also needs |
|---|---|
| `run.py graphs`, `DataAnalysis`, `society_analysis.py`, `NormProcessing` | Remove about 110 entries from `tests/reference_data/hashes.json` (the graphs step's files; no other hash changes), that step in `tests/reference_outputs.py`, `test_data_analysis_stats.py`, parts of `test_norm_processing.py` and `test_gini.py`, and the README lines |
| `legacy_analysis.py` (after moving `read_original`) | Remove `test_legacy_analysis.py`, the README lines, and note in the docs that it's in the tag |
| `antecedent_selection --scoring accuracy` | Remove its tests; the log-loss search, `--add-feature` and `--refit` stay |
| `throw_rate_diagnostic.py` | Note in `docs/norms_analysis.md` |
| `msa.to_long`, `msa.norms_by_seed`, `environments.norm_report_metrics` | Adjust two tests |

### Verification plan

- Baseline: run all the commands in section 1 from the tagged commit into a temporary folder, on the full data.
- After each stage, compare CSV and JSON values exactly, text files exactly, and plots by pixel. Provenance is compared without commit, time and paths.
- Run the test suite. Add tests for the moved paper-table code, which has none.
- Changing `src/` changes the commit that frozen experiments check. All the frozen Harvest experiments' runs are finished, so analysing them is unaffected.

## 5. Decisions needed

| # | Question | My recommendation |
|---|---|---|
| 1 | Treat `msa` and `analysis_1` as canonical too? | Yes; both references depend on them |
| 2 | Delete `run.py graphs` and its classes? | Yes |
| 3 | Delete `legacy_analysis.py`? It makes the comparison with the earlier paper, described as a supplement | Yes, **unless the paper's supplement will use it**; then keep it, with the two statistics functions it needs |
| 4 | Delete `--scoring accuracy`? | Yes |
| 5 | Delete `throw_rate_diagnostic.py`? | Yes |
| 6 | Keep `analysis_null_simulation.py`, `run_manifest.py` and the `--mixed` option? | Yes |
| 7 | Bring the paper scripts into `src/`, leaving the originals in the results? | Yes. `table_borda.tex` would gain a generator |
| 8 | Which main metrics should Fruit Market and Commons Harvest have? | Leave undefined for now; this is a scientific choice |
| 9 | Rename output folders (`analysis_1`, `analysis_2`) or M5/M6? | No; document them. Renaming breaks provenance and the comparison with the baseline |
| 10 | Unify plot colours and LaTeX styles? | No; it changes the figures. Share the code, keep each analysis's look |

No results or data files would be deleted or overwritten.

## 6. Flagged, not changed

I found no confirmed bug in the canonical analysis. Points to know about:

1. **Significance is corrected over different sets of pairs** for the same data: 28 in the box plots, 6 or 16 in the analysis's tables, 6 or
   10 in the paper's tables. Each is documented, but a pair can be significant in one place and not in another.
2. **The paper tables' standard error is indirect.** It's recovered from the smallest p value in `best_societies.csv`. The script says it
   checked this for health and M6 (largest relative difference 3e-15). Computing it directly would be safer; I'd change it only if the results match.
3. **The paper table captions fix PriENE's identity** ("optimist in Allotment, veto in Capabilities and Colours"). They would be wrong if
   the choice changed.
4. **The voting metrics differ from the current rule's:** M6 replaces M5. Both voting folders and the paper use M6. PriENE is the
   same by every method in each of the eight conditions. Over all conditions together, the current rule, the paper's votes and
   `analysis_voting/` give veto, but **`analysis_voting_berries_wellbeing/` (without days alive) gives optimist**. So that one choice
   depends on which metrics vote.
5. **`analysis_1`, `analysis_2` and the voting results were made from uncommitted code**, so no commit exactly identifies their source.

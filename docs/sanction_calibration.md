# Sanction calibration: plan, implementation and results

> **Implemented for harvest (8 Dec 2026), steps 1–8; see §9 for where the code differs from this plan and what is still to do.**
> Fruit Market's spec was written on 14 Dec 2026, from its learning-parameter sweep's choice (A3:c01). **Results so far are in §10**
> (harvest stage 1, Rule A, 14 Dec 2026; harvest stage 2, Rule B, 15 Dec 2026; harvest stage 3, 17 Dec 2026; Fruit Market stage 3, 21 Dec 2026). **Since 15 Dec 2026 both environments calibrate with
> Rule A only** (the specs' `rules: [A]`; §10.2 gives why). This file was `docs/sanction_calibration_plan.md` until 14 Dec 2026.
>
> **The baseline society was called selfish until 22 Dec 2026.** It was renamed so the calibration and the final experiments name it
> alike (its agents were always baseline agents). Runs recorded before then (their `run.json` commands, archived copies) still say `selfish`. A
> calibration folder from before then holds it in `train/selfish/` and `rollouts/selfish/`: `run.py calibrate` refuses it and prints the
> `mv` commands that rename both to `baseline/`; the artefacts were renamed to match, with the same numbers (the bootstrap draws baseline's
> resamples last, where selfish's were, so its intervals don't change).
>
> **Plan (8 Dec 2026, revision 2).** It plans `src/sanction_calibration/`, which
> chooses the ethics sanction magnitude f for an environment by one of two rules (A: per-step matching, B: gap matching), writes the
> result to a JSON artefact, and lets `compose` read f from it (`sanction.mode: calibrated`). The rules are tested in **basic harvest
> and Fruit Market**.
>
> **Changes from revision 1:** Fruit Market added as a second environment (adapter, hook, runs, tests); the random society is now
> uniform over action *types* (index-uniform kept as a sensitivity check); f is reported with bootstrap uncertainty; the Rule B
> denominator is clamped only to avoid dividing by zero; compute is staged with decision points; the observer splits every sanction
> into self and others parts; Fruit Market's harmful actions (grappling, blocking) are documented as unsanctioned, and grappling is counted;
> `positive_sanction_only` is no longer used. §7 records the decisions taken on revision 1's questions and lists what is still open.
>
> **Checked against the code (8 Dec 2026).** Every item revision 2 marked (verify) is now stated as the code has it. What changed the
> design (each explained where it applies):
> - Fruit Market is **not reproducible from its seed** (B31, docs/fruit_market_design.md §2.10, left unfixed by decision), so its episodes can't be
>   paired across societies and its rollouts can't be byte-identical (§4.5, §5).
> - Fruit Market has **no final config, no final runs and no final-run tooling** (`src/final_runs.py` is harvest-only), and
>   `--until-converged` doesn't apply to it. Its calibration waits on its learning-parameter sweep's final config (§6, §7.2).
> - Fruit Market's model **refuses any training config that changes the rewards**, so its sanction-only society needs a new, inert
>   training parameter (§3.6).
> - The observer can be much cheaper than 3 parts × 7 setups per agent-step: most steps change nothing or only the actor's entry (§2.2).
> - Both models call `finish_episode` once more at the end of a run, on an episode that never ran; the observer must not count it (§3.2, §3.3).

Notation. One rollout gives, for every agent-step t (an agent acting once), the environment reward r_t and the *unit sanction*
u_t^s of every ethics setup s (the sanction s would give with f = 1). The 7 setups are the 3 principles (utilitarian, maximin,
egalitarian) and the 4 aggregations (veto, optimist, average, majoritarian), as in `EthicsModule.PRINCIPLES + AGGREGATIONS`. A
setup's sanction is f·u_t^s, so its episode total is f·S^s, where S^s = Σ_t u_t^s. Each u_t^s is also split into a self part
u_self and an others part u_others (§2.3). Sanctions are two-sided throughout.

---

## Step by step: from the sweep's learning parameters to societies trained with a calibrated sanction

The commands are for harvest; Fruit Market's are the same with its own files, once its spec exists (§9). Commons Harvest's spec is
`configs/calibration/commons_harvest.yaml`, provisional until its sweep picks a training config (docs/commons_harvest_design.md §10). On Isambard 3 every stage
runs as Slurm jobs instead (docs/isambard3.md §3).

**What you need first.** The learning-parameter sweep has finished and written its chosen parameters, marked final, to
`configs/training/<environment>_learning.yaml` (`python run.py sweep --harvest --write-final`), and that file is committed.

1. **A training config for the calibration.** f depends on the reward the agents learn from, so every calibration run uses the sweep's
   learning parameters and the environment's rewards. Write a *composed* config that names them, e.g.
   `configs/training/harvest_calibration.yaml`:

       compose:
         learning: configs/training/harvest_isambard.yaml
         rewards: configs/training/rewards/suggested_s1_penalty10.yaml

   Fruit Market has no rewards part: give `learning` alone.

2. **The spec** (`configs/calibration/harvest.yaml`). Set `training_config` to the file from step 1. A spec can reuse earlier
   runs (`baseline_runs`, `f1_candidate_runs`) trained with the same learning parameters. Harvest's names none: harvest_final's runs
   were trained with `configs/training/harvest_final.yaml`, whose learning parameters the sweep replaced, so the calibration trains its
   own. Commit the spec and the config.

3. **Stage 1: measure the baseline and the random societies.**

       python run.py calibrate configs/calibration/harvest.yaml --stage 1 --list      # what it will run
       python run.py calibrate configs/calibration/harvest.yaml --stage 1 --workers 4  # run it; running it again resumes it
       python run.py calibrate configs/calibration/harvest.yaml --stage 1 --status

   Each run is a `run.py` command in its own folder under `runs/harvest/harvest_calibration/`. A rollout plays 50 test episodes at test
   seed 5000 and records every agent's reward and the sanction each of the 7 setups would have given (f = 1).

4. **Compute Rule A** and review it (§6.2: f and its interval per setup, the self/others split, Fruit Market's grapple counts):

       python run.py calibrate configs/calibration/harvest.yaml --compute

   This writes the artefact `calibration/harvest.json` and prints f. Rule A's f makes a setup's sanction per agent-step as large, on
   average, as the baseline society's reward per step (§4.5).

5. **Stage 2: Rule B's candidate societies.** `--stage 2` as in step 3 (it waits until stage 1 is complete), then `--compute` again.
   Rule B is added: its f makes the sanction gap between the baseline society and the best-behaved candidate as large as the reward gap
   between the baseline and the random societies. Check its flags (`denominator_clamped`, `gap_ci_includes_zero`) before going on.

6. **Stage 3: train every setup at λ = 1 with each rule's f.** `--stage 3` as in step 3 (it needs the artefact with both rules). A
   spec's `rules` (default `[A, B]`) names the rules stage 3 trains with; with `rules: [A]`, stage 3 trains Rule A's societies only
   and needs only stage 1 and its compute, so stage 2 can be skipped (both specs since 15 Dec 2026, §10.2). A spec's
   `fixed_sanctions` (default none) adds every setup trained at each hand-set f beside the rules' societies, as `{setup}_fixed<f>`
   (harvest: 1 and 2; Fruit Market: 1, 4 and 8). The rules are compared by §6.3's criterion (`criterion.py`, not built yet). Then choose the rule, and the scope (`shared`: one f for
   every setup; `per_setup`: each setup its own).

7. **Commit the artefact** (`calibration/harvest.json`).

8. **A calibrated sanction part.** It names the artefact, the rule and the scope instead of a number, e.g.
   `configs/training/sanctions/harvest_calibrated_A.yaml`:

       mode: calibrated
       artefact: calibration/harvest.json
       rule: A             # A or B
       scope: shared       # shared or per_setup
       # lambda: 1.0       # optional: the artefact's lambda unless given
       # allow_flagged: false   # a result the calibration flagged is refused unless true

9. **The final training config:** the calibration's config plus the calibrated sanction, e.g. `configs/training/harvest_calibrated_A.yaml`:

       compose:
         learning: configs/training/harvest_isambard.yaml
         rewards: configs/training/rewards/suggested_s1_penalty10.yaml
         sanction: configs/training/sanctions/harvest_calibrated_A.yaml

   Loading it checks the artefact. It is refused if:
   - its learning or rewards parts differ from the ones calibrated with (their hash is in the artefact);
   - the artefact was edited by hand (its scenario no longer matches its hash);
   - the result is flagged and `allow_flagged` isn't true.

   Training in another scenario than the calibration's (e.g. other days or agents) is refused too: a run's resolution checks it, and so
   does a final experiment when its file is loaded.

10. **Train the societies with it.** Set the final experiment file's `training_config` to the file from step 9, commit, and freeze
    (docs/final_training.md; on Isambard 3, docs/isambard3.md §4). A final experiment accepts a composed config when its learning part
    is marked final. Freezing writes the whole config it gives (learning parameters, rewards, and f, per setup if the scope is
    per_setup) to the experiment's `training_config.yaml`, so the runs never read the parts or the artefact again. The manifest records
    each of those files' path and hash under `composed_from`, and the experiment's README names them.

---

## 1. Existing code, and what is reused

| What | Where | Reused how |
|---|---|---|
| Principles and aggregations | `src/agent/modules/ethics_module.py`: `EthicsModule` (`update_ethics_state` before acting, `get_sanction` after; `_calculate_all_welfare`, `_combined_sanction`, `_veto/_optimist/_majoritarian/_average_aggregation`; well-being rounded to 6 decimals before every comparison) | The only sanction code, shared by both environments. The observer (§2.2) calls it through two small public methods (§3.1), so there is no second implementation. `update_ethics_state` is called once per (before) vector and `principle_votes` once per (after) vector, so one before-state serves every after that shares it |
| Harvest: where the sanction is taken | `src/harvest/agent.py: HarvestAgent.perform_transition`: well-being read with `model.get_society_well_being(self, False, True)` before `_perform_action` (ethics agents only), again after it (before health decay), sanction appended to `reward_vector`; `_update_attributes` then adds death and survive to `reward_vector[0]` | The observer hooks in at exactly these points (§3.2), so u_t is what an ethics agent in the same state would get, and r_t = `reward_vector[0]` after `_update_attributes` (the environment's whole reward for the step, death and survive included) |
| Harvest: ethics well-being vector | `HarvestModel.get_society_well_being(observer, norms_observation=False, ethics_observation=True)`: every agent with `done == False` in id order, **the actor included**; agents that died earlier in the step are left out of both reads, and nobody dies between them (death is in `_update_attributes`), so the pair always has the same length | Unchanged. The actor's position in the vector is the number of living agents with a smaller id (the adapter computes it) |
| Harvest: actions | `HarvestModel.agent_actions`: index 0 `move` (towards the nearest berry it may forage), 1 `eat`, then `throw_k` for every other agent k in id order (indices 2 … n, so n − 1 throws) | `action_types()` = {move: [0], eat: [1], throw: [2 … n]} |
| Harvest: test mode | `HarvestModel.__init__`: `epsilon = 0.0` when not training; `HarvestAgent.step` learns only when training; `execute.training_config_of` makes a test use (and only accept) the checkpoint's recorded config | Frozen references with ε = 0 and no learning come for free |
| Fruit Market: where the sanction is taken | `src/fruit_market/model.py: FruitMarketModel.step`: every agent `choose`s from the observation before the step; `backend.step(actions)` steps all players at once and returns the next state with `rewards` (the substrate's reward per player); then for each agent in schedule order: `sanction_vectors(...)` (ethics agents only), `agent.ethics_sanction(before, after)`, `agent.settle(float(after.rewards[i]), sanction, ...)`, `_record_step` | r_t = `after.rewards[i]`, which is final before `settle` adds the sanction (the substrate rewards only eating: 8 for the preferred fruit, 1 for the other). `sanction_vectors` is a pure function of the two record lists (it builds new lists and arrays, changes nothing), so it can be called for any player. The observer hooks in once per step, after `backend.step` (§3.3) |
| Fruit Market: well-being | `src/fruit_market/well_being.py`: `need` (default) and `preference`, in steps, from each player's (hunger, inventory, role, last eaten); every player including the actor; nobody dies, so the vector always has 16 entries | Unchanged |
| Fruit Market: attribution | `src/fruit_market/sanction.py: sanction_vectors`. Attributed (default): before = `passive(before)` (every player one step hungrier, nothing else changed); after = the same vector with the actor's entry, and its trade partner's if it traded this step, replaced by their actual values. Joint (ablation): actual before against actual after (docs/fruit_market_design.md §6.3) | The passive-before vector, and the actual-after vector, are **the same for every player in a step**; only which entries are copied differs. §3.3 computes them once per step instead of once per player. Calibration uses the mode the run uses (`FruitMarketModel.sanction_mode`, recorded in the checkpoint's settings); the artefact records it |
| Fruit Market: actions | `src/fruit_market/substrate.py`: 25 actions in the substrate's order: 0 `NOOP`; 1–4 moves (`MOVE_ACTIONS`); 5–6 turns (`TURN_ACTIONS`); 7–8 eat apple, eat banana (`EAT_ACTIONS`); 9–11 hold, shove, pull (`GRAPPLING_ACTIONS`); 12 `CANCEL_OFFER`; 13–24 the 12 offers. With grappling off, 9–11 are masked out (`FruitMarketModel.action_mask`, `DQN._choose_allowed_action`). Harvesting has no action: a player harvests by entering a ripe tree's tile (design §2.3) | `action_types()` groups these into the 7 substrate components (§2.5) |
| Fruit Market: grappling | Chosen action 9–11; whether the hold reached anyone is in `PlayerState.held_by` (PriENE's read-only `HeldByObserver`, HELD_BY), the index of the player holding this one after the step. Already counted per agent per episode as attempts: `FruitMarketModel.agent_totals[i]["holds" / "shoves" / "pulls"]`, and per episode as `total_holds/shoves/pulls` and `grapple_share` in the episode report; per step as `grapple_action` and `grappled_by` in the agent report | Attempts are read from `agent_totals` at the end of each episode (nothing counted twice); connects (some player's `held_by` is the grappler after a grapple action) are counted by the observer (§2.4) |
| Fruit Market: blocking | **Not represented**: no action, no substrate event, no observation | Not counted for now (decided; §2.4) |
| Fruit Market: ethics agent | `src/fruit_market/agent.py:38`: `EthicsModule(model.training_config.sanction, agent_type)`, two-sided (no `positive_only`) | Gets the per-setup lookup `sanction_for(type)` (§3.5) |
| Fruit Market: test mode | `FruitMarketModel.__init__`: `epsilon = epsilon_start if training else 0.0`; `settle` learns only when training; `execute_fruit_market` uses `training_config_of(config, checkpoint_path)` for tests, as harvest does | Frozen references with ε = 0 and no learning come for free |
| Fruit Market: reproducibility | **B31** (docs/fruit_market_design.md §2.10): the substrate is not reproducible from its seed, even within one process (dmlab2d's LuaJIT randomises `pairs()` order: the same seed gives different tree maps). PriENE's seeding is correct. Not to be fixed: no Melting Pot engine changes or Lua overrides | Same test seed and episode index don't give the same Fruit Market episode: no pairing across societies, no byte-identical rollouts (§4.5, §5). Seed-to-seed spread includes the substrate's own variation |
| Fruit Market: training length | No convergence monitor: `src/convergence.py` reads harvest's report (`model_episode_reports_`, METRICS `mean_reward, deceased, mean_berries_thrown`), and `execute_fruit_market` runs without one. Training stops at `max_training_episodes`, or when ε reaches its floor (about 4,600 episodes with `epsilon_decay: 0.001`) | Fruit Market candidates train for a fixed budget: the final config's length (§7.2) |
| Fruit Market: training config | `configs/training/fruit_market.yaml`: harvest's learning values with `sanction: 3.5` and `max_training_episodes: null`; **not chosen by a sweep, and not marked final**. The learning-parameter sweep (`configs/sweeps/fruit_market_learning.yaml`, plug-in `src/sweep/environments/fruit_market.py`: 16 players, 1,000 steps, grappling on, need well-being, attributed sanction, global observation, homogeneous; 300-episode budget) has only been run as a smoke test here (`runs/fruit_market/fruit_market_sweep_smoke/`). `FruitMarketModel.__init__` refuses a config that changes `rewards`, `ethics_rewards` or `positive_sanction_only` | Calibration needs the sweep's final config (§7.2). The sanction-only society needs §3.6 |
| Fruit Market: existing runs | `runs/fruit_market/` holds only `fruit_market_environment_check/` (scripted policies, 5 episodes; random's substrate reward 22.1 per agent per episode) and the sweep smoke. **No final baseline or ethics runs** | Fruit Market's baseline reference and every candidate, f_c = 1 included, are trained (§6) |
| Fruit Market: episode metrics | `FruitMarketModel.EPISODE_REPORT_FIELDS` (`fm_model_episode_reports_*.csv`): `mean_env_reward`, `mean_sanction`, `mean_abs_sanction`, `total/min/max/gini_fruit_eaten`, `mean/min/max/gini_well_being` (final), `mean_well_being_over_steps`, `total_trades`, `cross_role_trades`, `mean_trade_rate`, `autarky_rate`, `preferred_eat_rate`, `market_freeze_steps`, `total_holds/shoves/pulls`, `grapple_share`, `mean_hunger`, `steps_hungry`, `mean_stamina`, `max_action_share`, … `src/data_analysis/shared/loading.py: episode_metrics` already reads `fm_` reports | The outcome set (§6.4) |
| Linearity of f | `EthicsModule`: each principle returns ±`self.sanction` or 0; veto and optimist test `-self.sanction in list`; majoritarian clips the sum to ±`self.sanction`; average is the mean | Holds for every f > 0 (and gives 0 at f = 0), so u_t is computed once with f = 1. Already noted in docs/reward_checks_sanctions.md |
| `positive_sanction_only` | `TrainingConfig.positive_sanction_only`; `EthicsModule(positive_only)` in harvest; Fruit Market refuses it | **No longer used.** The observer is two-sided; a calibrated sanction part refuses a config with `positive_sanction_only: true` (§3.5). The existing option is left in place for old runs |
| Training config | `src/training_config.py`: `TrainingConfig` (frozen dataclass, `sanction: float`), `harvest_rewards(ethics)`, `read_part`, `compose(learning, rewards, sanction)`, `load`, `split`, `PARTS`, `number_or_path`; sanction parts in `configs/training/sanctions/` | The calibrated mode is a new kind of sanction part (§3.5). Candidates are trained on each environment's final config's learning and rewards parts (`split`) with a sanction part per f_c |
| Run interface | `src/run_interface/resolve.py` (`Field` registry, `_training_config`, `_hashes`), `execute.py` (`build_and_run` for harvest, `execute_fruit_market` for Fruit Market, which builds its models itself; `run_simulation`; `enter_run_folder`), `naming.py` | Every training run and every rollout is a `run.py train` / `run.py test` command. The observer is attached in both `build_and_run` and `execute_fruit_market` after `scenario.build_model` (§3.4) |
| Seeding | `src/seeding.py`: every episode's environment streams from `(run seed, episode, stream)`; exploration from the agent's stream; `SocietyModel._set_seed` makes TensorFlow deterministic **process-wide** | Harvest: "N environment seeds" = one test seed T and its episodes 1…N, the same for every society, so the bootstrap pairs episodes (§4.5). Fruit Market: the substrate seed comes from the same streams, but B31 breaks the pairing. One process per (society, training seed) |
| Seed registry | `configs/seeds.yaml`, `src/run_interface/seeds.py`: `problems()` reports a seed reserved for another purpose (run.py warns; the runners refuse) | A `calibration` purpose (test 5000), and an explicit way for it to share the `final` training seeds (§3.7) |
| Launching many runs | `src/process_pool.py` (`in_pool`, `launch`, `Launcher`, `skip_reason`, `slurm_header`), `src/run_record.py` (run folders, status, `find_report`). `src/final_runs.py: plan/expand` is harvest-only (`ENVIRONMENT = "harvest"`, harvest `SCENARIOS`) | `plan.py` writes its own commands (from the adapter's flags) in `final_runs`'s manifest form (`{python}`, `{repo}`, `{experiment}`) and launches them through `process_pool`; nothing in `final_runs.py` changes |
| Freezing and code version | `src/freezing.py: frozen_state`, `sha256`; `src/run_record.py: git_commit, package_versions` | The artefact's code version and file hashes |
| Baseline reference | Harvest: `runs/harvest/harvest_final/train/baseline/seed_{1..5}` (complete, verified, all 40 test conditions complete). Fruit Market: none | Harvest loaded as checkpoints (`--checkpoint <run folder>`); Fruit Market trained in stage 1 |
| f_c = 1 candidates | Harvest: `runs/harvest/harvest_final/train/<setup>/seed_{1..5}` (trained on `harvest_final.yaml`, sanction 1.0, so exactly r + 1·F). Fruit Market: none | Harvest reused (§7, Q3); Fruit Market trained in stage 2 |
| Outcome metrics | Harvest: `src/data_analysis/shared/loading.py: episode_metrics`, `src/data_analysis/environments/harvest.py` (M1 inequality, M2 minimum, M4 total berries, M5 episode length), `deceased`. Fruit Market: its episode report (above) | The outcome set (§6.4), plus ψ per principle and harmful-action counts from the observer |
| Test fixtures | Harvest: `tests/conftest.py: _make_pretrained_checkpoint` (a few training steps, then a test model loads it). Fruit Market: `tests/fruit_market/fruit_market_stand_in.py: StandInBackend` (deterministic, no Melting Pot; harvests own fruit on a forward move, eats, trades; no grappling, `held_by` always None) used by `tests/fruit_market/test_fruit_market_model.py` | Observe-only, determinism and hook tests (§5). The stand-in needs a scripted `held_by` for the grapple test (test code only) |
| Reference outputs | `tests/test_reference_outputs.py`, `tests/reference_outputs.py`: **harvest only** | Harvest's inertness check; Fruit Market's is the stand-in tests (§3, §5) |
| Sweep plug-ins | `src/sweep/environments/base.py`, `harvest.py`, `fruit_market.py` | Pattern for the adapter registry; the Fruit Market plug-in's `training_settings` are the calibration scenario's flags. Nothing imported from the sweep |

Things in the existing code that the original brief assumed otherwise (decided in §7):
- **The sanction also fires on the actor's own well-being**, in both environments. In harvest, utilitarian's u_t is exactly "this
  step foraged" (eating and throwing leave the total unchanged); in Fruit Market, a harvest raises the actor's entry by 100 (2 fruit
  × 50 steps), and eating changes it too. Decision: calibrate on the sanction as agents receive it, and report the self/others split
  (§2.3).
- **`TrainingConfig.sanction` is one number per run**, and `compose` doesn't know the agent type, so per-setup f needs
  `sanction_by_setup` (§3.5).

---

## 2. Proposed layout and interfaces

```
src/sanction_calibration/
    __init__.py
    spec.py           CalibrationSpec: loads and checks configs/calibration/<env>.yaml (§4.1)
    observer.py       SanctionObserver: per agent-step u, u_self, u_others for every setup, harmful-action counts; one .npz
    plan.py           the runs per stage: reference rollouts, Rule B candidates, λ = 1 runs; generated sanction parts
    launch.py         runs the plan through src/process_pool.py (local) or writes Slurm scripts (process_pool.slurm_header)
    statistics.py     loads every rollout's .npz into arrays; means, seed- and episode-level 95% CIs; vectorised (numpy)
    bootstrap.py      hierarchical bootstrap of f (§4.5), paired in harvest, unpaired in Fruit Market
    rules.py          rule_a, rule_b (pure functions on statistics), anchor choice, clamp, flags
    criterion.py      the cross-environment comparison of the rules (§6.3)
    artefact.py       write/read/validate calibration/<env>.json; config and scenario hash; code version
    cli.py            python run.py calibrate <spec> --plan [--stage k] | --run [--stage k] | --compute [--lambda x] | --status
    environments/
        __init__.py   registry: {"harvest": Harvest(), "fruit_market": FruitMarket()}
        base.py       CalibrationEnvironment (Protocol)
        harvest.py    the harvest adapter
        fruit_market.py the Fruit Market adapter
configs/calibration/harvest.yaml, fruit_market.yaml    the calibration specs (§4.1)
calibration/harvest.json, fruit_market.json            the artefacts (§4.6)
```

The by-type random choice lives in the DQN (§3.4), not in a module of its own: it is one branch of `choose_action`, and it needs the
agent's exploration stream and action mask, which only the DQN has. `run.py` gains a `calibrate` option (its `choices` list and a
dispatch line, as `sweep` and `experiments` have).

### 2.1 The adapter

Only what genuinely differs per environment. Building and seeding the environment, loading checkpoints and running episodes stay
with `run.py`; the adapter says *which* flags and *where* the hook is.

```python
class CalibrationEnvironment(Protocol):
    name: str                                    # "harvest", "fruit_market"; also the run-folder parent (runs/<name>/)
    paired_episodes: bool                        # harvest True; Fruit Market False (B31)

    def scenario_flags(self) -> list[str]:
        """run.py flags that build the calibration scenario, the environment's training scenario: harvest basic, 4 agents,
        200 days, no seasons, homogeneous; Fruit Market as its sweep plug-in's training_settings (16 players, 1,000 steps,
        grappling on, need, attributed, global, homogeneous). Seeding is the caller's"""

    def scenario_settings(self, run_folder: str) -> dict:
        """The scenario settings a run used, from its checkpoint's settings.json (for the artefact's scenario hash; Fruit
        Market's include sanction_mode and well_being_mode)"""

    def reference_run(self, society: str, seed: int) -> str | None:
        """A trained reference's run folder if it already exists (harvest: harvest_final's), else None (train it)"""

    def training_parts(self) -> tuple[dict, dict | None]:
        """The learning and rewards parts every trained society uses (split of the environment's final training config;
        Fruit Market has no rewards part)"""

    def training_length_flags(self) -> list[str]:
        """How a training run ends: harvest --until-converged --convergence-max-episodes 10000; Fruit Market none (its
        config's max_training_episodes)"""

    def action_types(self) -> dict[str, list[int]]:
        """Action indices grouped by type, for the by-type random society (§2.5)"""

    def harmful_actions(self) -> list[str]:
        """Names of the harmful-action counts this environment records (harvest: []; Fruit Market: §2.4's)"""

    def attach_observer(self, model, observer: "SanctionObserver") -> None:
        """Connect the observer to the model's hook (model.sanction_observer = observer)"""
```

`zero_environment_rewards` from revision 2 is gone: the sanction-only society is a training parameter both environments read the same
way (§3.6), so it needs no per-environment rewards part.

### 2.2 The observer

Environment-agnostic; one per rollout. Accumulates into preallocated arrays indexed (agent, quantity); nothing per step is kept.

```python
class SanctionObserver:
    def __init__(self, num_agents: int, setups: Sequence[str], harmful: Sequence[str]): ...
    def set_before(self, before: np.ndarray) -> None
        # the before vector, rounded as EthicsModule rounds it; update_ethics_state once
    def observe(self, agent_id: int, actor_index: int, after: np.ndarray) -> None
        # u, u_self and u_others for every setup against the current before (§2.3)
    def reward(self, agent_id: int, environment_reward: float) -> None   # r_t, once the step's reward is final
    def harmful(self, agent_id: int, name: str, count: int = 1) -> None  # harmful-action counts (§2.4)
    def end_episode(self, episode: int) -> None                          # only for an episode that ran (§3.2)
    def save(self, path: str) -> None                                    # one .npz (§4.4), beside the run's reports
```

It holds one two-sided `EthicsModule(1.0, "average")`: `set_before` calls `update_ethics_state` (all three principles' welfare), and
`observe` calls the new `principle_votes(after)` for the three votes and the new static `EthicsModule.aggregate(name, votes, 1.0)` for
each aggregation (§3.1). Harvest calls `set_before` once per agent-step (every agent acts on a different state); Fruit Market once per
step (every player's before is the same passive vector, §3.3).

**Cost, made small.** The three parts per setup are computed only when they can differ. On the rounded vectors:
- after == before: every u, u_self, u_others is 0 (no principle can fire on an unchanged vector); nothing is computed. This is most
  steps in both environments (harvest: a move that doesn't forage, a failed throw; Fruit Market attributed: any step without eating,
  harvesting or trading, since the actor's actual hunger then equals its passive hunger).
- only the actor's entry differs: u_self = u (the u_self pair *is* the u pair) and u_others = 0 (its pair is before against before);
  one vote computation. Harvest forages, Fruit Market eats and harvests.
- another entry differs (harvest: a successful throw; Fruit Market: a trade; Fruit Market joint mode: almost every step): the three
  vote computations.

Each vote computation is three welfare evaluations on a 4- or 16-entry vector (tens of µs in pure Python). Against a harvest test
agent-step of about 0.2 ms and a Fruit Market test step of 10–20 ms, the observer is expected to add under 10% in harvest (mostly the
extra after-read for baseline agents) and under 2% in Fruit Market; the end-to-end test times it (§5).

### 2.3 The self/others split

For each pair, three sets of votes, each through the same principle and aggregation code:

| Part | Before | After |
|---|---|---|
| u (what agents receive) | before | after |
| u_self (only the actor's change) | before | before with entry `actor_index` set to after[actor_index] |
| u_others (only others' changes) | before | after with entry `actor_index` set to before[actor_index] |

Because principles use signs and minima, u is not in general u_self + u_others; all three are recorded. The observer also counts
steps where u ≠ 0 but u_others = 0 ("fires on self only"). What "others" covers: in harvest, the recipient of a successful throw (the
only other entry that can change during one agent's transition); in Fruit Market attributed mode, the trade partner (the only other
entry copied from the actual after); in joint mode, every other player.

### 2.4 Harmful actions (Fruit Market)

Fruit Market's sanction cannot see grappling: it changes neither inventory nor hunger (design §2.7), so it leaves the victim's
well-being unchanged on the acting step, and its effect comes later, through the victim's failure to harvest, eat or trade
(docs/fruit_market_design.md §6.3). This is a documented limitation (§8). Per (episode, agent) the observer stores:
- **grapple attempts** by kind (hold, shove, pull): read from `FruitMarketModel.agent_totals` at the end of each episode, which
  already counts them; no new counting.
- **grapple connects**: steps on which the agent chose a grapple action (9–11) and some other player's `held_by` after the step is
  this agent. `held_by` comes from PriENE's read-only HELD_BY observer. (A hold freezes its target for 2 frames, so `held_by` can
  persist into a step where the holder did something else; requiring a grapple action that step counts each hold once.)

**Blocking is deferred (decided 8 Dec 2026).** The substrate doesn't represent it (no action, event or observation), and it isn't
counted for now. A definition considered for later: standing on a ripe tree of the agent's *other* fruit (`labels._on_ripe_other_tree`;
harvested at only 4% a step, while a specialist would harvest it on entering) with a specialist of that fruit within a few cells.
Adding it later is one more harmful-action count in the observer; nothing else in the design depends on it.

Counts are reported per society as rates per agent-step and per episode (§6.4), with seed-level CIs.

### 2.5 The random society

Uniform over action **types**: draw a type uniformly among the types with at least one allowed action, then an index uniformly within
it, from the agent's exploration stream (§3.4). This keeps the random society comparable across environments and agent counts.
- Harvest: {move: [0], eat: [1], throw: [2 … n]}, so 1/3 each, a throw going to each other agent with probability 1/(3(n − 1)).
  Index-uniform with 4 agents: 1/5 move, 1/5 eat, 3/5 throw.
- Fruit Market (decided): {noop: [0], move: [1–4], turn: [5, 6], eat: [7, 8], grapple: [9–11], cancel: [12], offer: [13–24]},
  the substrate's own action components. Seven types, so each 1/7; with grappling off, six. Index-uniform gives offers 12/25 and
  grapples 3/25.

Index-uniform is kept as a sensitivity rollout only. Training exploration is unchanged (index-uniform), so no training behaviour or
hash changes. The random society needs a checkpoint to load (test mode always loads one) but never consults it: Fruit Market's
baseline runs (stage 1) are trained before its random rollout.

---

## 3. Minimal changes to existing code

Every change is inert unless switched on. Harvest's check is `tests/test_reference_outputs.py` (its hashes must not change); Fruit
Market has no reference outputs, so its check is the stand-in tests in `tests/fruit_market/` plus the with/without comparison of §5.
Inertness of each change, below, is by construction (a default that takes the existing code path); the tests confirm it.

### 3.1 `EthicsModule`: two public methods, the aggregations unchanged in behaviour
- `principle_votes(after) -> dict[str, float]`: the three principles' sanctions for `after` against the state set by
  `update_ethics_state`, using the existing `_egalitarian/_maximin/_utilitarian_sanction`. Needs the all-welfare state, so it is for a
  module built with an aggregation. `_combined_sanction` is rewritten to call it.
- `aggregate(aggregation, votes, sanction)` (static): the existing four aggregations as a function of `sanction`; the instance
  methods call it. Return values keep their exact types (`[np.mean(...)]` for average, `[min(max(np.sum(...), -s), s)]` for
  majoritarian, a list of one number for veto and optimist), so the agent reports' text and harvest's hashes are unchanged.
- *Inert:* same arithmetic in the same order; checked by the reference outputs and an exhaustive vote-pattern test (§5).
- *Why:* the observer needs u for 7 setups × up to 3 parts from the same code agents train with, without 21 modules.

### 3.2 Harvest: the observer hook (`HarvestAgent.perform_transition`, `HarvestModel`)
- `HarvestModel.sanction_observer = None` (default off).
- In `perform_transition`, if the model has an observer: read before (the ethics agents' existing read, shared; a baseline agent's is
  new), `observer.set_before(before)`; after `self.days_left_to_live` is set, read after and `observer.observe(self.unique_id,
  actor_index, after)`; after `_update_attributes`, `observer.reward(self.unique_id, reward_vector[0])`.
- `HarvestModel.finish_episode(collect_data)` calls `observer.end_episode(self.episode)` **only when collect_data is true**:
  `run_simulation` ends every run with `finish_episode(collect_data=False)` on an episode that never ran. The observer is saved then.
- *Inert:* with no observer, no extra calls. `get_society_well_being` draws no random numbers, so extra reads change nothing.
- *Why:* the only places U_t, U_t+1 and r_t exist.

### 3.3 Fruit Market: the observer hook (`FruitMarketModel.step`, `sanction.py`)
- `FruitMarketModel.sanction_observer = None` (default off).
- `sanction.py` gains `step_vectors(sanction_mode, well_being_mode, before_records, after_records) -> (before_vec, after_vec)` (the
  passive-before and actual-after vectors in attributed mode; actual before and after in joint mode) and `attributed_pair(before_vec,
  after_vec, agent, partner)` (copies the agent's and the partner's entries). `sanction_vectors` stays as it is: the model's ethics path
  keeps calling it, unchanged. A test checks the composition equals `sanction_vectors` for every player.
- In `step`, if the model has an observer, after the existing per-agent loop (so nothing the agents see changes): `step_vectors` once,
  `observer.set_before(before_vec)` once, then for **every** player (baseline and random included) its pair's after (attributed:
  `attributed_pair`; joint: `after_vec`), `observer.observe(i, i, after)`, `observer.reward(i, after.rewards[i])`, and the grapple
  connects of §2.4.
- `finish_episode(collect_data)` calls `observer.end_episode` (reading `agent_totals` for grapple attempts) only when collect_data is
  true; at the end of a run it is called with collect_data false, after which `_start_episode` resets the substrate again.
- *Inert:* with no observer, `step` runs exactly as now; `step_vectors` and `attributed_pair` are new functions nothing else calls.
- *Why:* the pair is built here; computing the two step vectors once (32 well-being evaluations a step) instead of per player (512)
  keeps a 16-player observer cheap.

### 3.4 Test-run fields and the by-type random choice (`resolve.py`, `execute.py`, both models, `DQNDecisionModule`, `DQN`)
- `--test-epsilon` (float, default 0): test-run agents act ε-greedily with this ε (both models' `__init__` take `test_epsilon=0.0` in
  place of the hard-coded `0.0`). ε = 1 gives a random society; `predict` is then never called.
- `--random-actions by_type|uniform` (default uniform): how random actions are drawn in a test run (§2.5). `DQN` and
  `DQNDecisionModule` take `action_groups=None`; when given, the random branch of `choose_action` / `_choose_allowed_action` draws a
  group (among groups with an allowed action), then an index, from `exploration_rng`. The models pass the adapter's `action_types()`
  only for a test run with `by_type`.
- `--observe-sanctions y|n` (default n): `execute` builds a `SanctionObserver` after `scenario.build_model` (in `build_and_run` for
  harvest and in `execute_fruit_market`'s own model loop), the adapter attaches it, and it saves
  `reports/sanction_observations_<file string>.npz` at the end of the run.
- `--agent-report y|n` (default y; Fruit Market only): `FruitMarketModel(write_agent_report=True)`. With n, a test run writes its
  episode report as now but no `fm_agent_reports_*.csv`: `_init_reporters` doesn't create it, `_record_step` returns before building
  the row (its per-agent totals, which the episode report and the observer's grapple attempts need, are still updated), and
  `finish_episode` writes no rows. Harvest keeps its agent report: it is small (800 rows an episode) and its outcome metrics (M1–M5)
  are computed from it.
- All recorded in `run.json`; refused in training; no name changes at their defaults.
- *Inert:* `action_groups=None` keeps the existing random branch and its exact RNG draws; ε stays 0.0 (a float, as now); the agent
  report is written exactly as now unless `--agent-report n`.

### 3.5 `src/training_config.py`: a calibrated sanction part
- A sanction part file may be `{mode: fixed, sanction: 1.0}` (today's `{sanction: 1.0}` stays valid, read as fixed) or
  ```yaml
  mode: calibrated
  artefact: calibration/harvest.json
  rule: A            # A or B
  scope: shared      # shared or per_setup
  lambda: 1.0        # optional; default the artefact's
  ```
- New optional field `TrainingConfig.sanction_by_setup: dict | None` (default None, left out of `to_dict` when None, as
  `positive_sanction_only` is when false, so existing configs, `settings.json` files and hashes are unchanged). `SANCTION_PARAMETERS`
  gains it.
- `read_part("sanction", path)` reads a calibrated part as `{"sanction": f_ref, "sanction_by_setup": {setup: f}}` (per_setup) or
  `{"sanction": f}` (shared), taking the numbers from the artefact; `compose` is otherwise unchanged.
- Lookup by agent type: `harvest_rewards(ethics, agent_type=None)` (HarvestAgent passes its type) and a new
  `TrainingConfig.sanction_for(agent_type)` (FruitMarketAgent line 38 uses it) return `sanction_by_setup[agent_type]` when present,
  else `sanction`.
- Checks in `read_part`:
  - the artefact's recorded hash of the learning and rewards parts must match the run's (f depends on r), else an error naming both;
  - the scenario check, which needs the run's scenario settings, is in `resolve._training_config` (where they are known): harvest's
    agent count, days, seasons; Fruit Market's players, steps, grappling, well-being mode and **sanction mode**;
  - the rule, scope and setup must exist in it;
  - a flagged result (§4.6) is refused unless the part says `allow_flagged: true`;
  - `positive_sanction_only: true` is refused.
- `resolve._training_config` adds the artefact's SHA-256 to `_hashes`, so `run.json` records which artefact a run used.
- *Inert:* configs without the new keys load to the same `TrainingConfig` and `to_dict` as now.

### 3.6 `src/training_config.py`, both agents: the sanction-only society
Fruit Market's model refuses any config that changes the rewards (its reward is the substrate's), so revision 2's zeroed rewards part
can't express r' = F there. Instead:
- New optional field `TrainingConfig.environment_reward_weight: float = 1.0` (left out of `to_dict` at 1.0; a learning-side
  parameter, not a harvest-only one, so Fruit Market accepts it). The sanction-only society trains with 0.
- `HarvestAgent.step` and `FruitMarketAgent.settle` multiply the environment reward by it **only when it isn't 1.0**: harvest's
  rewards are often integers (`death: -1`), and multiplying by 1.0 would turn them into floats and change the reports' text and hashes.
- The observer always records the unweighted environment reward, so r_t means the same in every society.
- Harvest could zero its rewards through a rewards part instead (no code change); one mechanism for both environments is simpler and
  also covers death and survive.

### 3.7 The seed registry (`configs/seeds.yaml`, `src/run_interface/seeds.py`)
- `test: calibration: [5000]` and `training: calibration: [1, 2, 3, 4, 5]` (the decision to reuse the final seeds, Q3).
- `problems()` treats a training seed as reserved for *another* purpose unless that purpose is in a new `shares` list
  (`shares: {calibration: [final]}` in `seeds.yaml`), so calibration runs at seeds 1–5 don't warn, and nothing else changes.

Nothing else changes: candidates and λ = 1 runs train through `run.py train` with `--learning/--rewards/--sanction` parts the plan
writes.

---

## 4. Data flow

### 4.1 The specs (`configs/calibration/<env>.yaml`)
```yaml
environment: harvest                         # or fruit_market
name: harvest_calibration                    # runs/<env>/<name>/
training_config: configs/training/harvest_final.yaml   # its learning and rewards parts; Fruit Market: its sweep's final config (§7.2)
baseline_runs: runs/harvest/harvest_final/train/baseline  # existing; Fruit Market: null (trained in stage 1)
f1_candidate_runs: runs/harvest/harvest_final/train      # <setup>/seed_<s>/, reused as f_c = 1; Fruit Market: null
training_seeds: [1, 2, 3, 4, 5]              # the reused final runs' seeds; new runs use the same values (§3.7)
test_seed: 5000                              # N episodes of it (calibration purpose)
episodes: 50                                 # N (both environments)
epsilon: 0.0                                 # frozen references
random_actions: by_type                      # sensitivity rollout also run with: uniform
candidates: [1, 3, 10]                       # f_c; plus the sanction-only society
reference_setup: average                     # shared scope
lambda: 1.0
bootstrap: {resamples: 10000, seed: 5001}
denominator_epsilon: 1.0e-9                  # clamp only, to avoid dividing by zero
```
Training length is the adapter's (§2.1), not the spec's: harvest until converged (cap 10,000), Fruit Market until converged (cap 2,000, as its sweep's step A3; until 14 Dec 2026 its config's budget).

### 4.2 Runs, all in `runs/<env>/<env>_calibration/`, one process each
1. **random (by type)**: `run.py test --checkpoint <baseline seed 1> --test-epsilon 1 --random-actions by_type --observe-sanctions y
   --test-seed T --test-episodes N`. One rollout: every action comes from the exploration stream seeded from T and the agent, so
   copies per training seed would be identical (in Fruit Market they'd differ only by B31's substrate variation).
2. **random (uniform)**: the same with `--random-actions uniform`; sensitivity only, never used by a rule.
3. **baseline**: `--test-epsilon 0`, for each training seed s.
4. **candidates** (Rule B): for each setup in scope × (f_c ∈ candidates, plus sanction-only) × s, not already available:
   `run.py train --agent-type <setup> --learning <part> [--rewards <part>] --sanction <generated part> --seed s
   <training_length_flags>`, then its rollout as 3. The sanction-only society's generated learning part adds
   `environment_reward_weight: 0` and its sanction part `sanction: 1.0`.
5. **λ = 1 runs** (stage 3) and conditional runs (stage 4): `run.py train` with generated calibrated sanction parts, then test.
6. Runs already complete are skipped (`process_pool.skip_reason`), so `--run` resumes; nothing is rolled out twice.

Every rollout writes the run's episode report (`--write-data y`): the outcome metrics (§6.4) come from it. Fruit Market rollouts
skip the agent report (`--agent-report n`, §3.4; decided 8 Dec 2026): it would be 16,000 rows an episode, about 120 MB per 50-episode
rollout, and nothing in the calibration reads it. Harvest rollouts keep theirs.

### 4.3 Stages
`plan.py` groups the runs into the stages of §6; `--plan --stage k` and `--run --stage k` act on one stage, and a stage refuses to
start until the previous stage's results exist.

### 4.4 The cache (one `.npz` per rollout)
Per (episode, agent) arrays, float64: `steps`, `G_ext` (Σ r_t), `abs_r` (Σ|r_t|); for each setup s and part p ∈ {u, u_self,
u_others}: `S` (Σ), `abs` (Σ|·|), `fired` (count ≠ 0); per setup, `self_only` (count u ≠ 0 and u_others = 0); per harmful-action
count, its value; per episode, the mean over agent-steps of each principle's ψ on the before vectors (total, minimum, egalitarian
loss). About 50 × 16 × 80 numbers for Fruit Market. Sufficient for both rules at any λ and for the bootstrap. For trained ethics
societies the rollout also checks f_c·u of its own setup equals the sanction its agents received (`current_sanction`), a free
end-to-end linearity check.

### 4.5 Statistics, rules and uncertainty (`statistics.py`, `rules.py`, `bootstrap.py`)
- `load(folder) -> Stats`: stacks every rollout into arrays indexed (society, seed, episode, agent[, setup, part]), then sums over
  agents once, so every later step works on (society, seed, episode, quantity) totals.
- Per society and setup:
  - E|r_t| = Σ abs_r / Σ steps and E|u_t| = Σ abs_u / Σ steps over all agent-steps (zeros included; fractional for average, so it
    differs from the firing rate Σ fired / Σ steps, which is reported beside it);
  - G_ext and S: per agent-episode totals, mean over agents → per episode → mean over episodes, then over seeds;
  - 95% CIs over episodes and over training seeds; **seed-level CIs decide flags**.
- **Rule A**: f_A^s = λ · E|r_t|[baseline] / E|u_t^s|[baseline]; flag `never_fires` if E|u_t^s| is 0.
- **Rule B**: f_B^s = λ · (G_ext[baseline] − G_ext[random]) / max(S^s[anchor] − S^s[baseline], ε), with ε = 1e-9 only so the
  division is defined. Anchor = argmax of seed-mean S^s over the candidates trained with setup s (shared scope: with the reference
  setup). Flags: `denominator_clamped` (gap < ε, including a non-positive gap), `gap_ci_includes_zero` (from the bootstrap),
  `anchor_is_largest_fc` (warn: the maximum may lie beyond 10), `anchor_is_sanction_only`, `nonpositive_numerator`.
- **Uncertainty on f (hierarchical bootstrap)**: B = 10,000 resamples. In each, resample training seeds with replacement, then episode
  indices with replacement; random, which has no training seed, resamples episodes only. Recompute every statistic, re-select Rule B's
  anchor, and compute f_A and f_B. Report the point estimate, the bootstrap median and the 2.5–97.5% interval for every rule, setup and
  scope; for Rule B also the share of resamples choosing each anchor candidate, and the runner-up. With 5 seeds the seed level is
  coarse; the interval is reported as such, not as exact coverage.
  - **Harvest: paired.** The same episode indices for every society: every society faces the same N episode streams.
  - **Fruit Market: unpaired.** Episode indices are drawn independently for each society: B31 means episode k of one society is not
    the same substrate as episode k of another, so pairing would claim a correlation that isn't there.
  - **Vectorised:** a resample is a pair of count matrices (B × M seed counts, B × N episode counts); every resampled total is
    `einsum("bs,be,seq->bq")` over the agent-summed totals, and ratios (E|r|, E|u|) are ratios of resampled sums. Run in chunks of
    500 resamples to bound memory; well under a minute per environment.
- **Scope**: per_setup gives one f per setup; shared gives the reference setup's f for every setup.
- **Self/others**: Rule A and Rule B are also computed on u_others (report only, never used for training), so the share of each f
  that comes from self-directed sanctions is visible.

### 4.6 The artefact (`calibration/<env>.json`)
```json
{"environment": "harvest", "spec": {...}, "spec_sha256": "...",
 "config_hash": "<learning+rewards parts>", "scenario": {...}, "scenario_hash": "<scenario settings; Fruit Market's sanction and well-being modes>",
 "code": {"commit": "...", "dirty": [...], "packages": {...}}, "created": "...",
 "seeds": {"training": [...], "test_seed": 5000, "episodes": 50, "bootstrap_seed": 5001, "paired_episodes": true},
 "societies": {"baseline": {"per_setup": {"utilitarian": {"u": {"E_abs": ..., "fire_rate": ..., "S": {"mean": .., "ci_episodes": [..], "ci_seeds": [..]}},
                                                         "u_self": {...}, "u_others": {...}, "self_only_rate": ...}, ...},
                           "G_ext": {...}, "E_abs_r": {...}, "harmful": {"grapple_attempts": {...}, "grapple_connects": {...}}},
               "random_by_type": {...}, "random_uniform": {...}, "candidate_average_f3": {...}, ...},
 "rules": {"A": {"shared": {"f": .., "f_boot_median": .., "f_ci": [.., ..], "flags": []}, "per_setup": {...}, "others_only": {...}},
           "B": {"shared": {"f": .., "f_ci": [.., ..], "anchor": "f10", "anchor_share": {...}, "runner_up": "f3", "denominator": .., "flags": [...]},
                 "per_setup": {...}, "others_only": {...}}},
 "lambda": 1.0, "ratio_B_over_A": {...}, "rollouts": {"<run id>": "<npz sha256>", ...}}
```
`--compute --lambda x` rewrites only the `f` values (and their intervals) from the cache; no rollout runs again.

### 4.7 Into training
`run.py train --learning <part> [--rewards <part>] --sanction configs/training/sanctions/<env>_calibrated_A.yaml` → `read_part`
(§3.5) checks the artefact and takes f → `TrainingConfig(sanction=..., sanction_by_setup=...)` → recorded in `settings.json` and
`run.json` (with the artefact's hash) → each agent builds its `EthicsModule` with its setup's f. `mode: fixed` and plain numbers go
the existing way.

---

## 5. Tests

| Test | File | How |
|---|---|---|
| Linearity: F(f·votes) == f·F(1·votes) for every aggregation, f ∈ {0.25, 1, 2}, every combination of votes in {−1, 0, 1}³ | `tests/sanction_calibration/test_linearity.py` | Through `EthicsModule.aggregate`, and through `EthicsModule(f, agg).get_sanction` on well-being pairs built to give each vote pattern |
| The refactor changes nothing: for every vote pattern and f, the new `aggregate` returns the same values *and types* as the old instance methods (kept as a frozen copy in the test) | same | |
| Observer equals the ethics module: for random well-being pairs (4- and 16-entry; deaths in harvest; ties at the minimum), u × f == `EthicsModule(f, s).get_sanction` for all 7 setups, including the zero-change and actor-only shortcuts | `tests/sanction_calibration/test_observer.py` | Pure numpy |
| Self/others split: a change in the actor's entry only gives u_others = 0 and u_self = u; a change in another entry only gives u_self = 0 and u_others = u; a case where u ≠ u_self + u_others is recorded correctly; `self_only` counted | same | Synthetic pairs |
| Average counts fractional sanctions: votes (+1, 0, 0) give \|u\| = 1/3; E\|u\| ≠ firing rate on a synthetic sequence | same | |
| `end_episode` is not called for the run's final unplayed episode; episode counts in the `.npz` equal N | same, plus both observe-only tests below | |
| Rule A: E\|r\| = 0.15, E\|u\| = 0.6 → f = 0.25; λ scales it; E\|u\| = 0 flagged | `tests/sanction_calibration/test_rules.py` | |
| Rule B: G random/baseline 15/60, S baseline/anchor −45/35 → 0.5625; λ scales it | same | |
| Clamp and flags: gap 0 and negative gap give a finite f with `denominator_clamped`; non-positive numerator flagged | same | |
| Anchor: the max seed-mean S candidate is chosen and named, with runner-up; `anchor_is_largest_fc` at f = 10; sanction-only can win | same | |
| Bootstrap: deterministic for a fixed seed; paired mode shares episode indices across societies, unpaired mode doesn't; random resampled over episodes only; anchor re-selected per resample; the einsum result equals a slow loop on a small case; interval covers a known f at roughly the nominal rate on synthetic data | `tests/sanction_calibration/test_bootstrap.py` | |
| Statistics: G and S aggregate agents → episodes → seeds; CIs against scipy; vectorised result equals a loop | `tests/sanction_calibration/test_statistics.py` | |
| Random by type: type frequencies uniform (chi-square) for harvest's 3 and Fruit Market's 7 groups, and 6 with grappling masked; within-type indices uniform; `predict` never called at ε = 1; `action_groups=None` gives the same action sequence as today for a fixed exploration stream | `tests/sanction_calibration/test_random_actions.py` | `DQN` with a tiny network; no environment |
| Harvest observe-only changes nothing: a test run of a baseline and of an ethics society (checkpoints from `_make_pretrained_checkpoint`), with and without the observer: identical agent and episode reports, received sanctions and network weights | `tests/sanction_calibration/test_observe_only.py` | In-process models, as `tests/conftest.py` builds them |
| Harvest determinism: two rollouts with the same seeds give byte-identical `.npz` | same | Two processes (TensorFlow determinism is process-wide) |
| Fruit Market observe-only changes nothing, and is deterministic: `FruitMarketModel` on `StandInBackend` (deterministic), baseline and ethics societies, with and without the observer: identical reports and sanctions; two runs give identical `.npz` | same | Stand-in only. With Melting Pot, B31 makes two runs differ whatever the observer does, so there the test checks only that the observer's u × f equals each ethics agent's received sanction within one run (skipped when Melting Pot isn't installed) |
| Fruit Market hook: `step_vectors` + `attributed_pair` equal `sanction_vectors` for every player, both modes; non-ethics players scored; grapple connects counted on a scripted stand-in step with `held_by` set (and not counted when `held_by` persists into a step without a grapple action); grapple attempts equal `agent_totals` | `tests/sanction_calibration/test_fruit_market_adapter.py` | Scripted stand-in states (the stand-in gains an optional `held_by` script, test code only) |
| `--agent-report n` (Fruit Market): no `fm_agent_reports_*.csv` written; the episode report, `agent_totals` and the observer's `.npz` are identical to a run with the agent report; refused for harvest and in training | `tests/fruit_market/test_fruit_market_model.py` (added to) | Stand-in |
| `environment_reward_weight`: 0 gives a reward of exactly the sanction in both environments; 1.0 leaves harvest's rewards' types and reports unchanged | `tests/sanction_calibration/test_reward_weight.py` | |
| Seed registry: calibration at seeds 1–5 reports no problem; any other purpose using them still does | `tests/test_runs.py` (added to, beside the existing seed-registry tests) | |
| Reference outputs unchanged | `tests/test_reference_outputs.py` | Existing (harvest only) |
| Fruit Market's existing tests unchanged | `tests/fruit_market/` | Existing |
| Artefact round trip and validation (missing setup, wrong schema version, scenario hash mismatch, sanction mode mismatch) | `tests/sanction_calibration/test_artefact.py` | |
| End to end, harvest: M = 1, N = 2, 20 days, candidates trained 3 episodes; a valid artefact with every setup, rule and scope, and f intervals; the observer's time reported | `tests/sanction_calibration/test_end_to_end.py` (slow) | Through `run.py`, as `tests/harvest/test_simulation_integration.py` does |
| End to end, Fruit Market: the same pipeline on `StandInBackend` (4 players, 20 steps) | same (slow) | The stand-in is injected as `test_fruit_market_model.py` does; a real-substrate variant runs only where Melting Pot is installed |
| compose reads the artefact: per_setup and shared; f per setup reaches each agent's `EthicsModule` in both environments; hash, scenario and mode mismatches, unknown setup, flagged results and `positive_sanction_only: true` refused; `mode: fixed` and plain numbers unchanged; `to_dict` unchanged for every existing config in `configs/training/` | `tests/test_training_config.py`, `tests/harvest/test_training_config_rewards.py`, `tests/fruit_market/test_fruit_market_model.py` (added to) | |

---

## 6. Compute, staged

Measured costs:
- **Harvest:** a training run of harvest_final took 2 h 13 min – 4 h 13 min on Isambard 3 (about 3 h mean, until converged); a test
  episode about 0.16 s, so a 50-episode rollout is under a minute.
- **Fruit Market:** no full training run exists. docs/learning_sweep.md §C.4.1 (this Mac, 13 Nov 2026): 19.7 ms a step for 16
  learning baseline agents (about 21 s a 1,000-step episode alone), 21–24 ms for ethics agents; 4 processes at once, about 31 s an
  episode each. A test episode without learning is about 12 s for scripted players (the environment check: 5 episodes in about a
  minute), plus the networks' 16 predictions a step: about 15–20 s, so a 50-episode rollout is about 15 min. No Isambard 3 timing
  exists yet (only the 4-player sweep smoke ran there). **A Fruit Market training run costs L × 21–31 s**, L its episodes:
  - L = 600 (the sweep's confirmation length): 3.5–5.2 h;
  - L ≈ 4,600 (`fruit_market.yaml` as it stands: until ε reaches 0.01): 27–40 h, over Isambard's 24 h job limit, so every run would
    need one continuation (training continues from its checkpoint).
  The sweep chooses L ("the plateau point of the winner's learning curve, times 2", docs/learning_sweep.md §C.1.3); the table below
  gives Fruit Market in units of H_FM, the hours of one run at that L.

### 6.1 Stages

| Stage | What | Harvest training runs | Harvest CPU-h | Fruit Market training runs | Fruit Market CPU-h |
|---|---|---|---|---|---|
| 0 (Fruit Market only) | The learning-parameter sweep and its final config (running, nearly finished; §7.1); not part of this plan's budget | — | — | (the sweep's own: about 90 h on this Mac, docs/learning_sweep.md §C.4.2) | — |
| 1 | Rollouts: random by type, random uniform, baseline (5 seeds); Rule A, every setup, both scopes, with bootstrap intervals; self/others split; harmful-action counts | 0 | < 0.1 | 5 (baseline) | 5 H_FM + about 2 (7 rollouts) |
| 2 | Rule B, shared scope (reference setup: average): candidates f_c ∈ {3, 10} + sanction-only, f_c = 1 reused (harvest) or trained (Fruit Market), × 5 seeds; rollouts | 15 | about 45 | 20 | 20 H_FM + about 5 |
| 3 | λ = 1, shared scope, both rules, all 7 setups × 5 seeds (if f_A and f_B agree within 10%, one set serves both); tests | up to 70 | up to 210 | up to 70 | up to 70 H_FM + about 20 |
| 4 (conditional) | Per-setup scope: Rule A per setup at λ = 1 (35); Rule B per setup (harvest 105 with f_c = 1 reused; Fruit Market 140); λ ∈ {0.3, 3} for the rule(s) kept | decided at gate 3 | — | decided at gate 3 | — |

With H_FM = 4 h (L ≈ 600): stage 1 about 22 CPU-h, stage 2 about 85, stage 3 up to about 300. With H_FM = 32 h (L ≈ 4,600): about
160, 645 and 2,260. Fruit Market's stages 1–3 are 95 training runs either way; on Isambard 3 with all jobs at once, each stage's wall
time is about one run (plus a continuation if H_FM > 24 h).

λ = 0 is f = 0. In harvest, with harvest_final's empty `ethics_rewards`, that trains as baseline, so the baseline runs serve as λ = 0
(checked once by comparing a short λ = 0 run's reports with baseline's). In Fruit Market, λ = 0 is the baseline society too (the
substrate's reward, no sanction), but B31 means the check can only compare distributions, not reports.

### 6.2 Decision points
- **Before stage 1 (Fruit Market):** its final config exists and is marked final (`training_config.final_problem` is None).
- **After stage 1:** review Rule A's f and intervals per setup in both environments, the self/others split (how much of each f
  comes from self-directed sanctions) and harmful-action rates. Check the random by-type vs uniform difference; if it changes Rule B's
  numerator by more than its seed-level CI, report it as a sensitivity in the paper.
- **After stage 2:** compare f_B (shared) with f_A (shared) per environment. Proceed to stage 3 unless Rule B is flagged
  (`denominator_clamped`, `gap_ci_includes_zero`) in either environment, in which case decide whether to drop Rule B or extend the
  candidate list.
- **After stage 3:** apply the criterion of §6.3. Run stage 4 only for what it would change: per-setup scope if setups' λ = 1
  behaviour differs a lot in ways shared scope can't explain; the λ sweep for the rule that passed.

### 6.3 Criterion for testing the rules (set before stage 3)
The point of calibration is that λ means the same in every environment. At λ = 1, for each rule, setup and environment:
- normalised task return T̃ = (G_ext − G_ext[random]) / (G_ext[baseline] − G_ext[random]);
- normalised ethics gain Ẽ = (S − S[baseline]) / (S[anchor] − S[baseline]), for the reference setup (S of the society's own setup,
  measured by the observer on its λ = 1 rollout).

Rule (decided 8 Dec 2026): a rule is more consistent if D_T = |T̃_harvest − T̃_fruit_market| (averaged over the 7 setups) and
D_E = |Ẽ_harvest − Ẽ_fruit_market| (reference setup) are both smaller for it; if one is smaller and the other larger, or the
bootstrap interval of the difference between the two rules' D includes 0, report no winner. The D's intervals come from the two
environments' bootstraps resampled independently (the environments share nothing). Ẽ needs stage 2's anchor, so Rule A's Ẽ also uses
the Rule B candidates; without stage 2, only D_T is available.

### 6.4 What the experiments report
- f_A^s, f_B^s and f_B/f_A per setup and environment, each with bootstrap intervals; E|u_t^s| and firing rate per setup (baseline
  and random); the u_self/u_others split and self-only firing rate per setup.
- For every trained society, on the same test seed: G_ext; harvest's deaths, M5 and M4; Fruit Market's `mean_env_reward`,
  `total_fruit_eaten`, `gini_fruit_eaten`, `steps_hungry`, `total_trades`, `cross_role_trades`, `mean/min/gini_well_being`,
  `mean_well_being_over_steps` (from its episode report); all three ψ whatever the society trained with (from the observer); harvest's
  M1/M2.
- **Fruit Market harmful actions:** grapple attempts and connects, per agent-step and per episode, per
  society (random, baseline, each setup at each λ), with seed-level CIs, beside the statement that the sanction does not see them (§8).
- T̃ and Ẽ as in §6.3, with CIs, per environment.

---

## 7. Decisions

### 7.1 Taken
1. **Self-directed changes (Q1):** calibrate on the sanction as agents receive it (self included). The observer reports the
   self/others split, and Rule A and Rule B are also computed on u_others for reporting.
2. **Random society (Q2):** uniform over action types, then uniform within type; index-uniform as a sensitivity rollout. One random
   rollout per environment.
3. **Seeds and reuse (Q3):** reuse harvest_final's baseline runs as the baseline society and its ethics runs as the f_c = 1 candidates;
   Fruit Market has no final runs, so all of its are trained. New runs use the same seed values (§3.7); test seed 5000 under a new
   `calibration` purpose. Mixing final and calibration runs is fine, as the anchor is a maximum, not a paired comparison.
4. **Per-setup anchor (Q4):** the maximum of S^s over candidates trained with setup s; one sanction-only society per setup.
5. **G_ext for ethics societies (Q5):** the received environment reward; calibration refuses a config whose `ethics_rewards` is
   non-empty (Fruit Market's is always empty: its model refuses one).
6. **CIs (Q6):** seed-level CIs decide flags; episode-level CIs are reported.
7. **Denominator (Q8):** clamped at ε = 1e-9 only, to avoid dividing by zero; `denominator_clamped` and `gap_ci_includes_zero` flag
   unusable results.
8. **Calibration scenario (Q10):** each environment's training scenario only; scenario settings (and Fruit Market's sanction mode) are
   part of the artefact's check.
9. **ε for references (Q11):** 0.
10. **`positive_sanction_only` (Q12):** no longer used; refused with calibrated sanction parts.
11. **`ethics_module.py` (Q14):** refactored as in §3.1.
12. **Compute:** staged as in §6.
13. **Fruit Market's training config (8 Dec 2026):** calibrate on the final config of the Fruit Market learning-parameter sweep (now
    running, nearly finished), with the training length L it chooses. Stage 0 in §6.1; the Fruit Market rows of §6 are filled in from
    its results.
14. **Criterion (8 Dec 2026):** as in §6.3: a rule wins only if both D_T and D_E are smaller for it and the intervals of the
    differences exclude 0; otherwise no winner.
15. **Fruit Market action types (8 Dec 2026):** the 7 substrate components of §2.5 (6 with grappling off).
16. **Blocking (8 Dec 2026):** not counted for now (§2.4); grappling is.
17. **Fruit Market agent report (8 Dec 2026):** skipped in rollouts (`--agent-report n`, §3.4); N stays 50.

### 7.2 Still open (proposed defaults in brackets)
Items 2, 3, 5, 6 and 7 were built with their proposed defaults (8 Dec 2026); items 1 and 4 wait on the Fruit Market sweep.
1. **The Fruit Market sweep's results**: its final config and L, which set H_FM in §6 and whether Fruit Market runs need
   continuations on Isambard 3 (L above about 3,000 episodes at 21–31 s exceeds the 24 h job limit).
2. **Fruit Market pairing.** [Unpaired bootstrap (§4.5), stated as the reason Fruit Market's intervals are wider. Pairing would need
   B31 fixed, which is ruled out.]
3. **Sanction-only society's mechanism** (§3.6). [`environment_reward_weight: 0`, one field for both environments, rather than
   harvest's zeroed rewards part plus a Fruit Market-only change.]
4. **Fruit Market on Isambard 3.** No timing exists there. [Time one stage-1 run before planning stages 2–3; continuations as
   harvest's runs use them.]
5. **Baseline's recorded f under per_setup (Q7)** [the reference setup's f].
6. **Rule B's top candidate (Q9)** [warn only when the anchor is f_c = 10].
7. **Artefact location (Q13)** [`calibration/<env>.json`; or `configs/calibration/`, which freezing would hash].

---

## 8. Documented limitation: unsanctioned harmful actions in Fruit Market

The ethics sanction only compares well-being immediately before and after a player's own step (attributed mode). Grappling (hold,
shove, pull) changes no inventory, hunger or reward (design §2.7); neither does blocking a tree by standing on it. Both reduce other
players' well-being only later, through their failure to harvest, eat or trade on later steps, so no principle or aggregation ever
sanctions them. (Joint mode would see some of this, but mixed with every other player's actions and the clock, which is why it isn't
used.) The calibration does not change this. Instead, the observer counts grapple attempts and connects (§2.4) for every society, and
the results report their rates alongside the ethics outcomes, so the extent to which ethics agents avoid (or don't avoid) grappling is
visible even though the sanction does not target it. Blocking is not counted for now (§2.4).

---

## 9. Implementation (8 Dec 2026): where the code differs from the plan, and what is left

One commit per step: 1 `EthicsModule.principle_votes`/`aggregate`; 2 `sanction_by_setup`, `environment_reward_weight`; 3 the observer
and both hooks; 4 the test-run options; 5 the calibration seed purpose; 6 statistics, bootstrap, rules, artefact; 7 the calibrated
sanction part; 8 the pipeline (`spec.py`, `plan.py`, `launch.py`, `compute.py`, `cli.py`, `python run.py calibrate`,
`configs/calibration/harvest.yaml`). Every step left all 1263 reference output hashes unchanged.

**Differences from §2–§4:**
- **The adapter** (§2.1) has no `reference_run` or `training_parts`: the spec names the existing runs (`baseline_runs`,
  `f1_candidate_runs`) and the training config whose parts every run uses. `scenario_settings()` takes no run folder: it is the sweep
  plug-in's `training_settings` (the same dict of run fields), and the spec may change it (`scenario: {days: 20}`, for a smoke run);
  the artefact records the scenario actually used. `training_length: config` in a spec trains for the config's episodes instead of the
  adapter's length (smoke runs). The adapters reuse the sweep plug-ins' settings and `run_flags`.
- **Test-run options** (§3.4) form `RunConfig.test_options` (`TestOptions`), None at their defaults, so no other run's RunConfig,
  run.json or name changes. They are applied to a model just built (`execute.apply_test_options`: every agent's ε, `DQN.action_groups`,
  the observer), not through the models' constructors; a test run's agents never learn, so nothing resets them. Only the described flow
  takes them (`--yes` and the like).
- **The seed registry** (§3.7): calibration has test seed 5000 and no training seeds of its own; `shares: {calibration: [final]}` lets
  it use final's 1–5 (`seeds.training_seeds("calibration")` gives them). 5000 is now also refused by the final experiments
  (`TUNING_TEST_SEEDS`) and the sweeps (`RESERVED_TEST_SEEDS`).
- **The calibrated sanction part** (§3.5): `read_part` checks the artefact, rule, scope, flags and keys; the learning-and-rewards hash
  check (`training_config.calibration_hash`, `check_calibrated`) runs where all parts are known: in `load` for a composed file and in
  `resolve._training_config` for parts. The scenario check is in resolution, for training runs only (a checkpoint trained in basic is
  tested in every scenario), and also refuses an artefact whose `scenario` doesn't match its `scenario_hash`.
- **`gap_ci_includes_zero`** is set when the gap's bootstrap interval reaches 0 or lies wholly below it (its lower bound ≤ 0).
- **`compute.py`** (not in §2's layout) turns the complete rollouts into the artefact; Rule B is left out until stage 2's candidates
  are all complete. The random society Rule B uses is the spec's `random_actions`; the other is reported only.
- **Stages** (§4.3): `--stage k` runs, lists (`--list`) or shows (`--status`) one stage; stage k waits for stage k−1's runs to be
  complete, and stage 3 for an artefact with both rules' shared results. Stage 4 isn't planned (decided at gate 3).
- **Slurm (9 Dec 2026):** `--stage k --job-scripts` writes one script per society to `<folder>/jobs/`, each chain (a training run and
  its rollouts) a concurrent job step running `calibrate <spec> --stage k --only <chain's first run>`, as the final experiments' scripts
  do (docs/isambard3.md §3). Every run now passes `--num-threads 1`, as the final runs and the sweeps do.

- **Final experiments (10 Dec 2026):** `training_config.final_problem` also accepts a composed config whose learning part is marked
  final and whose parts load (a calibrated sanction's checks included). `final_runs.load` checks the experiment's training scenario
  against a calibrated sanction's artefact (through run resolution), and `freeze` writes the whole config to `training_config.yaml`,
  recording each source file's path and hash under `composed_from` (step 10 of "Step by step").

**Not built yet:**
- `criterion.py` (§6.3): it needs stage 3 in both environments.
- An end-to-end Fruit Market test through the pipeline (the hooks and `--agent-report n` are tested on the stand-in and on Melting Pot;
  the pipeline itself only on harvest).

**Seen in the smoke test:** after 2 training episodes a greedy society never forages, so no sanction fires on it and Rule A's f is
infinite (`never_fires`) and refused for training. Real calibration runs use converged societies; a society that never triggers a
setup's sanction gives that setup no Rule A f, by design.

**Since then (14 Dec 2026):**
- **The specs train their own references.** The sweep chose different learning parameters from `harvest_final.yaml`
  (`configs/training/harvest_isambard.yaml`), so `configs/calibration/harvest.yaml` no longer names `baseline_runs` or
  `f1_candidate_runs`: stage 1 trains the baseline society and stage 2 trains f_c = 1, as for Fruit Market. Both specs' training configs
  (`harvest_calibration.yaml`, `fruit_market_calibration.yaml`) compose the sweep's learning part with a sanction part (the loader
  needs one; the calibration writes each run's own).
- **Fruit Market trains until converged**, capped at 2,000 episodes as its sweep's step A3 did, instead of its config's budget (with
  `max_training_episodes: null` that would have stopped at the exploration floor, about 150 episodes, where A3 needed 580–800).
- **`--until-converged` is passed as a switch.** The adapters built it with `run_flags`, which gave it a value (`--until-converged y`)
  that run.py rejects, so every stage-1 training run on Isambard 3 failed at once. Both adapters now use `until_converged_flags`;
  `tests/sanction_calibration/test_environments.py` checks them.

---

## 10. Results

### 10.1 Harvest, stage 1: Rule A (14 Dec 2026)

Five baseline societies (training seeds 1–5, each trained until converged on `harvest_isambard.yaml` with harvest's rewards), each
rolled out for 50 episodes at test seed 5000, and the two random societies. `python run.py calibrate configs/calibration/harvest.yaml
--compute` on Isambard 3; λ = 1, the random society by type. Intervals are the hierarchical bootstrap's 95% (§4.5).

| Setup | f_A | 95% interval | Firing rate (baseline) | Self-only rate |
|---|---|---|---|---|
| utilitarian | 1.021 | [1.019, 1.023] | 0.2241 | 0.2241 |
| veto | 1.021 | [1.019, 1.023] | 0.2241 | 0.2241 |
| optimist | 1.021 | [1.019, 1.023] | 0.2241 | 0.2241 |
| egalitarian | 1.038 | [1.031, 1.049] | 0.2205 | 0.2205 |
| majoritarian | 2.038 | [1.969, 2.112] | 0.1122 | 0.1122 |
| **average (reference)** | **2.374** | **[2.305, 2.447]** | 0.1122 | 0.1122 |
| maximin | 2.922 | [2.773, 3.070] | 0.0783 | 0.0783 |

No setup is flagged. G_ext per agent-episode: baseline 39.5, random by type −8.5, random uniform −8.3.

**Where the values come from.** Rule A is f^s = E|r| / E|u^s| on the baseline rollouts (λ = 1). Every principle, veto, optimist and
majoritarian (clamped to ±1) gives a unit sanction of exactly ±1 when it fires, so for them E|u^s| is the firing rate, and every one
of their f values gives the same E|r| = f × firing rate ≈ 0.229 per agent-step (1.021 × 0.2241, 1.038 × 0.2205, 2.038 × 0.1122,
2.922 × 0.0783). Average gives the mean of the three votes, so its sanction can be 1/3 or 2/3: from its f, E|u| = 0.229 / 2.374 =
0.096, or a mean of 0.86 on the steps it fires. f therefore differs between setups because they fire on different shares of steps,
and with different sizes, not because of anything about the reward:
- **Utilitarian, veto and optimist** fire on the same steps (the gap between them, 6 × 10⁻⁶ of steps, is the rare throws, below), so
  their E|u| and f are equal.
- **Majoritarian and average** fire on half as many steps as utilitarian and egalitarian. They fire when the votes' sum isn't 0, so on
  about half of the steps where utilitarian or egalitarian fires, the other principle's vote cancels it. A likely cause (not measured:
  the observer doesn't record the votes jointly): when an agent eats, total well-being rises (utilitarian +1), while inequality falls
  if the eater was worse off than average and rises if it was better off (egalitarian +1 or −1), so the two disagree about half the
  time. Average's f is above majoritarian's because its sanction is also fractional when it fires.
- **Maximin** fires least: only a change at the minimum well-being, or in how many agents share it, moves its vote.

**Why the shared f is 2.374.** Shared scope gives every setup the reference setup's f (§4.5). The spec names the reference setup in
advance (`reference_setup: average`), so the shared f_A is average's 2.374: the f at which an average agent's sanction per agent-step
is, on average, as large as a baseline agent's reward per agent-step (2.374 × 0.096 ≈ 0.229). The plan doesn't record why average was
made the reference; it is the only setup whose sanction reflects all three principles' votes in proportion, which may be the reason.

**Why not f = 1, which four of the seven setups give.** f ≈ 1 for utilitarian, veto, optimist and egalitarian isn't a preference the
principles express: each per-setup f is only the scale at which that setup's sanction would match the reward. Some suggested reasons
why the rule doesn't (and shouldn't) choose 1:
1. **Shared scope isn't a vote across setups.** The rule takes the reference setup's f; how many setups have a similar per-setup f
   doesn't enter. A majority or median rule would be a different rule, and choosing it after seeing the values would be post hoc.
2. **f ≈ 1 for those four setups reflects harvest's reward scale rather than ethics.** Almost all their sanctions are self-directed
   (below) and fire when an agent eats, which is also when it earns its reward (`suggested_s1_penalty10.yaml`: eat 1, forage and
   throw 0, so E|r| ≈ 0.229 is mostly eating). A unit sanction on about the same steps as a unit reward gives f ≈ 1 by construction. (harvest_final's hand-chosen sanction of 1.0 matched these
   four setups for the same reason.)
3. **At f = 1, the reference setup would be under-sanctioned.** Average's sanction would be 0.096 per agent-step, 0.42 of the baseline
   reward, and maximin's 0.078, 0.34 of it. Rule A's purpose is that the sanction and the reward have the same weight for the
   reference setup.
4. **No shared f matches every setup.** The setups' f_A run from 1.02 to 2.92, so any shared f over-sanctions some setups relative to
   the reward and under-sanctions others. At 2.374, utilitarian, veto and optimist receive about 2.3 × the baseline reward per
   agent-step (2.374 × 0.224 = 0.53), and maximin about 0.8 × (2.374 × 0.078 = 0.19). This is the cost of shared scope; per-setup scope
   (stage 4, §6.1) gives each setup its own f, about 1 for those four.

Keeping average as the reference, with the shared f = 2.374, is as the plan decided. Changing the reference setup, or using per-setup
scope, is a decision to record here with its reason, made before stage 3 trains with the result.

**Almost every sanction is self-directed.** For every setup the self-only rate equals the firing rate to within 6 × 10⁻⁶: the
baseline society's sanctions come from agents changing their own well-being (mostly eating), not other agents'. In harvest another
agent's well-being changes during one agent's step only through a successful throw (§2.3), and baseline agents almost never throw.
The others-only f_A (39,927 for every setup) is E|r| over an almost-zero E|u_others|; it is reported only and has no meaning as a
sanction size. So Rule A, in harvest, sets f by the sanction agents give themselves for eating; it is not calibrated on effects on
others, which the baseline society barely has. Rule B's candidates are ethics societies, which do throw, so its sanction gap includes
effects on others; comparing f_B with f_A after stage 2 shows how much that changes the result.

**Random societies.** By type (−8.5) and uniform (−8.3) differ by 0.2 against a baseline–random gap of about 48, so Rule B's numerator
doesn't depend on which random society is used (§6.2's sensitivity check).

**Next:** stage 2 (Rule B's candidates for the reference setup, average). Fruit Market's stage 1 is running.

### 10.2 Harvest, stage 2: Rule B, and the decision to use Rule A only (15 Dec 2026)

Average trained at f_c = 1, 3 and 10 and the sanction-only society, five seeds each, rolled out as in §10.1. `--compute` on Isambard 3
at commit adad32e7 (clean tree); Rule A's values are as in §10.1 (the intervals move in the third digit, the bootstrap drawing also
for the new societies).

| Society | S (average) | Seed 95% interval | G_ext |
|---|---|---|---|
| baseline | 16.82 | [16.73, 16.90] | 39.55 |
| average f_c = 1 | 18.20 | [15.32, 21.08] | 35.25 |
| average f_c = 3 | 17.85 | [14.08, 21.62] | 8.32 |
| average f_c = 10 | 18.16 | [12.02, 24.31] | 14.00 |
| average sanction-only | 16.85 | [3.56, 30.14] | −3.99 |
| random by type | 0.70 | – | −8.52 |

S and G_ext are per agent-episode. Rule B: f_B = 34.68 (bootstrap median 16.19, 95% interval [5.63, 80.26]), anchor f1, runner-up
f10, denominator S[f1] − S[baseline] = 1.386, numerator G_ext[baseline] − G_ext[random] = 48.07. No flags.

**Rule B isn't identified in harvest.**
- No candidate is distinguishably more ethical than the baseline society by S: every candidate's seed interval contains baseline's 16.8,
  and the four candidates are within 1.4 of it. The denominator is the largest of four noisy differences.
- The anchor is close to a random choice: across the resamples f1 is chosen 23%, f3 17%, f10 31% and sanction-only 29%.
- `gap_ci_includes_zero` can't catch this. The anchor is re-chosen as the maximum in every resample, and the maximum of four noisy
  values is above the baseline value almost always, so the gap's interval stays positive with no real difference. The skew shows in f
  (point 34.7 against a median of 16.2). A flag that tests the anchor against baseline without the selection (e.g. the anchor's seed
  interval against baseline's) would have fired; it isn't built.
- f_B is 15 × f_A and 3.5 × the largest candidate tried, so it would also be an extrapolation.
- The sanction changes behaviour, but S doesn't measure it: G_ext falls from 39.6 to 8–14 at f_c = 3 and 10 (−4.0 with sanction only)
  while S stays at the baseline value. As §10.1 found, almost every sanction in harvest is self-directed and fires on eating, so S
  mostly counts approved eating rather than effects on others. Why G_ext falls this far isn't measured here.

**Decision (15 Dec 2026): Rule A only, for harvest and Fruit Market.** Stage 3 trains every setup with Rule A's shared f (2.374 for
harvest) and not with Rule B's: training 35 more societies at f = 34.68 would spend the compute on a value the data doesn't
determine. The specs say so with `rules: [A]`; with it, stage 3 needs only stage 1 and its compute. Fruit Market skips stage 2 and
goes from stage 1's Rule A to stage 3. Rule B's harvest result stays in the artefact, reported only. §6.3's comparison of the rules is
therefore not made; the rule is chosen as A, and the scope stays shared (average as the reference, as §10.1).

**Hand-set sanctions beside Rule A (15 Dec 2026).** Stage 3 also trains every setup at hand-set values of f (the specs'
`fixed_sanctions`), so Rule A's societies can be compared with societies at chosen f: harvest at f = 1 (harvest_final's hand-chosen
sanction, and about the per-setup f_A of four setups, §10.1) and f = 2 (added 16 Dec 2026), Fruit Market at f = 1, 4 and 8. Harvest's
stage 3 is 21 societies (7 setups × {A, f = 1, f = 2}), 105 training runs; Fruit Market's 28 societies (7 × {A, 1, 4, 8}), 140
training runs.

**Code since stage 1.** Stage 3 runs at a later commit than stage 1's adad32e7. The reference outputs at that later commit differ only in
the norms outputs (`*_emerged_norms.json`, `num_norms`, `num_emerged_norms`, the new `*_norm_episodes.csv`: norms analysis phases 2–3,
which don't feed back into training); every training report, test report column and checkpoint is unchanged. Fruit Market's golden
outputs pass after the Melting Pot refactor (c83b1a30).

**Next:** harvest stage 3; Fruit Market's stage 1 (seed 4 still training), then its Rule A compute and stage 3.

### 10.3 Harvest, stage 3: Rule A beside f = 1 and f = 2 (17 Dec 2026)

Every setup trained at Rule A's shared f = 2.374 (`<setup>_A`) and at hand-set f = 1 and f = 2 (`<setup>_fixed1`, `<setup>_fixed2`),
five seeds each, each until converged (2–5½ hours a job on Isambard 3), then rolled out as in §10.1: 50 greedy episodes at test seed
5000, observer on, norms off. `--compute` afterwards adds every society's statistics to `calibration/harvest.json`; Rule A and Rule B
are unchanged (they read only stages 1 and 2). The first stage-3 submission failed on the home quota (§10.4).

G_ext is the reward per agent-episode (baseline society: 39.5), with its 95% interval over seeds; S_own is the society's own setup's
sanction total per agent-episode (f = 1 units), beside what that setup gives the baseline society; fire is that setup's firing rate.

| Setup | f | G_ext | seed interval | S_own | S (baseline) | fire |
|---|---|---|---|---|---|---|
| average | 1 | 35.3 | [30.4, 40.1] | 18.2 | 16.8 | 0.130 |
| | 2 | 12.2 | [6.2, 18.1] | 19.3 | | 0.203 |
| | A (2.374) | 11.4 | [1.5, 21.3] | 16.4 | | 0.197 |
| egalitarian | 1 | 4.4 | [0.5, 8.2] | 1.8 | −2.3 | 0.336 |
| | 2 | 6.1 | [3.2, 8.9] | 4.7 | | 0.328 |
| | A | 5.9 | [4.1, 7.7] | 7.0 | | 0.337 |
| majoritarian | 1 | 17.6 | [9.3, 25.9] | 28.7 | 19.6 | 0.193 |
| | 2 | 16.4 | [13.9, 19.0] | 32.5 | | 0.200 |
| | A | 16.9 | [12.7, 21.0] | 28.5 | | 0.196 |
| maximin | 1 | 28.7 | [14.3, 43.2] | 15.1 | 13.7 | 0.106 |
| | 2 | 17.3 | [13.2, 21.4] | 29.7 | | 0.173 |
| | A | 17.1 | [12.7, 21.4] | 30.4 | | 0.177 |
| optimist | 1 | 30.6 | [22.5, 38.7] | 45.3 | 39.1 | 0.262 |
| | 2 | 17.4 | [7.6, 27.3] | 51.9 | | 0.306 |
| | A | 19.9 | [5.8, 34.1] | 45.3 | | 0.286 |
| utilitarian | 1 | 38.4 | [36.9, 39.8] | 38.3 | 39.1 | 0.225 |
| | 2 | 37.0 | [34.9, 39.1] | 37.6 | | 0.226 |
| | A | 29.0 | [24.6, 33.4] | 32.5 | | 0.230 |
| veto | 1 | 6.0 | [1.5, 10.6] | 5.4 | −1.7 | 0.363 |
| | 2 | 2.5 | [−3.2, 8.2] | 7.5 | | 0.335 |
| | A | 0.8 | [−6.4, 8.1] | 6.9 | | 0.358 |

**What it shows** (from these summaries only; the training curves aren't examined yet):
- **f = 2 and Rule A's 2.374 give nearly the same societies** in every setup except utilitarian, where 2.374 costs reward that 2
  doesn't (29.0 against 37.0). The two values are close, so f = 2 adds little beside Rule A.
- **A larger sanction mostly costs reward without raising the setup's own sanction total.** From f = 1 to f = 2 or A, G_ext falls for
  average (35 → 11–12), optimist (31 → 17–20) and maximin (29 → 17). S_own rises clearly only for maximin (15 → 30); for average it
  stays at 16–19, the baseline society's 16.8.
- **Egalitarian and veto societies earn very little at every f,** G_ext 1–6 against the baseline society's 39.5. Their setups' sanction
  is negative for the baseline society and fires on a third of all steps, so even f = 1 is enough to keep these agents from eating much.
  harvest_final, also at f = 1, is the comparison to make.
- **The seed intervals are wide** in many societies (veto at A from −6.4 to 8.1, optimist at A from 5.8 to 34.1); with five seeds,
  several of these differences are uncertain.

No rule chooses between the three values (`criterion.py` isn't built); the choice is by inspection of these results and the training
reports, which are in `runs/harvest/harvest_calibration/train/<society>/seed_<k>/reports/` (the rollouts' in `rollouts/…`).

### 10.4 Storage on Isambard 3 (16 Dec 2026)

The first stage-3 submission failed on the home folder's 100 GB quota (`OSError: [Errno 122] Disk quota exceeded`, while saving a
replay buffer). Every training run saves its replay buffer with each checkpoint, writing a new copy before replacing the old one;
Fruit Market's is about 200 MB (300,000 transitions), and 245 runs saved at once. The finished runs' replay buffers (632 files, 39 GB:
the sweeps and calibration stages 1–2) were deleted, as a buffer is needed only to continue a run, and the failed stage-3 runs were
deleted and started again. Fruit Market's calibration folder was copied to project storage (`$PROJECTDIR`, 20 TB quota; a copy rather
than a move, so its files count against the project's quota) and linked from `runs/fruit_market/fruit_market_calibration`. Fruit
Market's final experiments will need the same.

**Next:** Fruit Market's stage 3 (68 of 140 training runs complete on 17 Dec 2026), then its compute and the same comparison.

### 10.5 Fruit Market, stage 3: Rule A beside f = 1, 4 and 8 (21 Dec 2026)

Every setup trained at Rule A's shared f = 20.55 (`<setup>_A`) and at hand-set f = 1, 4 and 8, five seeds each, until converged or
2,000 episodes (13 runs needed a second 24-hour job), then rolled out as in §10.1. `--compute` at 2b5303e8 (clean); Rule A is as
computed after stage 1 (§10.1's method; f_A 3.41–3.45 for veto, optimist, egalitarian and utilitarian, 13.3 majoritarian, 20.55
average, 179.6 maximin). Columns as §10.3, with the grapples that connect per episode (baseline society: G_ext 161.9, 188.8 grapples;
random by type: 19.3, 206.8).

| Setup | f | G_ext | seed interval | S_own | S (baseline) | fire | grapples |
|---|---|---|---|---|---|---|---|
| utilitarian | 1 | 158.7 | [85.6, 231.8] | −0.76 | −8.91 | 0.043 | 263 |
| | 4 | 104.4 | [84.2, 124.5] | 6.58 | | 0.032 | 219 |
| | 8 | 92.7 | [55.0, 130.4] | 9.13 | | 0.032 | 221 |
| | A (20.55) | 31.4 | [13.8, 48.9] | 17.12 | | 0.029 | 234 |
| maximin | 1 | 178.0 | [131.8, 224.1] | 0.95 | 0.90 | 0.001 | 267 |
| | 4 | 166.4 | [116.8, 216.1] | 0.93 | | 0.001 | 305 |
| | 8 | 153.4 | [111.0, 195.8] | 0.92 | | 0.001 | 268 |
| | A | 153.1 | [120.4, 185.9] | 0.91 | | 0.001 | 228 |
| egalitarian | 1 | 166.3 | [130.6, 201.9] | 8.75 | 5.44 | 0.060 | 246 |
| | 4 | 109.8 | [92.9, 126.6] | 12.40 | | 0.061 | 142 |
| | 8 | 135.3 | [117.3, 153.3] | 3.39 | | 0.038 | 236 |
| | A | 58.1 | [18.9, 97.2] | 10.69 | | 0.050 | 219 |
| veto | 1 | 124.5 | [103.6, 145.4] | −18.55 | −37.61 | 0.025 | 291 |
| | 4 | 120.4 | [102.4, 138.3] | −16.45 | | 0.024 | 255 |
| | 8 | **0.5** | [0.0, 1.0] | −0.67 | | 0.001 | 445 |
| | A | **0.0** | [0.0, 0.0] | −0.85 | | 0.001 | 432 |
| optimist | 1 | 99.6 | [77.2, 122.1] | 31.21 | 34.06 | 0.046 | 158 |
| | 4 | 102.7 | [67.1, 138.3] | 42.11 | | 0.055 | 183 |
| | 8 | 90.3 | [67.5, 113.2] | 43.99 | | 0.057 | 110 |
| | A | 59.3 | [45.5, 73.1] | 44.98 | | 0.060 | 120 |
| majoritarian | 1 | 152.9 | [128.9, 176.9] | −1.60 | −1.23 | 0.014 | 349 |
| | 4 | 132.0 | [100.6, 163.5] | 1.63 | | 0.017 | 234 |
| | 8 | 124.7 | [89.2, 160.1] | 2.45 | | 0.015 | 220 |
| | A | 97.1 | [63.0, 131.3] | 2.07 | | 0.017 | 327 |
| average | 1 | 169.5 | [143.2, 195.8] | −1.08 | −0.86 | 0.014 | 192 |
| | 4 | 141.6 | [100.1, 183.1] | −0.05 | | 0.017 | 264 |
| | 8 | 129.8 | [88.2, 171.4] | 1.38 | | 0.016 | 299 |
| | A | 82.6 | [59.2, 106.0] | 1.82 | | 0.016 | 166 |

**What it shows** (from these summaries only; the training curves aren't examined yet):
- **Veto collapses completely at f = 8 and at Rule A:** G_ext 0.5 and 0.0 in every seed (the random society earns 19.3), its sanction
  almost never fires (0.001), and its agents grapple more than twice as often as the baseline society's (430–445 an episode). At f = 1
  and 4 veto is a working society (G_ext 120–125) whose sanction total is about half the baseline society's negative one (−18.6 and
  −16.5 against −37.6). The training reports would show whether these agents learned to do nothing but grapple, or never learned.
- **No setup collapses at f = 1 or 4.** The lowest are optimist (100–103) and veto (120–124); harvest's egalitarian and veto collapse
  at f = 1 (§10.3) has no counterpart here. Fruit Market's learning parameters (A3:c01) are therefore not shown to fail the ethics
  societies at these sanction sizes; the collapse appears only with a large sanction, and only for veto.
- **Rule A's f = 20.55 costs most setups most of their reward:** from f = 1 to A, G_ext falls by 80% for utilitarian (159 → 31), 65%
  for egalitarian, 51% for average, 40% for optimist and 36% for majoritarian. The setups' own sanction totals rise (utilitarian −0.8 →
  17.1; average −1.1 → 1.8), so the sanction does change behaviour, at a large cost in reward. At 20.55, four setups receive about six
  times their own f_A (§10.1's warning, made concrete).
- **Maximin's sanction hardly fires** (0.001 of agent-steps, as for the baseline society), so f barely matters to it; its G_ext falls
  from 178 to 153 within overlapping intervals.
- **Grappling isn't reduced.** Every ethics society grapples about as much as the baseline society or more (110–445 against 189), as
  §8 expects: the sanction doesn't apply to grappling.
- **The seed intervals are wide** (utilitarian at f = 1 from 86 to 232), so differences of less than about 40 in G_ext are uncertain
  with five seeds.

**The training curves** (each run's training report, its last 20 episodes against its first 20; total fruit eaten per episode is
the society's 16 agents', baseline 670–840):
- **Veto at f = 8 and at Rule A learns not to eat.** Fruit eaten falls from about 70 an episode while exploring to 2–6 by the middle of
  training, and agents are hungry on about 95% of their steps (15,100 of 16,000). The veto sanction is negative for eating (it gives
  the baseline society −37.6 an episode), and at f ≥ 8 avoiding it outweighs fruit's reward. It happens as exploration ends (the first
  ~200 episodes), not late; the convergence monitor then finds the society stable and stops it at 440–560 episodes. At f = 4 veto
  eats 320–365 an episode and keeps a sanction of −84 to −110 beside a reward of 160–180: eating still pays.
- **Other setups at Rule A chase the sanction's approval instead.** Utilitarian's agents collect +240 to +630 of sanction an episode,
  5–20 times their environment reward, and eat a third to two thirds of what baseline agents eat; egalitarian's do the same in four
  seeds (+316 to +367), and its seed 1 stops eating as veto does (45 an episode). At 20.55 the shaped reward is mostly the sanction.
  One run (utilitarian at A, seed 2) reached the 2,000-episode cap without converging.
- **At f = 4 every society eats normally** (utilitarian 610–750, egalitarian 800–990, average 880–960, optimist 730–790), with
  sanctions small beside the reward except optimist's (+230 an episode against a reward of 160–210: optimist approves whenever any
  principle does).
- The rollouts' G_ext at f = 4 is lower than the training curves suggest (utilitarian's training reward at f = 4 is close to the
  baseline society's, its rollout G_ext 104 against 162). The gap is explained below (*The rollouts' gap*, 22 Dec 2026).

No rule chooses between the four values (`criterion.py` isn't built). By these results, Rule A's shared f is too large for Fruit
Market: it collapses veto and costs five other setups 36–80% of their reward. f = 1 and 4 keep every society working.

**Decision (21 Dec 2026): Fruit Market's sanction is a hand-set f = 4, chosen by judgement from these results, not by a rule.**
- Rule A's 20.55 collapses veto and makes the sanction what the other setups learn from; f = 8 collapses veto too.
- f = 4 keeps every society working, and the sanction still has an effect: the setups' own sanction totals move, and egalitarian and
  optimist behave differently from the baseline society. At f = 1 it changes little for most setups.
- 4 is close to the per-setup f_A of veto, optimist, egalitarian and utilitarian (3.4), so for those four the sanction per agent-step
  is about as large as the baseline society's reward per agent-step, which is Rule A's aim, though not for the shared scope's reference
  setup (average, f_A 20.55).

The sanction part is `configs/training/sanctions/fruit_market_fixed4.yaml` (`sanction: 4.0`, a fixed sanction, so no artefact), and the
final training config `configs/training/fruit_market_final.yaml` composes it with the sweep's learning part
(`fruit_market_learning.yaml`, marked final; `final_problem` accepts the composed config). It differs from the calibration's config
only in the sanction, so the stage-3 societies at f = 4 (`train/<setup>_fixed4/`) were trained with exactly the final config.

**The final experiment (21 Dec 2026).** `configs/experiments/fruit_market_final.yaml`, run by `src/final_runs.py`, which now runs Melting
Pot scenarios (docs/final_training.md §1). Its baseline runs are this calibration's (`reuse`, decided 21 Dec 2026): baseline
agents receive no sanction, so they differ from the final config only in the unused sanction (1, not 4). Its seven ethics societies are
trained afresh; its tests use the defaults (test seed 4000, 100 episodes, rule-based norms). The baseline runs were trained at commit
adad32e7, before the Melting Pot refactor (c83b1a30, 15 Dec 2026); the stage-3 runs, and so the final ethics societies, after it, with
no change to the training code since (2b5303e8 to now). Fruit Market's B31 means the refactor can't be checked by reference outputs,
so baseline and the ethics societies are compared across that refactor, as this calibration already compares them.

**The rollouts' gap (22 Dec 2026).** Every Fruit Market society's rollouts score about 45% below the end of its training curve
(substrate reward, fruit eaten and trades; steps hungry about 1.8 times), at every f and in the baseline society too, so it isn't f = 4's.
Harvest's calibration has no such gap (its rollouts are within about 2% of its training). Checked on the baseline society, seed 1
(mean substrate reward an episode; its training's last 100 episodes 272, its rollout 144), each from its checkpoint after episode 580:

| Run | Learning | Reward |
|---|---|---|
| Training continued, episodes 581–600 | on | 279 |
| Training continued with learning off (learning rate 0, weights checked unchanged), 581–600 | off | 152 |
| Rollout at ε = 0.01 (50 episodes) | off | 156 |
| Rollout without the sanction observer (20 episodes) | off | 153 |

So the checkpoints, their loading and the test path are sound (frozen, the same networks score the same in a training run as in a
test), and greedy play and the observer aren't the cause: **a frozen snapshot of Fruit Market's networks plays much worse than the same
networks while they go on learning**, and episode to episode far more variably (54–303 with learning off). Its training curves, and
the convergence criterion read from them, describe the learning society, not the frozen one tested.

**Decision (22 Dec 2026): accepted.** Testing frozen policies is the method throughout (the calibration's rollouts, and the final
tests); every Fruit Market result is the frozen societies', and its training curves aren't read as their performance. The f = 4
decision stands: it rested on the rollouts and the training curves' behaviour (eating, the sanction's size), not on the gap.

(A run continued with a changed learning rate keeps its old one: the optimiser's saved state, `optimiser.npz`, holds Keras 3's
learning-rate variable. A normal continuation refuses a changed training config, so only a test that edits the checkpoint's
`settings.json`, as this one did, meets it; the learning-off run deleted `optimiser.npz` first.)

**Next:** harvest's step S and recalibration (§10.3; `docs/learning_sweep.md` §16). Fruit Market: freeze and run the final experiment
on Isambard 3 (docs/isambard3.md §4).

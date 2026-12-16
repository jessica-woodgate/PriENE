# Running on Isambard 3

Cluster runs go to **Isambard 3 Grace**:
- aarch64 (ARM), CPU only, 144 cores and 240 GB a node;
- partition `grace` (the default), QoS `grace_qos`, at most 24 h a job (docs.isambard.ac.uk: specs, Slurm guide, job scheduling);
- not Isambard-AI (GPUs), and not Isambard 3 MACS (x86, its own partitions).

The project is `b35t`. Log in as `<user>.b35t`: jobs are charged to the project you log in as, so `--account` is needed only if
sbatch asks for one.

The steps, in order:
1. [Set up](#1-set-up-once) (once).
2. [Run a learning-parameter sweep](#2-a-learning-parameter-sweep).
3. [Calibrate the ethics sanction](#3-the-ethics-sanction).
4. [Train the societies](#4-train-the-societies).
5. [Test them](#5-test-the-societies).
6. [Analyse the results](#6-analyse-the-results).

Every command is run from the repository's folder on Isambard 3, with the environment active (`conda activate prenv`).
- **Login nodes** are for light work only: editing, `git`, `--status`, `--list`, `--job-scripts`, `sbatch`.
- **Anything that runs a model** goes in a job, or in an interactive session on a compute node:

      srun --nodes=1 --cpus-per-task=8 --mem-per-cpu=4G --time=01:00:00 --pty /bin/bash --login

## 1. Set up (once)

1. **Log in** to Isambard 3 as `<user>.b35t` (docs.isambard.ac.uk), and get the code:

       git clone https://github.com/jessica-woodgate/PriENE.git
       cd PriENE

2. **Install Miniforge** (conda from conda-forge, which builds for aarch64):

       curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh
       bash Miniforge3-Linux-aarch64.sh -b -p $HOME/miniforge3
       source $HOME/miniforge3/bin/activate

3. **Create the environment.** This is everything harvest needs:

       conda env create -f environment.yml
       conda activate prenv

   - `environment.yml` uses conda-forge, which has every pinned conda package for linux-aarch64 and Python 3.11.
   - pip installs the rest, which has aarch64 wheels too.
   - An environment from the Mac, or any x86 one, won't run here: build it on Isambard 3.
   - **When `environment.yml` changes a pip pin,** update `prenv` in place rather than rebuilding it: `pip install` the changed pins
     (for TensorFlow 2.18.1, 8 Dec 2026: `pip install tensorflow==2.18.1 ml-dtypes==0.4.1 numpy==1.26.4`), then
     `pip check`. Fruit Market's Melting Pot packages are installed `--no-deps`, so `pip check` always lists their undeclared
     dependencies (`opencv-python`, `pygame-ce`); anything else is a problem. A sweep or experiment frozen before the change refuses to
     run after it, since its manifest records the package versions: start it again from its freezing step (2.3 or 4.2).
   - TensorFlow 2.16.2 leaked memory on every eager op, so training runs grew about 1 MB an episode and ran out of memory after about
     4,000 episodes. `tests/test_tensorflow_memory.py` fails if the installed TensorFlow does.

4. **For the Melting Pot scenarios (Fruit Market, Commons Harvest),** add Melting Pot, with `prenv` active (as step 3 leaves it; in a
   new shell, `conda activate prenv` first):

       pip install --no-deps -r requirements-meltingpot.txt

   - Always use `--no-deps`: Melting Pot also declares `pygame-ce` and an unpinned TensorFlow, which would change the environment.
   - `dmlab2d` 1.0.2's aarch64 wheels need glibc 2.35 or later. Isambard 3 has 2.38 (`ldd --version`, checked 7 Dec 2026). If a later
     check shows an older one, Fruit Market needs an aarch64 container (Apptainer or Podman-HPC, from Ubuntu 22.04 or later) or
     `dmlab2d` built from source. Harvest is unaffected.

5. **Check the environment** on a compute node, in an interactive session (above):

       python -m pytest -n 8

   With Melting Pot installed, the Fruit Market tests run too; without it, they are skipped. `-rs` lists each skip's reason.

   Then, in the same session, make the first runs and check their names. `runs/` isn't in git (but for the sweeps' summaries), so on a fresh clone the test of
   existing runs' names (`tests/test_run_naming.py`) is skipped ("needs runs in runs/") until a run exists. The sweep's smoke tests
   (step 2.1) write runs into `runs/<environment>/<environment>_sweep_smoke/`, and the test then checks them. Fruit Market's needs
   Melting Pot (step 4):

       python run.py sweep --harvest --smoke
       python run.py sweep --fruit-market --smoke
       python -m pytest -rs tests/test_run_naming.py

   It should pass with nothing skipped.
   - Not on a login node. Many tests start `run.py` as a subprocess; with 8 workers this can reach a login node's per-user limit on
     threads, and the runs then fail as they import numpy (`pthread_create failed`, a segfault or a `KeyboardInterrupt`).
   - `run.py` and the tests keep numpy's and scipy's BLAS (OpenBLAS) to one thread unless `OPENBLAS_NUM_THREADS` is set outside;
     `--num-threads` sets TensorFlow's threads only.
   - A home folder that is a symlink (as on Isambard 3, `readlink -f $HOME`) is fine: the Fruit Market level is found through the real
     folders.

6. **The setup file.** `configs/slurm/isambard3_setup.sh` holds the lines every generated job script runs first: activating `prenv`
   from `$HOME/miniforge3`. If Miniforge is somewhere else, edit that line.

**About results.** Results on Grace won't match the Mac's bit for bit, because TensorFlow uses different aarch64 kernels. Run a whole
sweep or experiment on one machine type.

## 2. A learning-parameter sweep

The method is in `docs/learning_sweep.md` (§11 is its user guide). Each step below is shown for harvest; use `--fruit-market` for Fruit
Market. The sweep file is `configs/sweeps/<environment>_learning.yaml`.

1. **Smoke test** in an interactive session. It runs the whole pipeline with tiny budgets into
   `runs/<environment>/<environment>_sweep_smoke/`, and should end with "written: …" (both environments' were run in step 1.5; run
   one again after changing the code):

       python run.py sweep --harvest --smoke

2. **Commit the code.** The sweep freezes the commit at its start. It refuses uncommitted code unless given `--allow-dirty`, which is
   recorded.

3. **Write step A1's job scripts** (on a login node). This freezes the sweep, writes each configuration's training config, and writes
   one Slurm script per configuration, its 3 seeds running as concurrent job steps:

       python run.py sweep --harvest --list --time 12:00:00 --setup configs/slurm/isambard3_setup.sh [--mem-per-cpu 4G]

   The scripts go to `runs/<environment>/<environment>_sweep_learning/jobs/A1_config_<id>.sh`.

4. **Submit them** from the sweep's folder:

       cd runs/harvest/harvest_sweep_learning
       for script in jobs/A1_config_*.sh; do sbatch "$script"; done
       cd -

5. **Follow them:**
   - `squeue --me` lists your jobs;
   - each job's log is in the sweep folder's `jobs/logs/`;
   - `python run.py sweep --harvest --status` gives each run's state and episode.

   A job that reaches its time limit saves a checkpoint and stops. Resubmitting its script continues its runs.

6. **When A1 is done,** record its winner and write step A2's scripts, then submit those as in step 4 (`jobs/A2_config_*.sh`):

       python run.py sweep --harvest --summarise
       python run.py sweep --harvest --list --time 12:00:00 --setup configs/slurm/isambard3_setup.sh

7. **When A2 is done,** summarise it and write the chosen parameters:

       python run.py sweep --harvest --summarise
       python run.py sweep --harvest --write-final

   **Fruit Market has a step A3 first** (the confirmation): A2's winner and runner-up trained again until converged (at least 280
   episodes at the exploration floor, capped at 2,000), so the chosen configuration is the best after full-length training. After
   A2's `--summarise`, `--list` writes `jobs/A3_config_c01.sh` and `c02.sh`; submit them as in step 4. A run of up to 2,000 episodes
   at about a minute each needs several 12-hour jobs: resubmit each script when it reaches its time limit, until `--status` shows
   training done (it continues from its checkpoint). Then `--summarise` and `--write-final`, which writes A3's winner.

   - This writes `configs/training/<environment>_learning.yaml`.
   - Check each step's `summary.md` first: the ranking, the excluded and degenerate runs, and the learning curves in `curves/`.
   - To choose another configuration, use `--write-final --config A2:c03 --force`.
   - Commit the written file: the final experiment (step 4) only accepts a training config marked final by `--write-final`.

## 3. The ethics sanction

The sanction's size f is calibrated per environment (`docs/sanction_calibration.md`; the README's "Sanction calibration" gives
the commands). Each step is shown for harvest; Fruit Market's spec is `configs/calibration/fruit_market.yaml`
(its training config `configs/training/fruit_market_calibration.yaml`; its runs train until converged, capped at 2,000 episodes).

1. **The training config.** Calibration uses the learning parameters step 2 wrote, with the environment's rewards. Write a composed
   config naming them, for example `configs/training/harvest_calibration.yaml`:

       compose:
         learning: configs/training/harvest_isambard.yaml
         rewards: configs/training/rewards/suggested_s1_penalty10.yaml

   (Fruit Market has no rewards part: `learning` alone.) Set the spec's `training_config` to it.

   `configs/calibration/harvest.yaml` reuses harvest_final's runs (`selfish_runs`, `f1_candidate_runs`), which were trained with
   `configs/training/harvest_final.yaml`. Keep them only if the sweep's learning parameters are the same. Otherwise delete both keys,
   so the calibration trains its own selfish and f_c = 1 societies.

2. **Commit the code, the spec and the config.** The calibration doesn't freeze a commit as the sweep and the final experiments do.
   The artefact records the commit it was computed at, so don't change the code between stages.

3. **Stage 1.** Check its runs, then write its job scripts (one per society; each seed's training run and its rollouts are one job
   step) and submit them from the calibration's folder:

       python run.py calibrate configs/calibration/harvest.yaml --stage 1 --list
       python run.py calibrate configs/calibration/harvest.yaml --stage 1 --job-scripts --time 24:00:00 --setup configs/slurm/isambard3_setup.sh
       cd runs/harvest/harvest_calibration
       for script in jobs/stage1_*.sh; do sbatch "$script"; done
       cd -

   - Harvest's stage 1 is rollouts only (under a minute each), so `--time 01:00:00` is enough. Fruit Market's trains its selfish
     society first.
   - `--stage 1 --status` gives each run's state; each job's log is in the calibration's `jobs/logs/`.
   - A job that reaches its time limit saves a checkpoint and stops; resubmitting its script continues its runs and skips the complete
     ones. A failed run is retried only with `--retry-failed` (add it to the script's lines, or run that chain by hand with
     `--only <run>`).

4. **Compute Rule A** in an interactive session, and review it (the plan's §6.2: f and its interval per setup, the self/others split,
   and in Fruit Market the grapple counts):

       python run.py calibrate configs/calibration/harvest.yaml --compute

5. **Stage 2** (Rule B's candidates), as in step 3 with `--stage 2` and `jobs/stage2_*.sh`. It refuses to start until every stage-1
   run is complete. Then `--compute` again, which adds Rule B, and review its flags (`denominator_clamped`, `gap_ci_includes_zero`).

6. **Stage 3** (every setup at λ = 1 with each rule's f), as in step 3 with `--stage 3`. It needs the artefact with both rules' shared
   f. The rules are then compared by the criterion in the plan's §6.3 (`criterion.py`, not built yet). The spec's `rules` names the
   rules stage 3 trains with. Harvest's and Fruit Market's are `[A]` since 15 Dec 2026 (`docs/sanction_calibration.md` §10.2): stage 3
   trains Rule A's societies only and needs stage 1's compute, not stage 2. The spec's `fixed_sanctions` adds every setup at hand-set
   values of f beside them (harvest `[1, 2]`, 21 jobs; Fruit Market `[1, 4, 8]`, 28 jobs).

7. **Commit the artefact,** `calibration/<environment>.json`.

8. **Write the final training config** with the chosen rule and scope: a calibrated sanction part, and a composed config of the
   learning, rewards and that sanction part, for example `configs/training/harvest_calibrated_A.yaml` (the plan's "Step by step",
   steps 8–9, shows both files). Commit them. §4 trains the societies with it.

## 4. Train the societies

Harvest's societies are trained by a final experiment (`docs/final_training.md`). Its file says everything about the runs:
- the training config;
- the training scenario (basic);
- the societies;
- seeds 1–5;
- the stopping rule;
- the test conditions.

1. **Write the experiment file.** Copy `configs/experiments/harvest_final.yaml` to a new file with a new `name` (`harvest_<purpose>`).
   Set `training_config` to the final training config §3 step 8 wrote (learning, rewards and the calibrated sanction). Commit it.
   Loading it checks the config is final (its learning part marked final by `--write-final`), its artefact, and that the experiment
   trains in the scenario it was calibrated in. Freezing writes the whole config, f included, to the experiment's `training_config.yaml`.

2. **Freeze it** on Isambard 3, where it will run. Freezing records the commit, the package versions and the machine, and every
   later launch refuses a difference:

       python run.py experiments configs/experiments/<file>.yaml --freeze

3. **Preflight** in an interactive session. It checks determinism and exact continuation, and times a run, suggesting the job
   `--time`:

       python run.py experiments configs/experiments/<file>.yaml --preflight

4. **Write the job scripts** (one per society, its 5 seeds as concurrent job steps), then submit each from the experiment's folder:

       python run.py experiments configs/experiments/<file>.yaml --job-scripts --time 20:00:00 --setup configs/slurm/isambard3_setup.sh
       cd runs/harvest/<name>
       for script in jobs/*.sh; do sbatch "$script"; done
       cd -

5. **Follow them:**
   - `python run.py experiments configs/experiments/<file>.yaml --status` writes `status.md` from the run folders;
   - each job's log is in `jobs/logs/`.

   A job that reaches its time limit saves a checkpoint and stops; resubmitting its script continues its seeds. A failed run is
   retried only with `--retry-failed`.

6. **Verify** when every training run is complete, in an interactive session. This checks every run, records every checkpoint's
   checksum and marks training complete. Testing waits for it:

       python run.py experiments configs/experiments/<file>.yaml --verify

**Fruit Market** isn't supported by the experiment runners yet: they run harvest's scenarios only. Its societies are trained by
`run.py` directly, one job per seed. For example, seed 1 (the run goes to
`runs/fruit_market/fruit_market_final/train/fruit_market/seed_1/all/`):

    mkdir -p jobs/logs
    sbatch --nodes=1 --ntasks=1 --cpus-per-task=1 --mem-per-cpu=4G --time=24:00:00 --signal=B:USR1@600 \
        --output=jobs/logs/%x_%j.out --job-name=fm_train_seed_1 \
        --wrap "source configs/slurm/isambard3_setup.sh && exec python run.py train --scenario fruit_market --seed 1 \
                --training-config configs/training/fruit_market_learning.yaml --num-threads 1 --purpose final \
                --output-root runs/fruit_market --experiment fruit_market_final --yes"

Submitting the same command again continues the run. Unlike the final experiment, nothing is frozen or verified.

## 5. Test the societies

After `--verify`, one job runs every test run of the experiment, many at a time:

    mkdir -p jobs/logs
    sbatch --nodes=1 --ntasks=1 --cpus-per-task=32 --mem-per-cpu=4G --time=24:00:00 --signal=B:USR1@600 \
        --output=jobs/logs/%x_%j.out --job-name=<name>_test \
        --wrap "source configs/slurm/isambard3_setup.sh && exec python run.py experiments configs/experiments/<file>.yaml --phase test --max-workers 32"

- Each test run uses one CPU, so `--max-workers` matches `--cpus-per-task`.
- At 4G a CPU, a node holds at most about 60 CPUs' worth (240 GB).
- Complete test runs are skipped. A test run stopped by the time limit starts again when the job is resubmitted.
- Testing refuses any checkpoint changed since `--verify`.
- `--status` shows the test runs' states by condition.

**Fruit Market:** test each trained run with `run.py` directly, in the same way, e.g. for seed 1:

    --wrap "source configs/slurm/isambard3_setup.sh && exec python run.py test --scenario fruit_market \
            --checkpoint runs/fruit_market/fruit_market_final/train/fruit_market/seed_1/all --seed 1 --test-seed 4000 --num-threads 1 \
            --purpose final --output-root runs/fruit_market --experiment fruit_market_final --yes"

## 6. Analyse the results

The multi-seed analysis treats the training seed as the unit of replication. It writes into the experiment's `analysis/` folder:

    sbatch --nodes=1 --ntasks=1 --cpus-per-task=4 --mem-per-cpu=4G --time=04:00:00 --output=jobs/logs/%x_%j.out --job-name=<name>_analysis \
        --wrap "source configs/slurm/isambard3_setup.sh && exec python -m src.data_analysis.multiseed_analysis configs/experiments/<file>.yaml"

- **Run time:** each mixed-model fit takes a few minutes at 1,000 test episodes. `--max-model-episodes` fits on fewer episodes.
- **Locally instead:** the experiment's folder can be copied to a laptop and analysed there, as its paths are relative.

      rsync -a <user>.b35t@<login host>:PriENE/runs/harvest/<name> runs/harvest/

- **What it writes:** the module's docstring (`src/data_analysis/multiseed_analysis.py`) lists every file: `analysis_shared/`,
  one `analysis_<calculation>/` per way of computing the metrics, and a `summary.md` comparing them. Each folder's `summary.md` says
  where results are and aren't consistent across seeds. `--workers` sets how many processes read the reports.
- **The earlier paper's procedure:** afterwards, `python -m src.data_analysis.legacy_analysis configs/experiments/<file>.yaml` writes
  `analysis/analysis_legacy/`.

## How the job scripts work

Job scripts are generated, not kept in the repository. The old hand-written `runscripts/`, for Isambard-AI, were removed on
7 Dec 2026. Each runner writes its own scripts from its frozen plan, into its own folder:
- the sweep: `jobs/<step>_config_<id>.sh`;
- the final experiment: `jobs/<society>.sh`.

Generate them on Isambard 3, as they name that machine's Python and repository. Each script:
- runs on one node, with one task of 1 CPU per seed and `--mem-per-cpu` (4G by default);
- runs the seeds as concurrent `srun --exclusive` steps (the Isambard docs' alternative to job arrays);
- writes its logs to `jobs/logs/%x_%j.out`;
- asks Slurm for SIGUSR1 ten minutes before the time limit, so each run saves a checkpoint and stops; resubmitting the script continues
  its runs;
- runs the setup file's lines (`--setup`) first.

**Threads.** Each run uses one TensorFlow thread (`--num-threads 1`) and one OpenMP and BLAS thread:
- `run.py` sets `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `OMP_NUM_THREADS` to 1 unless they are already set.
- The runners (sweeps, experiments, the test phase) start every run with all three at 1, whatever the job's values
  (`src/process_pool.py`, `run_environment`). So a test-phase job of 32 workers runs 32 single-threaded runs, not 32 runs of 32 threads.
- The setup file sets `OMP_NUM_THREADS` to the task's CPUs, so a job that runs Python other than `run.py` (the analysis) uses the CPUs
  it asked for, and no more.

Each run also checks the code and files against the frozen sweep or experiment before it starts.

# Running on Isambard 3

Cluster runs go to **Isambard 3 Grace**: aarch64 (ARM), CPU only, 144 cores and 240 GB a node, partition `grace` (the default),
QoS `grace_qos`, at most 24 h a job (docs.isambard.ac.uk: specs, Slurm guide, job scheduling). Not Isambard-AI (GPUs), and not
Isambard 3 MACS (x86, its own partitions). Project: `b35t` (log in as `<user>.b35t`; jobs are charged to the project you log in as,
so `--account` is needed only if sbatch asks for one).

## Job scripts are generated, not kept in the repository

The old hand-written scripts (`runscripts/`, for Isambard-AI: `--gpus=1`, answers piped to prompts, one shared log) were removed
(7 Dec 2026). Each runner writes its own scripts, from its frozen plan, into its own folder:

| What | Command (on Isambard 3, from the repository) | Scripts written to |
|---|---|---|
| Final experiments | `python run.py experiments configs/experiments/harvest_final.yaml --job-scripts --time 20:00:00 --setup configs/slurm/isambard3_setup.sh` | `runs/harvest/harvest_final/jobs/<society>.sh` |
| Learning-parameter sweep | `python run.py sweep --fruit-market --list --time 12:00:00 --setup configs/slurm/isambard3_setup.sh` (or `--harvest`) | `runs/<environment>/<environment>_sweep_learning/jobs/<step>_config_<id>.sh` |

Each script is one node, one task of 1 CPU per seed with `--mem-per-cpu` (4G by default, `--mem-per-cpu` to change it), the seeds as
concurrent `srun --exclusive` steps (the docs' alternative to job arrays), logs in `jobs/logs/%x_%j.out`, and SIGUSR1 ten minutes
before the time limit so each run saves a checkpoint and stops; resubmitting a script continues its runs. Submit each from the folder
it was written to (`sbatch jobs/<name>.sh`). Generate the scripts on Isambard 3: they name that machine's Python and repository.

`configs/slurm/isambard3_setup.sh` holds the lines every script runs first: activating the environment below.

## The environment

A conda-forge environment built on Isambard 3 (an environment from the Mac, or any x86 one, won't run on aarch64):

    curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh
    bash Miniforge3-Linux-aarch64.sh -b -p $HOME/miniforge3
    source $HOME/miniforge3/bin/activate
    conda env create -f environment.yml -c conda-forge --override-channels

`environment.yml` names the `defaults` channel (verified for linux-64, macOS and Windows only); every pinned package has a linux-aarch64
build or wheel (docs/code_review.md D4), but check the solve keeps the pinned versions. Then `python -m pytest -n 8` on a compute node
(`srun --nodes=1 --cpus-per-task=8 --time=01:00:00 --pty /bin/bash --login`).

**Fruit Market** also needs Melting Pot (`requirements-fruit-market.txt`). Its `dmlab2d==1.0.2` has aarch64 wheels only for glibc
2.35 and later: check `ldd --version` on a login node. If it is older, Fruit Market needs an aarch64 container (Apptainer or
Podman-HPC, from Ubuntu 22.04 or later) or dmlab2d built from source.

**Results** on Grace won't match the Mac's bit for bit (TensorFlow's aarch64 kernels): run a whole sweep or experiment on one machine
type, and keep reference hashes per platform.

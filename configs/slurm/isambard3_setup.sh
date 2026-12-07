# Isambard 3 Grace: the lines each generated job script runs before its runs (--setup configs/slurm/isambard3_setup.sh), for the
# conda-forge environment built on Isambard 3 itself (docs/isambard3.md). Not a job script: --job-scripts and sweep --list write those.
# conda's activation reads unset variables, so set -u (which the final experiments' scripts turn on) is off while it runs
case $- in *u*) restore_u=1 ;; *) restore_u= ;; esac
set +u
source "$HOME/miniforge3/bin/activate" prenv
if [ -n "$restore_u" ]; then set -u; fi
# each run is single-threaded (--num-threads 1); keep any OpenMP library to the CPUs Slurm gave the task
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

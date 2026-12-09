"""
The states of a sweep's runs, beside run.py's own (src/run_record.py: running, complete, incomplete, stopped, failed).

A training run is DONE when it is complete and its training finished (converged or reached its cap; a budgeted run, when complete),
NOT_CONVERGED when it is complete but its learning hasn't converged nor reached the cap (it trains on when run again), SHORT_OF_BUDGET
when it is a budgeted run, complete but short of its budget (it stopped when exploration reached its floor, as budgeted runs did until
9 Dec 2026; it trains on to its budget when run again, its earlier validation set aside), and STOPPED_EARLY
when the engine stopped it at its early-stopping check (the run's status.json says so, with the reason). A validation is DONE when
complete. Otherwise a run's state is run.py's.
"""
DONE = "done"
STOPPED_EARLY = "stopped_early"
NOT_CONVERGED = "not converged"
SHORT_OF_BUDGET = "short of budget"

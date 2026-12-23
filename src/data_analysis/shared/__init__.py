"""
What the analyses (the commands in src/data_analysis/) share, in the order it is used:
    loading.py -- find an experiment and its runs, and read their reports
    step_metrics.py -- the metrics at each step, in both orders of averaging (the episodes' metrics are each environment's own:
        src/data_analysis/environments/)
    statistics.py -- run means, intervals and tests; the training seed is the unit of replication
    selection.py -- which aggregation is PriENE
    norms.py -- the norms, described and never tested
    norm_comparison.py -- which norms the societies have in common, and the tree of them that the paper draws
    tables.py, plotting.py, norm_plots.py, norm_previews.py -- the tables and figures
    provenance.py -- what reproduces an analysis
    societies.py -- the societies' names and order
"""

"""Run the unguided searches: training, validation and test data.

Usage (from the project root, under caffeinate):
    caffeinate -is python code/pilot.py                  (all three sets)
    caffeinate -is python code/pilot.py train            (one set)
    caffeinate -is python code/pilot.py valid --budget 2000 --prefix calib
                                                         (a short trial)

All runs are at n = 20, in the 14 bins of the experiment design, with a
budget of 50,000 valid children each (the same for every set):

    train   training seeds per bin, balanced by edge labels:
            38 seeds (0-37) for m = 50, 13 (0-12) for m = 100,
            5 (0-4) for m = 195, 2 (0-1) for m = 380; 145 runs
    valid   seeds 100, 101, 102 in every bin; 42 runs
    test    seeds 103, 104, 105 in every bin; 42 runs

Each search is one serial chain, so each runs in its own process, at
most WORKERS at a time (more than four processes writing at once
stalled the OneDrive-synced folder). A search is skipped if its folder
already holds a finished run with the same budget.

Logs:
    runs/pilot.log: when each search starts and finishes, each skip, and
        any error with its full traceback.
    runs/pilot_timing.csv: the seconds for each search, with a status
        ("ok", "skipped" or "error"). A skipped search keeps the timing
        of the run that made it; a new run replaces its old row.
"""


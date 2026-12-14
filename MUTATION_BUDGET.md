# Deciding the number of mutations

This note records how the budget for each search is chosen: the number of
valid children a run makes before it stops.

## Terms

- **Child**: a new graph made by changing one parent graph once.
- **Valid child**: a child with at least n edges, where every vertex is
  reachable from vertex 0 and there is no negative cycle. Invalid children
  are discarded and do not count toward the budget.
- **Budget**: the number of valid children a run makes before it stops.
- **Gain**: the relative rise in the score over a stretch of children.

## Current decision (December 2026)

- **Training size, n = 32:** 1,000,000 valid children per run, six starts
  (m = 2n, 4n, 8n; k = n/4, n), two seeds. About 30 minutes per run on one
  core (1.8 ms per child, measured in the trial).
- **Test size, n = 128:** 100,000 valid children per run, the same six
  starts, two seeds. The run time is not yet measured at this size.

The training budget is 1,000,000 rather than 2,000,000 so that six starts fit
in the time. The starts vary m and k at the same n, so the GNN does not
learn only the edits that suit one density and negative count. The test
size gets a shorter run, because its purpose is to check that the learned
edits transfer, not to supply data.

The check that the budget is enough is in the logs: the score should still be
rising at the end of the run, and the improvements should continue to appear
through the run. A flat stretch alone is not enough to stop, because a flat
stretch can be followed by a large jump.

## Open points

- Whether the training budget should be checked by a rule on the gain per
  stretch of children, now that the search keeps every improvement.
- Whether the test size needs more than 100,000 children to show the learned
  edits transfer.
- Read `improvements.csv` with Python's `csv` module, not awk. The JSON
  columns contain commas, so a comma separator gives wrong columns.
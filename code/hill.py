"""The unguided hill-climbing search, which makes all the unguided data.

The search keeps one current graph. Each attempt draws one random move
(search.random_move: an edge first, then increase, decrease or flip,
with the k counter keeping k within 1 of its start), scores the child
with BFD, and keeps it only if its score is strictly higher.

A child is valid when BFD finds no negative cycle. The budget counts
valid children scored. Invalid children are logged but do not count. If
REDRAW_CAP invalid children come in a row, the run ends early and is
recorded as hitting the cap.

The result of a run is the best graph seen whose k equals the start's k
(the target), with its score. Because only strictly higher children are
kept, the current graph is always the best seen; but it may have k one
away from the target, so the best graph with k = target is tracked
separately. There is no forced last move: the run simply ends when the
budget is spent.

The guided search and the random-subset control will be added here
later; they need trained models.

Usage (from the project root, under caffeinate):
    caffeinate -is python code/hill.py N M K SEED BUDGET

Files written to runs/<prefix>_n<N>_m<M>_k<K>_seed<SEED>/:

- children.csv: one row per child tried, valid or not (see log_format).
- improvements.csv: one row per accepted child.
- final.json: the start, the counts, the result, the start graph and
  the best graph with k = target, and, for both graphs, the features
  from features.py plus each edge's slack. The features are saved for
  analysis and later work; the models are never given them.
"""

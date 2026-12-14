# Deciding the number of mutations

This note records how to choose the budget for the search: the number of
valid children made for each run. It lists the commands used so far, the
results they gave, and the open decision.

## Terms

- **Child**: a new graph made by changing one parent graph a little.
- **Valid child**: a child with at least n edges, where every vertex is
  reachable from vertex 0 and there is no negative cycle. Invalid children
  are discarded and do not count toward the budget.
- **Budget**: the number of valid children a run makes before it stops.
- **Best score**: the highest score of any graph in the grid at a given
  point in the run. It never goes down.
- **Gain**: the relative rise in the best score over one 10,000-child step.

## Commands

Run these from the project folder with the virtual environment active.

Run a search to a budget. If `state.json` exists, the run resumes from the
saved point. Otherwise it starts again from child 1 and overwrites the
folder's files.

    python search.py random N SEED BUDGET

Example:

    python search.py random 32 0 300000

Show the best score every 10,000 children:

    awk -F, '$1%10000==0 {print $1, $8}' runs/random_n32_seed0/progress.csv

Show the best score from 100,000 children onward:

    awk -F, '$1%10000==0 && $1>=100000 {print $1, $8}' runs/random_n32_seed0/progress.csv

The same check for n = 64. Extend the run first:

    python search.py random 64 0 400000
    awk -F, '$1%10000==0 && $1>=100000 {print $1, $8}' runs/random_n64_seed0/progress.csv

Official reference for the awk rules used above:
https://www.gnu.org/software/gawk/manual/

## Results so far (seed 0)

Best score at each budget.

| Children | n = 32 | n = 64 |
|---|---|---|
| 10,000 | 5,279 | 16,759 |
| 50,000 | 6,966 | 21,208 |
| 100,000 | 8,867 | 26,986 |
| 150,000 | 9,284 | 29,692 |
| 200,000 | 10,279 | 30,792 |
| 250,000 | 10,829 | 31,314 |
| 300,000 | 10,894 | 35,380 |

Gain per 10,000 children, n = 32:

- 100k to 200k: total 15.9%, with one 6% step.
- 200k to 300k: total 6.0%, with the largest step 2.7% at 210k.
- 240k to 300k: total 0.8%. Every step since 250k is under 0.25%.

Gain per 10,000 children, n = 64:

- 100k to 200k: total 14.1%, with a 20% step at 100k and a 7% step at 140k.
- 160k to 200k: steps 2.4%, 0.2%, 0.7%, 0.3%, 0.1%.
- 200k to 300k: total 14.9%. Three large steps: 2.7% at 270k, 2.7% at 280k,
  and 5.9% at 300k.
- 250k to 300k: total 13.0%, so the search has not settled at 300k.

## What the results suggest

- A budget of 100,000 children is not enough at n = 32. The best score
  was still rising by several percent per 10,000 children.
- The n = 32 search looks flat from about 250,000 to 300,000 children.
  A flat stretch was followed by a large jump earlier (around 20k to 30k),
  so flatness alone does not prove the search has settled.
- The n = 64 run is not flat at 200,000 or 300,000 children. Its needed
  budget is larger than n = 32's.
- Large jumps happen at unpredictable points, so the budget cannot be
  fixed from one flat stretch.

## Proposed rule (not yet decided)

Stop when the gain over the last 10,000 children is under 0.5% for three
steps in a row, and the run has at least 200,000 children. Under this
rule, n = 32 would stop around 260,000 to 280,000 children. The rule is
a proposal for discussion. It is not in the code.

## Open decisions

- Whether the budget should depend on n. The n = 512 run may need far more
  than 100,000 children.
- Whether to use a single rule for all sizes, or a fixed budget per size.
- Whether to run the n = 512 search at all, given how many children it
  would need.

# Discussion: changes to training, and the comparison with the unguided hill climb

## 1. What changed in training

**Before (sampled, pairwise).** For each parent, the training drew 64 of its
children, always including the accepted one. The model was trained so that,
for every pair in the sample with different gains, the better child scored
higher (a pairwise ranking loss).

**After (full set, softmax).** For each parent, the model scores every logged
child (valid and invalid). The target is the best child: the valid child with
the highest logged score, ties to the first in log order. The
loss is a softmax over the whole set, so the model is pushed to put the best
child at the top of the parent's full set.

```
Before                                      After
------                                      -----
parent G7: 1200 children                    parent G7: 1200 children
   |                                           |
   | draw 64, always include accepted          | no sampling: all 1200
   v                                           v
sample of 64                                full set of 1200
   |                                           |
   v                                           v
pairwise loss over all pairs                softmax loss, target = best child
   |                                           |
   v                                           v
one step                                    one step
```

Four changes follow:

1. **No sampling.** Large families count in proportion to their size. About
   17% of training sets hold 99% of all children, and sampling 64 gave those
   sets the same weight as one-child sets.
2. **No forced child.** The accepted child was special in the old training.
   It is the first improvement the random search kept, not the best child,
   so forcing it taught the model that arbitrary choice. The new target
   ignores `accepted` altogether.
3. **Target is the best child,** not every pair ordering. This is a stronger
   requirement than the search needs, but it asks the question the study
   asks: which edit makes this graph hardest to beat?
4. **The random baseline is now honest.** It is the true fraction of children
   that improve their parent, not 1/64 of a set with a forced improver.

## 2. What the unguided hill climb does

At each step it draws one random edit, scores it with BFD, and keeps it only
if the score rises. Every child is logged, valid or invalid. Its chain is the
sequence of accepted children, which is the data the models were trained on.

The hill climb is the baseline the models must beat. It spends its budget of
100,000 valid children at n = 64 and n = 128, and at n = 32 for training.

## 3. What the guided search does instead

At each step it draws 64 random edits, the trained model ranks them, and only
the top one is scored with BFD. It is accepted only if its score rises.

So the two searches differ in one thing: how the next edit is chosen. The
unguided search takes a random edit; the guided search takes the one the
model ranks highest from 64 random edits. Both use the same starting graph,
seed, budget, and rule for accepting a child.

The training changes above affect only the model. They do not change the
search.

## 4. The first matched comparison

One matched pair, n = 64, m = 128, k = 16, seed 0, GNN trained with the
full-set method (seed 0), budget 100,000 valid children:

| | Unguided (hill) | Guided (model picks from 64) |
|---|---|---|
| Final score | 12,958 | 5,766 |
| Accepted children | 187 | 40 |
| Invalid children | (see its children.csv) | 3,192 |

The guided search ended lower on this pair, and it accepted far fewer
children. d = (5,766 − 12,958) ÷ 12,958 ≈ −0.55.

## 5. What this does and does not tell us

**It is one pair.** The design's primary test needs all six starts at n = 64
and n = 128, both seeds, and Holm's correction. One pair is a warning, not a
result.

**The proxy and the search disagree on this pair.** The proxy said the model
picks improving children about 1.4 to 1.7 times as often as random, on the
logs of the random search. The guided search ended lower here. The likely
reason is the distribution shift already stated in the design: the model
learned on the graphs the random search visited, and a guided search moves to
graphs the model has not seen, where its picks may stop helping.

**Stalls matter for both searches.** The unguided chain on this pair made 187
improvements. Most chains stop improving before the budget ends, so a
guided search that stalls early is compared against an unguided search that
may also have stalled. The comparison should record the step at which each
search last improved, not only the final score.

**Invalid children cost budget.** The guided run made 3,192 invalid children,
which are logged but not counted. That is work the model chose and BFD
rejected. The rate should be reported for every guided run.

## 6. Checks before reading the primary result

1. Run the guided search for the other five n = 64 starts and both seeds, and
   compute d for each matched pair.
2. For each guided run, record its invalid rate and the step of its last
   improvement, next to the unguided run's.
3. Check whether the model's picks in the guided run are mostly invalid or
   valid but not improving, since the two point to different causes.
4. Apply the design's test (per-pair d, Wilcoxon, Holm) only once all pairs
   are complete.

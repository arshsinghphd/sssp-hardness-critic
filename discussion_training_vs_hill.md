# Discussion: the comparison with the unguided hill climb

## 1. The comparison

The unguided hill climb is the baseline. At each step it draws one random
edit, scores it with BFD, and keeps it only if the score rises.

The guided search differs in one thing. At each step it draws 64 random
edits, a trained model ranks them, and only the top one is scored with BFD.
It is kept only if its score rises.

Both use the same starting graph, seed, budget of 100,000 valid children, and
acceptance rule.

The model is trained on every logged child of each parent, with the best
child (highest valid gain) as the target, and parents with no valid child are
skipped. The search itself is unchanged: it draws 64 random edits at each step,
the model picks one, and only that one is scored. The comparison therefore
measures how well the model's choices, made from 64 fresh draws, compare with
the random choices of the unguided hill climb.

## 2. First matched pair

n = 64, m = 128, k = 16, seed 0. The guided run used the GNN trained with the
best-child target.

| | Unguided (hill) | Guided (model picks from 64) |
|---|---|---|
| Final score | 12,958 | 5,766 |
| Accepted children | 187 | 40 |
| Invalid children | (see its children.csv) | 3,192 |

d = (5,766 − 12,958) ÷ 12,958 ≈ −0.55.

## 3. Tests to decide whether this track is worth pursuing

The track is worth pursuing if the guided search, using the new model, ends
harder than the unguided search on matched pairs. The following tests decide
that, in order. A failure at an earlier test makes the later ones unnecessary.

1. **Matched pairs at n = 64.** Compute d for every start and seed. Is the
   median d above zero?
2. **Consistency.** Does the guided search win on most pairs, not just a few?
3. **Significance.** After Holm's correction across models, does the Wilcoxon
   test pass at n = 64?
4. **Stalls.** Do guided runs keep improving to the end of the budget, as
   unguided runs sometimes do not? Compare the step of last improvement.
5. **Invalid rate.** Is the guided run's invalid rate close to the unguided
   rate? A much higher rate means the model picks edits that break the graph.
6. **Transfer.** Does the sign of d at n = 128 match the sign at n = 64?
7. **Second model seed.** Does the result hold for a second training seed?

A result that passes tests 1 to 3 but fails 4 or 5 is a finding about the
search, not a success of the model.

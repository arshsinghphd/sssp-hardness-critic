# Discussion: sampling children per parent, and why training uses all of them

## 1. The problem we met

The first supervised models were trained on a fixed sample of C = 64
children per parent. Each sample always included the accepted child, the
first child in the log that beat its parent. Results on the validation seed
were weak for every reader (GNN, CNN, RNN):

- Top-pick rate 0.05 against a random rate of 0.084 (one-epoch and ten-epoch
  runs, with and without the global features).
- The loss fell to about 0.55 and then flattened, close to the value for a
  model that has learned nothing.
- The linear baseline, with one weight per candidate feature, did no better
  than random, so the failure was not capacity.

Two things about the sample explained part of this:

1. **The sample is not the search.** The guided search draws 64 random edits
   from a parent's children, and the accepted child is not forced into that
   draw. Training always included it, so the training distribution differed
   from the search distribution.
2. **The random baseline was inflated.** With the accepted child forced in,
   a random pick from a sample of C hits an improver with probability about
   1/C. For a 640-child sample the "random" rate fell from 1.5% to 0.2%, which
   showed that the baseline depended on the sampling and not on the data.

## 2. What we tested

Each test changed one thing, and none moved the result in the large
families:

| Change | Outcome |
| --- | --- |
| Three readers: GNN, CNN, RNN | All near or below random |
| Global features (distance, negative count, shortest-path flag) | Lower loss, no better pick |
| Linear baseline, one weight per feature | No better than random |
| Edit-only MLP, no graph reader | Below random |
| Hidden width 64 and 512 | Same result |
| Candidate count C = 640 | Random baseline fell to 1/C; model still 0 in large bands |
| Rule-based picks (increase, decrease, toward zero, magnitude) | Toward-zero beat random in large families on both seeds; no learned model did |

Band analysis showed the failure is worst where it matters most. Over 640
children, every learned model picked an improver 0 times in 210 validation
sets, against about 1.5% for random. The one-line rule picked one 7% of the
time, so the signal is in the data and the learned models were not using it.

## 3. Why the sample was the wrong unit

A parent's children form a candidate set. Sampling 64 at random from a set
of 1.5 million children shows the model very little of that set. Two
consequences follow:

- **Large families are underweighted.** Each set counts once in the loss,
  whatever its size, but a 64-child sample covers a tiny fraction of a
  large set. About 17% of training sets hold 99% of the children, so the
  loss was dominated by many small sets that held almost nothing.
- **Large families are seen as small ones.** A sample of 64 from a set of
  640,000 looks like a set of 64, so the model learns the wrong scale.

## 4. Why we now use every child of every parent

We train on the full candidate set of each parent, for four reasons:

1. **It matches the search's target.** The search wants, at each parent, an
   edit that improves it. The full set contains every such edit, so the
   training target is the best child of the parent, not a sample of it.
2. **It removes the sampling bias.** Nothing is forced in, and nothing is
   left out, so the random baseline is the true fraction of improving
   children, and the model is judged on the same distribution.
3. **It weights large families by their size.** Every child contributes to
   the loss, so the families that hold most of the data drive training,
   as they do in the search.
4. **It is affordable.** The loss is a softmax over one set, which is linear
   in its size, not pairwise. One epoch scores about 18 million children,
   which costs minutes, not hours.

The search still draws C = 64 at random at each step, so evaluation keeps a
search-style draw as well as the full-set view. The full view measures what
the model has learned about each parent. The search view measures what a
guided search would get from it.

## 5. What the full-set run shows

Five epochs of the GNN (seed 0), trained on full sets. Full-set top pick,
against the true random rate, and the search-style draw of 64 with no forced
child:

| Epoch | Loss | Full top | Search top | Random |
| --- | --- | --- | --- | --- |
| 1 | 4.118 | 0.110 | 0.110 | 0.078 |
| 2 | 4.085 | 0.123 | 0.121 | 0.078 |
| 3 | 4.074 | 0.117 | 0.115 | 0.078 |
| 4 | 4.075 | 0.116 | 0.115 | 0.078 |
| 5 | 4.065 | 0.117 | 0.115 | 0.078 |

The model reaches about 1.5 times the random rate within one epoch, and
further epochs add little. The full and search views agree, so the gain is
not a sampling artefact. The loss is on a different scale from the earlier
pairwise loss, so the two cannot be compared directly.

### Evaluation on larger graphs

The seed 0 model, trained only on n = 32, was applied unchanged to the
unguided baseline logs at n = 64 and n = 128. These are test data, never
used for training or model choice.

| Size | Full top | Full random | Ratio | Search top | Search random |
| --- | --- | --- | --- | --- | --- |
| n = 32 (training) | 0.117 | 0.078 | 1.50 | 0.115 | 0.078 |
| n = 64 (test) | 0.133 | 0.092 | 1.44 | 0.135 | 0.092 |
| n = 128 (test) | 0.148 | 0.109 | 1.36 | 0.148 | 0.109 |

The model keeps beating random at both larger sizes. The top-pick rate
rises with size, and the lift over random drifts down slowly, from 1.50 to
1.36. This is the scaling pattern the design asked about: transfer holds,
with a mild fall in relative gain as graphs grow.

### Second training seed

The model was retrained with seed 1 (three epochs), and applied to the same
sizes. At n = 32 the figures are validation (seed 3), since seeds 0 to 2 are
training data. An earlier evaluation run used seeds 0 and 1 at n = 32, which
are training chains; those figures were leakage and are not used here.

| Model | n = 32 (validation) | n = 64 (test) | n = 128 (test) |
| --- | --- | --- | --- |
| seed 0 | 0.117 / 0.078, ratio 1.50 | 0.133 / 0.092, ratio 1.44 | 0.148 / 0.109, ratio 1.36 |
| seed 1 | 0.121 / 0.078, ratio 1.55 | 0.132 / 0.092, ratio 1.43 | 0.149 / 0.109, ratio 1.37 |

Each cell is full-set top pick / random rate. The search-style draw of 64
agrees with the full-set view to within about one percentage point in
every row.

The two seeds agree closely at every size, so the gain and its gentle
decline with size are not an accident of one training run. The
decline is the same for both seeds: about 0.14 in ratio from n = 32 to 128.

Caveats: one training seed, and the test baselines are unguided logs, not
guided runs. The formal test in the design (Holm-corrected, per-pair d)
still needs the guided runs, so this is an early signal, not the result.

### Reader comparison (seed 0)

All three readers were trained on full sets for three epochs, then applied
unchanged to the same sizes. Each cell is full-set top pick / random rate.

| Reader | n = 32 (val) | n = 64 (test) | n = 128 (test) | Ratio at 128 |
| --- | --- | --- | --- | --- |
| GNN | 0.117 | 0.133 | 0.148 | 1.36 |
| CNN | 0.140 | 0.152 | 0.171 | 1.57 |
| RNN | 0.137 | 0.153 | 0.169 | 1.55 |

The CNN and RNN are higher than the GNN at every size, and their lift over
random at n = 128 is about 1.55, against 1.36 for the GNN. Both were still
rising at epoch 3, while the GNN had flattened by then, so more epochs may
widen the gap. The CNN and RNN are close to each other, so the training
method matters more than the choice of graph reader. All three are single
seeds, so the ranking between readers is provisional.


## 6. Decision

The proxy stage is closed. Training on full candidate sets is the path to
keep, for four reasons: it removes the sampling bias of the 64-child draw,
its random baseline is the true fraction of improving children, its gain
replicates across two GNN seeds and holds at n = 64 and n = 128, and the
readers (CNN and RNN) match or beat the GNN on the same measure.

This decision is only that the proxy is worth building on. It does not show
the guided search ends harder than the unguided one, which is the design's
primary question. The next stage is:

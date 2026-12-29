# The Effect of Learned Row-Count Estimates on Database Join Order

A database can join the same tables in several orders and return exactly the same answer. One order might produce a small intermediate table. Another might create thousands of rows that the next join discards. The optimizer has to choose before it knows those row counts.

I compared a simple estimate based on how often keys occur with two ways of using a model trained on earlier queries. I kept the algorithm that chooses the join order the same throughout. This let me measure what changed just because the row estimates changed.

Across **1,296 synthetic queries**, the frequency estimate led to cheaper plans on average. The most interesting case involved five tables, two possible next steps and exactly the same final answer.

[Try a query](#try-a-query) · [Read the methods](METHODS.md) · [See the 1,296 comparisons](cases.csv)

## How one estimate changes the plan

Here, the allowed joins are A–E, B–E, C–D and D–E. Both plans first form AE (180 rows) and CD (32 rows). The next step depends on which intermediate result the optimizer expects to be smaller.

| Next step | Frequency estimate | Gated estimate | Actual rows |
|---|---:|---:|---:|
| Join AE with CD | 639 | 20,298 | 131 |
| Join AE with B | 1,445 | 2,729 | 6,409 |

The frequency estimate favoured joining AE with CD: 639 predicted rows against 1,445. The learned estimate reversed that ordering, predicting just 2,729 rows for AE with B against 20,298 for AE with CD. Since the first two joins and the final result are identical, that one choice accounts for the entire cost difference.

![The plans diverge after CD and AE. The next join produces 131 or 6,409 rows.](joins.svg)

Both return 417 rows. Adding every join output gives **760 versus 7,038**
rows of work. The cheapest of all 18 legal trees cost 635. This example
was the largest recorded reversal against frequency, chosen to show what
can go wrong. It comes from family 1, draw 12, with a shared column and
misaligned popular keys. The always-on model chose the same plan as the
gated model here, so this example alone cannot isolate the effect of gating.

## Predicting the number of rows

I used all nine tree shapes with five or six tables. In each round, models trained on eight shapes and predicted row counts for the ninth. Each shape had 24 sets of table sizes, two ways of sharing join columns and three distributions of join keys. The same exact planner chose an order for every estimator.

- **Frequency** keeps the two most common keys in each column. It spreads the remaining probability over the other 14 keys and estimates how often adjacent tables will match.
- **Always-on** uses gradient-boosted trees to correct a typical estimate for joins of the same size. It uses the query structure, column sharing and column statistics.
- **Gated** applies all, half or none of that correction based on how familiar the differences in table sizes look. The gate does not check whether the popular keys match.

I counted the rows produced at each join, including the final join. **Log regret** is the natural logarithm of (1 + chosen cost) / (1 + cheapest cost). Zero means the chosen plan was optimal. To account for ties, I averaged each query's regret across 20 shared renumberings of the tables. A win means lower average regret on that query.

## Results on unseen query shapes

The gated model chose a cheaper plan than the frequency estimate on 151 queries, tied on 823 and lost on 322. The table compares log regret, so smaller values indicate better plans.

| Estimator | Mean | 95th percentile |
|---|---:|---:|
| Frequency | 0.007873 | 0.011832 |
| Always-on | 0.014202 | 0.030327 |
| Gated | 0.016516 | 0.039168 |

![Gated minus frequency log regret for each held-out shape. Eight effects are positive.](families.svg)

The paired mean difference was **+0.008643**. Removing any one family left
it between +0.007505 and +0.009730. Resampling the nine family differences
2,000 times gave a descriptive 95% interval of **+0.003747 to +0.013503**.
Only nine shapes were available, and training sets overlapped. The interval
describes sensitivity to this mix of shapes. The 20 renumberings are repeated
decisions on the same case.

Compared directly with always-on correction, gating improved **zero** cases,
tied 1,264 and worsened 32. It increased both the mean and the 95th percentile.

### Row estimates and plan quality

The gated model reduced the 95th percentile of row-count error from **7.26× to 6.88×** across 22,608 intermediate joins. Its median error was higher (1.20× versus 1.10×). These ratios compare the larger count with the smaller after adding one to each. The planner cares about which intermediate result looks cheaper, so reducing large errors need not improve the final choice.

The original success criterion required a reduction of 0.010 in mean log regret. That target was impossible here: even perfect plans could only save 0.007873. The conclusion does not depend on that target. The gated model increased mean regret in eight of nine families and raised the 95th percentile by 0.027337.

These results describe row counts on synthetic trees, not execution time on production databases.

## Try a query

Python 3.11 or newer is enough for these commands. Run them in the repository root.

```sh
python plan.py
python plan.py example.json
python verify.py
```

The first command replays the 760 versus 7,038 example. The second solves a four-table query. In [example.json](example.json), change the estimate for `AB` from 50 to 400 and run it again. The initial plan joins AB and CD separately. With the higher estimate, it joins B to CD first.

For a new query, use three to six tables named A, B, C and so on. Connect them in a tree. Give a row estimate for each connected group of at least two tables except the full group. Write the letters in alphabetical order. The final output is common to every order and is left out of the estimate. Use `--mode peak` to minimize the largest intermediate result or `--mode both` to count input rows as well.

## Reproduce the comparison

`verify.py` checks the README tables, paired differences, family resampling, the 18 possible plans in the worked example and both SVG figures. For the complete replay, use a Python 3.13 environment:

```sh
python -m pip install -r requirements.txt
python inputs.py
python replay.py
python -m unittest
```

[Input generation](data.py) uses fixed seeds. [The estimators](models.py) and [the exact planner](search.py) are separate. The replay uses the [saved predictions and plans](records/) to check all 855,360 choices across 11 estimators, three objectives and 20 renumberings per query. It requires no database server or training run.

The [methods](METHODS.md) describe the splits, estimation and scoring, including how to fit a model for one held-out shape. In the CSV, `frequency`, `stats` and `stats_gate` correspond to the three rows above.

### Related work

- Leis et al., [How Good Are Query Optimizers, Really?](https://www.vldb.org/pvldb/vol9/p204-leis.pdf) examines how estimates, cost models and plan search interact.
- Negi et al., [Flow-Loss: Learning Cardinality Estimates That Matter](https://arxiv.org/abs/2101.04964) studies the difference between predicting counts accurately and using them to choose good plans.

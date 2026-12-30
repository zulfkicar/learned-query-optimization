# The Effect of Learned Row-Count Estimates on Database Join Order

A database can join the same tables in several orders and return exactly the same answer. One order might produce a small intermediate table. Another might create thousands of rows that the next join discards. The optimizer has to choose before it knows those row counts.

For example, a retailer wants every invoice line containing `MUG` in the product description. With the [same SQL query](retail/purchases.sql), it makes sense to start with customers in France but with products in the UK. The difference comes from how many rows survive each filter.

I compared a simple estimate based on how often keys occur with two ways of using a model trained on earlier queries. I kept the algorithm that chooses the join order the same throughout. This let me measure what changed just because the row estimates changed.

Across **1,296 synthetic queries**, the frequency estimate led to cheaper plans on average. Learning helped on **2,078 generated searches over real purchases**, but almost all of the saving came from queries that returned nothing. On a later test of popular items, a single search reversed the result.

[Run the SQLite example](#a-purchase-query-in-sqlite) · [Retail results](retail/results.md) · [Repeated searches](#repeating-the-searches-in-later-weeks) · [Try a query](#try-a-query) · [Synthetic methods](METHODS.md) · [See the 1,296 comparisons](cases.csv)

## A purchase query in SQLite

Run `python -m retail` from the repository root with Python 3.11 or later. It builds a temporary SQLite database from a week of [UCI Online Retail](https://doi.org/10.24432/C5BW33) transactions and checks five ways of joining customers, invoices, invoice lines and products. No downloads or additional packages are required.

| Customer country | Customers first | Products first | Matching invoice lines |
|---|---:|---:|---:|
| France | **8 + 170 + 8 = 186** | 193 + 193 + 8 = 394 | 8 |
| United Kingdom | 454 + 8,814 + 179 = 9,447 | **193 + 193 + 179 = 565** | 179 |

For France, eight invoices lead to 170 lines. Just eight of those lines match the search. For the UK, starting with customers means carrying 8,814 lines into the last join. Starting with products narrows the search to 193 lines across all countries.

The totals count rows produced by three joins, including the final answer. They don't measure elapsed time. The [walkthrough](retail/README.md) includes all five orders, SQLite’s own plan and a search for `CANDLE` where the planner makes the wrong choice.

## Learning from earlier purchases

How many lines will the matching products account for? I trained a small
gradient-boosted model to correct that one estimate. It saw 1,134 distinct
description filters from 6–12 December 2010. I then generated searches for
88 new terms on three weekly databases from 10–30 January 2011. I paired
each term with every country in its week. The purchases are real. The
searches are not a log of what customers typed.

All four estimators used the [same planner](plan.py) and the same five
orders. The frequency estimate keeps the 32 most frequent keys in each of
two columns and assigns the rest their average frequency. Log tail changes
the product average to a mean on the log scale. The model instead learns a
correction from the December joins.

| Estimate | Optimal searches | Extra rows in total | Mean log regret |
|---|---:|---:|---:|
| Uniform | 1,712 (82.39%) | 838 | 0.06665 |
| Frequency | 1,746 (84.02%) | 744 | 0.05606 |
| Log tail | 1,869 (89.94%) | 545 | 0.03046 |
| Learned | 1,901 (91.48%) | 509 | 0.02388 |

Learning saved 235 rows relative to frequency. **226 of those came from
empty searches**, which made up 1,891 of the 2,078 cases. On the 187
nonempty searches, learning added 29 rows above the minimum, frequency
38 and uniform just 24. All four missed the same worst case: for
`NUMBER` in the Netherlands in the first week, they produced 80 rows
instead of 29 and returned no lines.

The difference in mean log regret was −0.03218 against frequency and
−0.00658 against log tail. Resampling whole terms gave 95% intervals of
[−0.03895, −0.02507] and [−0.00900, −0.00409]. Against log tail the
difference in *absolute* rows was only 36 across all searches, and the
interval for the mean row difference included zero. These are logical row
counts, not timings.

[Results by week, answer and country size](retail/results.md) ·
[Split and features](retail/PROTOCOL.md) ·
[Reproduce the retail study](retail/README.md#reproduce-the-learned-comparison)

## Repeating the searches in later weeks

An analyst might rerun last month’s searches. I kept the December model
and made two lists using only January purchases. The first contains
country and term pairs that had returned at least one invoice line in
the earlier test. The second takes ten terms per country by the number of
distinct invoices they matched.

I ran each list once a week from 7 February to 6 March 2011. When a country
or product filter was empty, the database could return an empty answer
without choosing a join order. Those cases are in **Scheduled** but not
**Planned**.

| List | Scheduled | Planned | Cheaper with learning | Same cost | Costlier with learning | Net rows saved |
|---|---:|---:|---:|---:|---:|---:|
| Previously successful searches | 492 | 247 | 6 | 237 | 4 | −15 |
| Popular terms | 800 | 430 | 5 | 420 | 5 | +126 |

![Ten popular searches changed cost. Finland and HEARTS saved 141 rows, more than the net saving of 126. The other 420 plan costs tied.](retail/impact.svg)

In the last week, `HEARTS` in Finland returned no invoice lines. The
frequency estimate led to a plan that produced 195 rows along the way.
The learned estimate led to one that produced 54. Without that single
search, the model would have cost 15 extra rows on the popular list.
Neither list shows a consistent advantage across terms.

[All 20 cost differences](retail/impact.csv) · [How I formed and tested the lists](retail/REPEATS.md) · [Reproduce the figure](retail/README.md#replaying-the-watch-list)

## How one estimate changes the plan

The synthetic study asks a different question: can a model trained on one
set of table relationships pick good plans on a new shape? It uses separate
models and data.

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

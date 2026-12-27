# Estimating row counts and comparing join plans

[Overview](README.md) · [Query-level results](cases.csv) · [Detailed results](records/results.json)

## Query design

Each vertex is a table. Each edge requires two columns to have equal keys. The nine families cover all tree shapes on five or six vertices. A fork's numbers give the lengths of the branches from its hub. The identifiers use the order in [data.py](data.py), where each tree is assigned its smallest adjacency string over all table renumberings.

| ID | Shape | Edges |
|---|---|---|
| 0 | Five-table star | AE BE CE DE |
| 1 | Fork (2, 1, 1) | AE BE CD DE |
| 2 | Five-table path | AE BD CD CE |
| 3 | Six-table star | AF BF CF DF EF |
| 4 | Fork (2, 1, 1, 1) | AF BF CF DE EF |
| 5 | Two adjacent hubs | AF BF CE DE EF |
| 6 | Fork (3, 1, 1) | AF BF CE DE DF |
| 7 | Fork (2, 2, 1) | AF BE CD DF EF |
| 8 | Six-table path | AF BE CD CF DE |

For each shape I drew 24 sets of table sizes. Each table had 48, 96 or 192 rows. With **shared** columns, every incident edge uses the same column in a table. With **split** columns, each neighbor has its own column. The first column is paired across the two versions.

Keys start uniform on 1–16. For the aligned condition I replaced half the positions in every column with key 1. In the misaligned condition, adjacent tables favor different keys (1 and 2). The 24 draws, two schemas and three key distributions give 144 queries per family. They are controlled variations, not 144 independent workloads.

`inputs.py` regenerates the tables from seed 100000 + 1000 × family + draw and checks their fingerprints. The training set for each round contains 1,152 queries. The other 144 queries come from one unseen shape. A query and all its joins stay together.

## Row counts

For each connected group of tables, I counted all matches, including duplicates. In SQLite, each branch reports how many matches it contributes for each key. The parent multiplies these counts for a row, then sums over its rows. A Python implementation starts at the opposite end of the table numbering and counts matching rows recursively. They agreed on all 31,248 counts. Tests also compare both methods with literal SQL joins on smaller tables.

There are **22,608** intermediate joins, excluding single tables and the final result. The models estimate only these intermediate sizes. The final row count is the same for all legal plans.

## Estimators

The five controls use the largest input, a median correction to that input, the number of distinct keys, a top-two frequency summary or a uniform distribution. For the frequency rule, the estimated join size is the product of the table sizes times the product of the match probabilities on the edges. For one edge, sum the products of the two endpoint probabilities for each key. Only the top two keys retain their measured frequencies.

The learned estimates use three nested sets of features:

1. **Graph:** number of tables and edges, degree information, log table sizes and size differences across edges.
2. **Schema:** also count how many join columns there are and how often each is reused.
3. **Statistics:** also include column summaries such as distinct keys, entropy and top frequencies, plus estimates of overlap on each edge.

Each intermediate join receives weight one divided by the number of intermediate joins in its query. The baseline adds a weighted median offset to the log of one plus the largest table size. For each training family I computed that offset using the other training families, then fitted the residuals with 80 depth-three gradient-boosted trees, absolute loss, learning rate 0.05 and seed 42. The final offsets use all eight training families. No test-family counts enter fitting.

The gate checks the range of log table sizes and the largest absolute size difference across an edge. Each check passes within the training 5th–95th percentiles for that join size. Passing both uses the full correction, passing one uses half, and passing neither keeps the baseline. Two-table joins use the range check alone. The estimates are rounded to integers and bounded by zero and the product of the table sizes.

## Planning and scoring

[The planner](search.py) tries every division of a connected group into two connected children. It saves the minimum cost and all equally good splits. A second algorithm merges adjacent groups in every possible order to check the minimum. The [replay](replay.py) checks saved choices independently by enumerating permutations of the tree edges.

Let **I** be the sum of intermediate counts, **R** the final count, and **L** the sum of table sizes. The output cost is I + R. Counting inputs too gives L + 2I + R. Peak cost is the largest intermediate count, excluding the final result. None measures elapsed time or memory.

Tied estimates can lead to different actual costs. I used 20 shared renumberings for each query. At a tie I picked the smallest renumbered child mask containing the lowest bit in the group. I averaged log regret across the renumberings before comparing queries. The 2,000 resamples use paired differences at the family level (seed 43).

## Results for all eleven estimators

Each pair of columns shows the mean and 95th percentile of query-level log regret. Lower values are better.

| Rule | Output mean | Output p95 | Both mean | Both p95 | Peak mean | Peak p95 |
|:---|---:|---:|---:|---:|---:|---:|
| Largest input | 0.054203 | 0.172954 | 0.092293 | 0.287581 | 1.886756 | 4.733165 |
| Median offset | 0.021045 | 0.071024 | 0.030647 | 0.124817 | 0.224868 | 0.953774 |
| Distinct keys | 0.011265 | 0.027724 | 0.015517 | 0.049070 | 0.086072 | 0.567891 |
| Top-two frequency | 0.007873 | 0.011832 | 0.010850 | 0.021071 | 0.056807 | 0.298509 |
| Uniform keys | 0.009330 | 0.027123 | 0.013087 | 0.045349 | 0.086702 | 0.523176 |
| Graph | 0.014959 | 0.035049 | 0.020436 | 0.061744 | 0.095129 | 0.549786 |
| Graph, gated | 0.016935 | 0.043353 | 0.023783 | 0.077989 | 0.120537 | 0.777192 |
| Schema | 0.014451 | 0.033553 | 0.019660 | 0.058273 | 0.089485 | 0.523176 |
| Schema, gated | 0.015742 | 0.036193 | 0.021842 | 0.063407 | 0.101565 | 0.693689 |
| Statistics | 0.014202 | 0.030327 | 0.019280 | 0.055811 | 0.091777 | 0.638445 |
| Statistics, gated | 0.016516 | 0.039168 | 0.022739 | 0.068422 | 0.139110 | 0.888990 |

## Working with the records

In the [records](records/) directory, compressed files contain JSON, not serialized Python objects. A subset ID is the sum of powers of two for its tables: A = 1, B = 2, C = 4 and so on. A plan ID indexes the sorted list of legal sets of intermediate subsets, starting at zero. The stored plan and prediction checksums are in [sealed.json](records/sealed.json).

To inspect how a model is fitted for family 1, the example below uses labels from the other eight families only. The standard replay reads the saved predictions instead of retraining.

```python
from inputs import verify_inputs, training_records
from models import features, fit, predict

queries = verify_inputs()
fitted = fit(training_records(queries, held=1))
case = queries[1, 12, "shared", "misaligned"]
estimates, gates = predict(features(case), fitted)
print(estimates["frequency"][29], estimates["stats_gate"][29])  # ACDE
```

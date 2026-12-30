# Join order on later purchases

2,078 generated country and term searches, 88 distinct held-out terms, three January 2011 weeks. The unit is a join output row, including the final answer.

| Estimate | Optimal | Total extra | Mean extra | P95 extra | Max extra | Mean log regret |
|---|---:|---:|---:|---:|---:|---:|
| Uniform | 82.39% | 838 | 0.40 | 2 | 51 | 0.06665 |
| Frequency | 84.02% | 744 | 0.36 | 2 | 51 | 0.05606 |
| Log tail | 89.94% | 545 | 0.26 | 1 | 51 | 0.03046 |
| Learned | 91.48% | 509 | 0.24 | 1 | 51 | 0.02388 |

## Learned versus frequency

The last column is the paired difference in mean log regret (learned minus frequency) with a 95% interval from 2,000 resamples of whole terms. Negative values favour learning. Each pair of percentages or means shows frequency first, then learned.

| Searches | Queries | Terms | Optimal (%) | Mean extra rows | Log regret difference [95%] |
|---|---:|---:|---:|---:|---:|
| All | 2,078 | 88 | 84.0 / 91.5 | 0.36 / 0.24 | -0.03218 [-0.03895, -0.02507] |
| empty | 1,891 | 88 | 83.0 / 90.9 | 0.37 / 0.25 | -0.03473 [-0.04204, -0.02707] |
| nonempty | 187 | 88 | 94.7 / 97.3 | 0.20 / 0.16 | -0.00638 [-0.01379, -0.00079] |
| 1 customer | 1,312 | 88 | 90.4 / 94.9 | 0.32 / 0.26 | -0.01948 [-0.02444, -0.01437] |
| 2-9 customers | 509 | 88 | 60.1 / 78.8 | 0.61 / 0.32 | -0.08098 [-0.10073, -0.06097] |
| 10+ customers | 257 | 88 | 98.8 / 99.2 | 0.03 / 0.02 | -0.00037 [-0.00116, +0.00000] |
| 2011-01-10 | 480 | 48 | 83.3 / 96.0 | 0.51 / 0.31 | -0.05568 [-0.06893, -0.04037] |
| 2011-01-17 | 663 | 51 | 75.6 / 85.4 | 0.38 / 0.22 | -0.04195 [-0.05354, -0.03062] |
| 2011-01-24 | 935 | 55 | 90.4 / 93.5 | 0.26 / 0.22 | -0.01318 [-0.01747, -0.00889] |

Dates identify week starts. Country size counts customers that week. Empty searches still produce intermediate rows. Resampling describes sensitivity to the observed words, not uncertainty about another retailer.

[Protocol](PROTOCOL.md) · [Full summaries and worst searches](results.json)

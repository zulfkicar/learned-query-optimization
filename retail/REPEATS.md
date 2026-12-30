# Repeating January purchase searches

## Protocol fixed before inspecting the replay weeks

Do the savings over frequency still come mainly from empty answers when a
search has a purchase history? These are generated searches on [UCI Online
Retail](https://doi.org/10.24432/C5BW33), not recorded requests.

- **Watch list.** Take the union of country–term pairs with at least one
  answer in the original novel-term grid of 10–16, 17–23 and 24–30 January
  2011. Count a pair once even if it returned lines in several weeks.
- **High volume.** Pool those three catalogues. Take every eligible word
  (at least four ASCII letters) and apply the original literal substring
  filter. Collapse identical sets of (stock code, trimmed description)
  across the pooled catalogue, keeping the alphabetically first alias.
  For each country take ten terms by descending number of distinct matching
  invoices, then alphabetically. Multiple lines or matching listings on one
  invoice count once. Allow December vocabulary and report overlap.
- Freeze both lists. Schedule each pair once in each week starting 7, 14,
  21 and 28 February, ending 6 March 2011. No replacements or re-ranking.
  A missing country, missing listing match or both is a short-circuit:
  report it in scheduled counts only, never as an optimal choice or tie.
  Otherwise all four methods plan the same query, even if its answer is
  empty. Keep the two series separate even where pairs coincide.
- Reconstruct the [original December fit](PROTOCOL.md) once per run. No
  later training, tuning or new features. Use the unchanged four estimators,
  five trees and tie rule. Hash all choices before scoring. Check literal
  SQLite counts on every scheduled search, plus all five materialized trees
  against ordered reference rows for representative planned searches.
- Compare total and maximum extra join rows, optimal counts and mean log
  regret on **planned** searches, overall, by answer and by week. Count
  learned wins/ties/losses against each baseline. Decompose frequency minus
  learned rows into empty and nonempty contributions. For uncertainty use
  2,000 paired whole-term resamples (seed 43), retaining countries and weeks.
  Illustrate the largest absolute learned–frequency cost difference.

## Results

The watch list showed **no net saving** over frequency. Learning added five
rows on empty answers and ten on nonempty ones. On high-volume searches,
108 of the 126 rows saved came from empty answers. A single search saved
141 rows. Without it, learning would have added 15 rows in that series too.

The watch list reduced 187 January hits to 123 pairs. The second list had
200 pairs across 20 countries, from 1,240 words and 1,158 distinct filters.
All selected pairs had at least one invoice. The lists shared no pairs.
None of the 88 watch terms occurred in December's vocabulary, compared with
92 of 94 high-volume terms. The latter tests repeat demand, not new words.

| Series | Scheduled | Country missing only | Listing missing only | Both missing | Planned | Empty | Nonempty |
|---|---:|---:|---:|---:|---:|---:|---:|
| Watch | 492 | 30 | 200 | 15 | 247 | 91 | 156 |
| High volume | 800 | 367 | 0 | 3 | 430 | 152 | 278 |

Empty and nonempty partition the planned searches. Missing inputs account
for the other 615 searches. The comparison below counts extra logical join
rows over the cheapest tree, including ties for optimal. W/T/L compares
learned with the method on that row.

| Series | Estimate | Optimal | Extra | Maximum | Mean log regret | W/T/L |
|---|---|---:|---:|---:|---:|---:|
| Watch | Uniform | 216 | 103 | 14 | 0.04375 | 14/225/8 |
| | Frequency | 220 | 169 | 54 | 0.03458 | 6/237/4 |
| | Log tail | 220 | 171 | 54 | 0.03257 | 4/241/2 |
| | Learned | 222 | 184 | 54 | 0.03183 | — |
| High volume | Uniform | 386 | 2,107 | 185 | 0.04521 | 18/402/10 |
| | Frequency | 394 | 1,219 | 143 | 0.03149 | 5/420/5 |
| | Log tail | 389 | 1,360 | 143 | 0.03245 | 7/421/2 |
| | Learned | 394 | 1,093 | 143 | 0.02876 | — |

| Week starting | Watch planned | Rows saved vs frequency | High volume planned | Rows saved vs frequency |
|---|---:|---:|---:|---:|
| 7 Feb | 49 | −2 | 90 | −64 |
| 14 Feb | 66 | +5 | 100 | +42 |
| 21 Feb | 64 | 0 | 110 | −18 |
| 28 Feb | 68 | −18 | 130 | +166 |

**Finland, HEARTS, 28 February week.** Both methods expected 42 lines from
Finnish invoices. Frequency expected 43 lines matching HEARTS, so it chose
the country side first. Those two joins actually produced 2 + 193 rows.
Learning estimated 39 matching lines, so it built the two ends separately:
2 + 52 rows. Log tail made the same choice. All five orders returned no
lines. The largest watch reversal went the other way: for EIRE and SONG
that week, learning produced 27 rows instead of 17, including one final line.

The 95% term-resampling intervals for learned minus frequency mean extra
rows were [−0.071, +0.258] on watch and [−1.123, +0.193] on high volume.
Only 66 and 75 terms respectively reached planning. These intervals describe
the mix of terms, not variation across retailers or future months. Each pair
was repeated equally, regardless of January volume. The counts say nothing
about elapsed time.

## Reproduction

From the repository root with the existing requirements and original UCI ZIP:

```sh
python -m retail.repeats /path/to/online+retail.zip --check
python -m unittest test_repeats
```

Without the flag the [script](repeats.py) prints JSON. It checks the
[frozen list hashes](repeat_lists.json), all 1,292 reference searches and
80 materialized trees (one largest absolute difference per week, series
and answer class). The flag also verifies the January decisions, distinct
invoice counts and [saved summaries](repeats.json), including all weekly
comparisons. No purchase records are exported.

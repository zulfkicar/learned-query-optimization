# Can a learned listing estimate improve a purchase query?

Design fixed before fitting. The development week was already inspected with
the uniform estimator. These are generated searches, not a record of user
queries. The unit of cost is one logical output row of a join.

## Data and split

Use the pinned UCI Online Retail archive, the filters and listing definition in
[build.py](build.py) and a separate in-memory [database](schema.sql) per week.
Check the 6–12 December 2010 extract against the bundled tables. Fit on that
week alone. Test on 10–16, 17–23 and 24–30 January 2011, three consecutive
Monday–Sunday weeks after the holiday period. Keep duplicate lines. No
validation set, model selection, updates between weeks or plan-level splits.

1. Use distinct whitespace-separated words in SQLite uppercased descriptions,
   restricted to ASCII letters, length at least four. Evaluate *literal
   substrings* with SQLite's `instr(upper(description), upper(:term)) > 0`.
   Retain the shortest, then alphabetically first, word per identical set of
   matching listing IDs within a week. Use one training example per distinct
   December set, not one per country or candidate tree.
2. Generate January terms separately on each week's product table. Exclude
   any string found as a substring anywhere in the development descriptions
   and any string containing a development word. Also exclude any match set
   identical to a nonempty development-word filter on the current catalogue,
   using **all** original development words, even aliases. Then collapse
   identical surviving sets as above. Do not compare local IDs across weeks.
3. Cross each retained term with every country present that week. Keep zero
   answers. A term can recur across test weeks. This split targets novel
   vocabulary, not new customers, independent products or typical traffic.

## Estimates and planner

A = customers in the country, B = invoices, C = lines, D = matching listings.
Use the weekly table sizes, exact filtered leaves and single-column statistics
available before the joins. Never pass customer, invoice, listing, country,
term or week identifiers to the model. Never use joined January counts to
compute features or choose plans.

- **Uniform:** use the example's estimates. Multiply the fraction of customers
  by the numbers of invoices and lines for AB and ABC. Multiply the fraction
  of listings by the line count for CD.
- **Frequency:** keep the top 32 keys by count (ties by ascending local ID)
  for invoice customer and line product separately. Sum known counts for
  matched keys and give each other matched key the column's remaining mean
  frequency. Use this for AB and CD. Estimate ABC as unrounded AB times
  lines per invoice.
- **Log tail:** same, but for CD use exp(mean(log(1 + count))) − 1 per
  unlisted key in place of the arithmetic tail mean. This checks whether
  simply discounting skewed frequencies helps.
- **Learned:** change only frequency's CD. Fit squared-error gradient boosting
  (60 trees, depth 2, minimum leaf 20, rate 0.05, seed 42) to
  log(1 + measured CD) − log(1 + frequency CD), using an actual December
  lines–products join. Inputs: log1p matched listings, top-key hits, known
  mass and frequency CD; term length, mean description length, mean word
  count, fraction matching as a whole word and fraction of distinct stock
  codes among matched listings. Add the prediction on the log scale and
  invert. Respect the known mass and at least one line per remaining listing;
  if all keys are known keep their exact sum. No fitting on the final answer.

Use unrounded estimates until the planner boundary, then round to nearest
integer (ties to even). BC always has the size of C and BCD the estimate of
CD. Use [plan.solve](../plan.py) with the output objective and its existing
tie rule throughout. Bind all holdout choices and hash them before reading
any holdout join labels. No change to the synthetic comparison.

## Checks and reporting

Use SQLite joins for AB, BC, CD, ABC, BCD and the final answer. Group by
country and/or listing where possible and sum over matching listings.
Check key integrity, totals and the foreign-key equalities. Enumerate each
query's five costs from the two proper joins plus the common final answer.
On the smallest and largest listing filters per week (alphabetical ties),
for every country, also run all five materialized trees and compare each
step and every ordered result row with the direct SELECT. Repeat for each
method's worst absolute and log misses. Do not save raw records.

Report the fraction attaining the minimum (ties count), total and mean
extra rows, log(1 + extra rows) and log regret =
log((1 + chosen rows) / (1 + minimum rows)). The primary comparison is
learned minus frequency mean log regret. Keep the absolute and log tails
and worst examples even if the average improves. Pool by query, then show
each week, empty vs nonempty final results and country sizes of 1, 2–9 and
10+ customers. Use 2,000 paired percentile bootstrap draws (seed 43) of
whole test terms, keeping all their countries and weeks together and
recomputing query-weighted means. Interpret these as sensitivity to the
term mix, not coverage for new shops or time periods. No runtime inference.

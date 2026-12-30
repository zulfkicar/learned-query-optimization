# Choosing a join order for an online shop

A retailer wants a list of purchase lines for customers in a particular country. Each description must contain a search term such as `MUG`. A mug warmer counts, as does a mug. A line with 24 units counts as one line.

Run these commands from the [repository root](../README.md). They use only Python 3.11 or later and its built-in SQLite library.

```sh
python -m retail
python -m retail --country "United Kingdom" --term CANDLE --estimates --explain
```

The first command runs the same search in France and the UK. Try another country such as Germany or Portugal and another term such as `BAG`. The country name is exact. The term is a literal substring, ignoring ASCII case. A valid country and product may have no purchases in common.

## The query

[SQLite schema](schema.sql) · [SQL file](purchases.sql) · [Python example](__main__.py) · [Tests](../test_retail.py)

```sql
SELECT l.line_id, i.invoice_id, i.day, c.country, p.stock_code,
       p.description, l.quantity
FROM customers AS c
JOIN invoices AS i ON i.customer_id = c.customer_id
JOIN lines AS l ON l.invoice_id = i.invoice_id
JOIN products AS p ON p.product_id = l.product_id
WHERE c.country = :country
  AND instr(upper(p.description), upper(:term)) > 0
ORDER BY l.line_id;
```

The four tables form a chain. Customers (**A**) can have several invoices (**B**). Each invoice can have many lines (**C**), and each line refers to one product listing (**D**). The country filter applies to A and the description filter to D.

## Before the joins

For France, 7 of the 406 customers pass the filter. Assuming customers order equally often, that gives about 487 × 7/406 = **8 invoices** and 9,536 × 7/406 = **164 lines**. The 42 matching product listings account for an estimated 9,536 × 42/1,788 = **224 lines** if every listing sells equally often.

I pass these estimates to the [same planner](../plan.py) used in the main study. It looks for the cheapest way to build each connected part of the chain. For example, to form ABC, it can build AB first and add C, or build BC first and add A. The estimated final answer has no influence on the choice because every order must return it.

## Running all five orders

For each step, the program creates a temporary table in memory, counts its rows and uses it in the next step. This forces each grouping to run as written. It compares **every result row**, sorted by line ID, with the ordinary SQL query above. This catches duplicated, missing or changed lines even when two totals happen to agree.

| First two joins | France · MUG | UK · MUG |
|---|---:|---:|
| Customers with invoices, then lines | **8 + 170 + 8 = 186** | 454 + 8,814 + 179 = 9,447 |
| Products with lines, then invoices | 193 + 193 + 8 = 394 | **193 + 193 + 179 = 565** |
| Customers with invoices and products with lines, separately | 8 + 193 + 8 = 209 | 454 + 193 + 179 = 826 |
| Invoices with lines, then customers | 9,536 + 170 + 8 = 9,714 | 9,536 + 8,814 + 179 = 18,529 |
| Invoices with lines, then products | 9,536 + 193 + 8 = 9,737 | 9,536 + 193 + 179 = 9,908 |

The last term in each sum is the number of matching invoice lines. The fewest rows come from joining customers first in France and products first in the UK. The simple estimate chose both orders correctly.

### When the estimate gets it wrong

For the UK, search for `CANDLE` instead. I chose this example after looking at several search terms because it illustrates a mistake.

- **Estimate:** 90 of 1,788 listings match. The planner expects 480 matching lines. It expects only 453 UK invoices, so it builds the two ends separately.
- **Measurement:** the 90 listings appear on only 283 lines. The two ends produce 454 + 283 + 267 = **1,004 rows**. Starting with the matching products gives 283 + 283 + 267 = **833 rows**.

Both plans return exactly 267 lines. The planner found the best order for the estimates it received. The assumption that all products sell equally often was the problem.

## SQLite's own plan

Use `--explain` to see [EXPLAIN QUERY PLAN](https://www.sqlite.org/eqp.html) for the single SELECT, before any temporary tables are created. In my run with SQLite 3.50.4, SQLite looked up customers by country, invoices by customer, lines by invoice and products by primary key for both countries. Index choices can vary by SQLite version.

SQLite can stream rows through nested loops. It need not store the example's intermediate tables. The sums above count logical join outputs, excluding scans, index probes, sorting and the cost of saving temporary rows. They are not timings or a claim that SQLite would be faster with another plan. The learned models in the synthetic experiment were not trained or evaluated on these purchases.

To inspect the actual database in a SQL editor, you can also save a local copy. Run this in Python from the repository root with a new filename:

```python
import sqlite3
from contextlib import closing
from retail.__main__ import load, QUERY

with closing(sqlite3.connect("shop.sqlite")) as db:
    load(db)
    db.commit()
    print(db.execute(QUERY, {"country": "France", "term": "MUG"}).fetchone())
```

## Where the data come from

[Chen, D. (2015), Online Retail](https://doi.org/10.24432/C5BW33), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [included extract](data/) is adapted from the original UK retailer's transaction file.

I used the first full Monday–Sunday week, 6–12 December 2010. No retained lines fall on Saturday. I kept numeric invoice numbers, known customers and countries, positive prices and quantities, nonblank descriptions, and stock codes with five digits and optional trailing letters. These filters exclude cancellations and many service entries. This is a purchase-line example, not a revenue calculation.

The [extractor](build.py) replaces customer and invoice numbers with local integers and checks that each customer has one country and each invoice one customer and day. A listing is a stock code plus its trimmed description: 1,784 codes produced 1,788 listings. I kept the original row order, including 191 repetitions of an invoice, listing and quantity. Prices are not needed for the query.

To verify the four CSVs, [download the original ZIP](https://archive.ics.uci.edu/static/public/352/online+retail.zip) and pass its path to the extractor. It checks the archive fingerprint and compares the rebuilt tables with the included files. Use `--out` only to create a new directory.

```sh
python -m retail.build /path/to/online+retail.zip
python -m unittest test_retail
```

## Reproduce the learned comparison

This is a separate experiment with the same four tables and the same five
orders. Use the **original UCI ZIP** linked above, with `Online Retail.xlsx`
inside. From the repository root, in a Python 3.13 environment:

```sh
python -m pip install -r requirements.txt
python -m retail.study /path/to/online+retail.zip --check
python -m unittest test_retail_study
```

[Study script](study.py) · [Protocol fixed before fitting](PROTOCOL.md) ·
[Results](results.md) · [Aggregate counts, intervals and worst cases](results.json)

The script checks the archive hash, rebuilds the December tables and compares
them with the bundled extract. It reads the workbook once and uses in-memory
SQLite databases. It needs no network access and writes no records. Without
a flag it prints the Markdown tables. `--json` prints the aggregates instead.
`--check` also repeats the literal SQL counts and compares the output with
both saved files. The unit tests need no workbook. I used Python 3.13.7,
SQLite 3.50.4 and the versions in [requirements.txt](../requirements.txt).

### Which terms were new?

I used 6–12 December 2010 for development. I took words of at least four
ASCII letters, then applied the actual substring predicate. Different words
can find exactly the same listings. Collapsing those filters left 1,134
examples from 1,222 words. Each contributed one training label: its number
of lines in the join between lines and products.

I kept January words only if they occurred nowhere in the development
descriptions, contained no development word and did not select exactly the
same listings as a development word on that week's catalogue. I collapsed
duplicate listing sets again. The search terms are new, but the same
retailer, countries and some products can recur. This is a narrow test:
122 of 154 term-week filters matched just one listing.

| Week starting | Lines | Terms | Countries | Searches |
|---|---:|---:|---:|---:|
| 10 January 2011 | 4,681 | 48 | 10 | 480 |
| 17 January 2011 | 4,660 | 51 | 13 | 663 |
| 24 January 2011 | 5,594 | 55 | 17 | 935 |

### What did the model know?

The [estimators](estimates.py) can read the filtered customers and listings,
table sizes and summaries of individual columns in the current week. They
cannot look up an arbitrary listing's line count. For each frequency summary
I kept the 32 most common keys and two averages for the rest. The model
uses those statistics and properties such as description length to correct
the estimated number of lines for the product filter. It does not predict
the final answer. I fit it once on December and used it unchanged in January.

The [measurement code](measurement.py) reads the January joins after the
script has hashed every plan choice. It counts the rows in each connected
join and sums the two intermediate outputs plus the final answer for each
tree. Tied minima count as optimal. For 82 searches, all five materialized
trees matched the direct query row for row. With `--check`, the program also
counts the original SELECT for all 2,078 searches and checks the component
joins using literal predicates instead of grouped counts.

The [summary code](reporting.py) compares each choice with the cheapest of
five. Extra rows are the difference in costs. Log regret is the natural log
of their ratio after adding one to each. The JSON also reports the mean of
log(1 + extra rows), which is a different quantity. I resampled the 88
distinct terms, keeping a term's countries and weeks together. This measures
how much the comparison depends on which words appear in this sample.

### Replaying the watch list

The [February replay](REPEATS.md) keeps the December fit and repeats two
lists of January searches. Run these from the repository root:

~~~sh
python -m retail.repeats /path/to/online+retail.zip --check
python -m retail.impact /path/to/online+retail.zip
~~~

The second command runs all five join orders for each of the [20 searches
whose cost changed](impact.csv). It checks those counts against the
[figure](impact.svg) and saved table. For a quick check of the table
and figure without the workbook use `python -m retail.impact`.
The optional `--write` flag regenerates both files from the workbook.
In the table, **saved** means frequency rows minus learned rows. Each week
is named by its Monday.

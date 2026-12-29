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

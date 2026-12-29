"""Compare the planner with five explicit SQLite join trees for a purchase query."""

import argparse
import csv
import json
from contextlib import closing
from pathlib import Path
import sqlite3

from plan import solve

ROOT = Path(__file__).resolve().parent
QUERY = (ROOT / "purchases.sql").read_text(encoding="utf-8")
# Each pair names two adjacent relations or earlier results. The last join is common in size.
ORDERS = (
    (("A", "B"), ("AB", "C"), ("ABC", "D")),
    (("C", "D"), ("B", "CD"), ("A", "BCD")),
    (("A", "B"), ("C", "D"), ("AB", "CD")),
    (("B", "C"), ("A", "BC"), ("ABC", "D")),
    (("B", "C"), ("BC", "D"), ("A", "BCD")),
)
KEYS = {"AB": "customer_id", "BC": "invoice_id", "CD": "product_id"}
COUNTRY = "country = :country"
PRODUCT = "instr(upper(description), upper(:term)) > 0"
# The two filters are applied to the leaves, not to an already expanded join.
LEAVES = {
    "A": f"(SELECT customer_id, country FROM customers WHERE {COUNTRY})",
    "B": "invoices",
    "C": "lines",
    "D": f"(SELECT product_id, stock_code, description FROM products WHERE {PRODUCT})",
}


def load(db):
    db.executescript((ROOT / "schema.sql").read_text(encoding="utf-8"))
    for table in ("customers", "invoices", "products", "lines"):
        with (ROOT / "data" / f"{table}.csv").open(encoding="utf-8", newline="") as f:
            rows = csv.reader(f)
            columns = next(rows)
            if columns != [r[1] for r in db.execute(f"PRAGMA table_info({table})")]:
                raise ValueError(f"Unexpected columns in {table}.csv")
            slots = ",".join("?" for _ in columns)
            db.executemany(f"INSERT INTO {table} VALUES ({slots})", rows)
    db.execute("ANALYZE")


def size(db, table):
    return db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def estimate(db, args):
    # Use only single-table counts. Assume invoices and lines are distributed
    # evenly across customers and that listings are equally popular.
    buyers = size(db, "customers")
    products = size(db, "products")
    a = db.execute(f"SELECT COUNT(*) FROM customers WHERE {COUNTRY}", args).fetchone()[0]
    d = db.execute(f"SELECT COUNT(*) FROM products WHERE {PRODUCT}", args).fetchone()[0]
    b, c = size(db, "invoices"), size(db, "lines")
    if a == 0 or d == 0:
        raise ValueError("No customers or products matched. Try --country France --term MUG.")
    lines_for_product = round(c * d / products)
    return {
        "sizes": dict(A=a, B=b, C=c, D=d),
        "edges": list(KEYS),
        "estimates": dict(AB=round(b * a / buyers), BC=c, CD=lines_for_product,
                          ABC=round(c * a / buyers), BCD=lines_for_product),
    }


def execute_order(db, steps, params):
    # Materialize each step so SQLite cannot reorder joins across statements.
    # Identifiers come only from ORDERS. Country and text are bound parameters.
    terms = {k: k for k in LEAVES}
    counts = {}
    try:
        for left, right in steps:
            out = left + right
            key = KEYS[left[-1] + right[0]]
            db.execute(
                f"CREATE TEMP TABLE {out} AS "
                f"SELECT * FROM {LEAVES.get(left, left)} "
                f"JOIN {LEAVES.get(right, right)} USING ({key})",
                params,
            )
            counts[out] = size(db, out)
            terms[out] = f"({terms[left]} join {terms[right]})"
        rows = db.execute(
            "SELECT line_id, invoice_id, day, country, stock_code, description, quantity "
            "FROM ABCD ORDER BY line_id"
        ).fetchall()
        return terms["ABCD"], counts, rows
    finally:
        for name in reversed(counts):
            db.execute(f"DROP TABLE temp.{name}")


def compare(db, country, term):
    params = {"country": country, "term": term}
    payload = estimate(db, params)
    choice = solve(payload)
    native = [r[3] for r in db.execute("EXPLAIN QUERY PLAN " + QUERY, params)]
    expected = db.execute(QUERY, params).fetchall()
    outcomes, actual = {}, {}
    for steps in ORDERS:
        label, counts, result = execute_order(db, steps, params)
        if result != expected:
            raise ValueError(f"Different invoice lines for {label}")
        outcomes[label] = counts
        for name, value in counts.items():
            if name != "ABCD" and actual.setdefault(name, value) != value:
                raise ValueError(f"Inconsistent intermediate size for {name}")
    optimum = solve({**payload, "estimates": actual})
    costs = [sum(s.values()) - len(expected) for s in outcomes.values()]
    if (
        len(outcomes) != choice["legal_trees"]
        or min(costs) != optimum["estimated_cost_without_root"]
        or sum(outcomes[optimum["plan"]].values()) - len(expected) != min(costs)
    ):
        raise ValueError("Exhaustive SQLite comparison disagrees with the planner.")
    return payload, choice, native, expected, outcomes, optimum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--country", help="Exact country name; default: France and United Kingdom")
    parser.add_argument("--term", default="MUG", help="Literal substring of a product description")
    parser.add_argument("--explain", action="store_true", help="Show SQLite's own plan for the direct query")
    parser.add_argument("--estimates", action="store_true", help="Print the JSON input to the planner")
    args = parser.parse_args()
    with closing(sqlite3.connect(":memory:")) as db:
        load(db)
        for country in ([args.country] if args.country else ["France", "United Kingdom"]):
            try:
                payload, choice, native, rows, outcomes, best = compare(db, country, args.term)
            except ValueError as exc:
                parser.error(str(exc))
            print(f"\n{country} / {args.term}: {len(rows):,} matching invoice lines")
            if args.estimates:
                print(json.dumps(payload))
            print("A customers   B invoices   C lines   D products")
            print(f"Estimated choice: {choice['plan']}")
            print("Rows produced: first join + second join + final answer")
            for label, sizes in outcomes.items():
                parts = " + ".join(f"{v:,}" for v in sizes.values())
                print(f"  {label:<28} {parts} = {sum(sizes.values()):,}")
            print(f"Cheapest by measured rows: {best['plan']}")
            if rows:
                _, invoice, day, _, stock, description, units = rows[0]
                print(f"First match: invoice {invoice}, {day}, {stock} {description} (qty {units})")
            if args.explain:
                print("SQLite's plan for the original SELECT:")
                for step in native:
                    print(" ", step)


if __name__ == "__main__":
    main()

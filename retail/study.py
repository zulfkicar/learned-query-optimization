"""Fit on the December extract and evaluate new searches on three January weeks."""

import argparse
from contextlib import ExitStack, closing
import csv
from datetime import timedelta
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sqlite3

from threadpoolctl import threadpool_limits

from data import require
from . import build
from .__main__ import ROOT, size
from .estimates import METHODS, catalogue, fit, listing_features, plan_week, predicates
from .measurement import check_grid, check_representatives, measure, training_labels
from .reporting import report, table

STARTS = tuple(build.START + n * 7 for n in (0, 5, 6, 7))
TABLES = ("customers", "invoices", "products", "lines")


def week_name(start):
    return (build.EPOCH + timedelta(days=start)).isoformat()


def load_weeks(archive, stack):
    # Read the pinned workbook just once. Raw IDs never go to disk or into the model.
    source = build.source_rows(archive)
    header = next(source)
    weeks = {start: [header] for start in STARTS}
    for row in source:
        day = int(float(row[4]))
        start = day - (day - build.START) % 7
        if start in weeks:
            weeks[start].append(row)
    databases = {}
    for start in STARTS:
        tables = build.tables(iter(weeks.pop(start)), start=start)
        db = stack.enter_context(closing(sqlite3.connect(":memory:")))
        db.executescript((ROOT / "schema.sql").read_text(encoding="utf-8"))
        for name in TABLES:
            columns, records = tables[name]
            if start == build.START:
                buf = StringIO()
                writer = csv.writer(buf, lineterminator="\n")
                writer.writerow(columns)
                writer.writerows(records)
                saved = (build.DATA / f"{name}.csv").read_text(encoding="utf-8")
                require(buf.getvalue() == saved, "development extract mismatch")
            slots = ",".join("?" for _ in columns)
            db.executemany(f"INSERT INTO {name} VALUES ({slots})", records)
        db.execute("ANALYZE")
        databases[week_name(start)] = db
    return databases


def inventory(db, split):
    return {**{name: size(db, name) for name in TABLES},
            "countries": size(db, "(SELECT DISTINCT country FROM customers)"), **split}


def digest(decisions):
    records = [(q.week, q.term, q.country, q.plans)
               for weekly in decisions.values() for q in weekly]
    return sha256(json.dumps([METHODS, sorted(records)], separators=(",", ":")).encode()).hexdigest()


def run(archive, *, verify_grid=False):
    with ExitStack() as stack, threadpool_limits(limits=1):
        databases = load_weeks(archive, stack)
        development = week_name(build.START)
        train = databases.pop(development)
        products = catalogue(train)
        terms, split = predicates(train, products)
        weeks = {development: inventory(train, split)}
        model = fit(listing_features(train, products, terms), training_labels(train, terms))

        decisions, filters = {}, {}
        for week, db in databases.items():
            goods = catalogue(db)
            filters[week], split = predicates(db, goods, products)
            weeks[week] = inventory(db, split)
            decisions[week] = plan_week(db, week, goods, filters[week], model)

        seal = digest(decisions)
        for db in (train, *databases.values()):
            require(db.execute("PRAGMA foreign_key_check").fetchone() is None, "broken key")
        rows = []
        for week, db in databases.items():
            weekly = measure(db, filters[week], decisions[week])
            if verify_grid:
                check_grid(db, weekly)
            rows.extend(weekly)
        checks = check_representatives(databases, rows)
        require(seal == digest(decisions), "changed plans during scoring")
        protocol = (ROOT / "PROTOCOL.md").read_text(encoding="utf-8")
        return {
            "archive_sha256": build.ARCHIVE_SHA256,
            "protocol_sha256": sha256(protocol.encode()).hexdigest(),
            "choices_sha256": seal, "weeks": weeks, "sqlite_checks": checks,
            **report(rows),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="original UCI Online Retail ZIP")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--json", action="store_true", help="print aggregate results as JSON")
    mode.add_argument("--check", action="store_true",
                      help="check literal SQL counts on every search and both saved files")
    args = parser.parse_args()
    results = run(args.archive, verify_grid=args.check)
    if args.json:
        print(json.dumps(results, indent=2, allow_nan=False))
        return
    if args.check:
        saved = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
        require(results == saved, "aggregate or decision mismatch")
        require(table(results) == (ROOT / "results.md").read_text(encoding="utf-8"),
                "report table mismatch")
        print("Verified all literal counts, saved aggregates, choices digest and table.")
    print(table(results), end="")


if __name__ == "__main__":
    main()

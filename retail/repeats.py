"""Replay two January search lists against four later UCI purchase weeks."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from threadpoolctl import threadpool_limits

from data import require
from . import build
from .__main__ import QUERY, ROOT, load
from .estimates import (METHODS, catalogue, fit, listing_features, matching, plan_week,
                        predicates, vocabulary)
from .measurement import ABCD, check_grid, check_query, measure, training_labels
from .reporting import summarize
from .study import STARTS, TABLES, digest, week_name

JAN = STARTS[1:]
REPLAY = tuple(build.START + n * 7 for n in range(9, 13))
RESULT = ROOT / "repeats.json"
MISSING = ("country", "listing", "both")


def load_periods(archive, stack, starts):
    source = build.source_rows(archive)
    header = next(source)
    weeks = {start: [header] for start in starts}
    invoice_week = {}
    for row in source:
        day = int(float(row[4]))
        start = day - (day - build.START) % 7
        if start in weeks:
            if start in JAN and row[0].isdigit():
                require(invoice_week.setdefault(row[0], start) == start, "invoice crosses weeks")
            weeks[start].append(row)
    databases = {}
    for start in starts:
        db = stack.enter_context(closing(sqlite3.connect(":memory:")))
        db.executescript((ROOT / "schema.sql").read_text(encoding="utf-8"))
        tables = build.tables(iter(weeks.pop(start)), start=start)
        for name in TABLES:
            columns, records = tables[name]
            slots = ",".join("?" for _ in columns)
            db.executemany(f"INSERT INTO {name} VALUES ({slots})", records)
        require(db.execute("PRAGMA foreign_key_check").fetchone() is None, "broken key")
        databases[week_name(start)] = db
    return databases


def invoice_counts(db, term):
    return dict(db.execute(
        "SELECT country, count(DISTINCT invoice_id) FROM products "
        "CROSS JOIN lines USING(product_id) JOIN invoices USING(invoice_id) "
        "JOIN customers USING(customer_id) WHERE instr(upper(description), upper(?)) > 0 "
        "GROUP BY country", (term,)))


def volume_list(databases, check=False):
    # Local IDs restart weekly. Preserve the original listing key across weeks.
    invoices = defaultdict(set)
    names = {}
    for week, db in databases.items():
        sql = f"SELECT country, invoice_id, stock_code, description, upper(description) FROM {ABCD}"
        for country, order, sku, text, upper in db.execute(sql):
            invoices[sku, text].add((country, week, order))
            names[sku, text] = upper

    words = vocabulary({key: (key[0], name) for key, name in names.items()})
    unique = {}
    for term in sorted(words):
        signature = frozenset(key for key, name in names.items() if term in name)
        unique.setdefault(signature, term)
    counts = {}
    countries = set()
    for signature, term in unique.items():
        orders = set().union(*(invoices[key] for key in signature))
        counts[term] = Counter(country for country, _, _ in orders)
        countries.update(counts[term])
        if check:
            direct = Counter()
            for db in databases.values():
                direct.update(invoice_counts(db, term))
            require(counts[term] == direct, "distinct invoice counts disagree")

    pairs = frozenset((country, t) for country in countries
                      for t in sorted(counts, key=lambda w: (-counts[w][country], w))[:10])
    return pairs, {"words": len(words), "distinct_filters": len(unique),
                   "countries": len(countries),
                   "zero_invoice_pairs": sum(not counts[t][c] for c, t in pairs)}


def list_hash(pairs):
    return sha256(json.dumps(sorted(pairs), separators=(",", ":")).encode()).hexdigest()


def freeze(january, development, verify_model=None):
    watch = set()
    hits = 0
    previous = {}
    for week, db in january.items():
        products = catalogue(db)
        novel, _ = predicates(db, products, development)
        if verify_model is not None:
            previous[week] = plan_week(db, week, products, novel, verify_model)
            rows = measure(db, novel, previous[week])
            expected = {(r.choice.country, r.choice.term) for r in rows if r.answer}
        weekly = set()
        for term in novel:
            weekly.update((c, term) for c in invoice_counts(db, term))
        if verify_model is not None:
            require(expected == weekly, "watch list does not reproduce January")
        hits += len(weekly)
        watch.update(weekly)
    if verify_model is not None:
        saved = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
        require(digest(previous) == saved["choices_sha256"], "December model replay mismatch")
    high, stats = volume_list(january, verify_model is not None)
    lists = {"watch": frozenset(watch), "volume": high}
    stats.update(watch_hits=hits, shared_pairs=len(watch & high))
    old = vocabulary(development)
    for name, pairs in lists.items():
        terms = {t for _, t in pairs}
        stats[name] = dict(pairs=len(pairs), terms=len(terms), december_words=len(terms & old),
                           sha256=list_hash(pairs))
    return lists, stats


def plan_replay(db, week, pairs, model):
    countries = {c for c, in db.execute("SELECT DISTINCT country FROM customers")}
    matches = {t: matching(db, t) for t in sorted({t for _, t in pairs})}
    missing = {}
    for c, t in pairs:
        if c not in countries:
            missing[c, t] = "country" if matches[t] else "both"
        elif not matches[t]:
            missing[c, t] = "listing"
    active = {t for c, t in pairs - missing.keys()}
    filters = {t: ids for t, ids in matches.items() if t in active}
    # The original planner builds a lookup grid. Only scheduled cells count.
    grid = plan_week(db, week, catalogue(db), filters, model) if filters else ()
    return filters, grid, missing


def replay(databases, pairs, model):
    batches = {w: plan_replay(db, w, pairs, model) for w, db in databases.items()}
    decisions = {w: tuple(q for q in grid if (q.country, q.term) in pairs)
                 for w, (_, grid, _) in batches.items()}
    seal = digest(decisions)
    outcomes = {}
    for week, (filters, grid, missing) in batches.items():
        db = databases[week]
        lookup = {(r.choice.country, r.choice.term): r for r in measure(db, filters, grid)}
        planned = {k: lookup[k] for k in pairs - missing.keys()}
        require(len(planned) == len(decisions[week]), "incomplete schedule")
        check_grid(db, planned.values())
        for c, t in missing:
            require(db.execute(QUERY, dict(country=c, term=t)).fetchone() is None,
                    "short-circuit returned rows")
        outcomes[week] = planned | missing
    require(digest(decisions) == seal, "decisions changed")
    return outcomes, seal


def comparison(rows):
    if not rows:
        return {"planned": 0, "nonempty": 0, "empty": 0, "rows_saved": 0}
    result = summarize(rows, overall=True)
    methods, contrasts = result["methods"], result["learned_minus"]
    return {
        "planned": len(rows), "terms": result["terms"],
        "nonempty": sum(r.answer > 0 for r in rows),
        "empty": sum(r.answer == 0 for r in rows),
        "minimum_rows": result["minimum_rows"], "rows_saved": sum(map(savings, rows)),
        "methods": {m: {k: methods[m][k] for k in
                        ("optimal", "total_extra", "max_extra", "mean_log_regret")} for m in METHODS},
        "learned_win_tie_loss": {m: [v[k] for k in ("wins", "ties", "losses")]
                                for m, v in contrasts.items()},
        "learned_minus_frequency": {k: contrasts["frequency"][k] for k in ("extra", "log_regret")},
    }


def savings(row):
    return row.extra(METHODS.index("frequency")) - row.extra(METHODS.index("learned"))


def series(outcomes, pairs, databases):
    weeks, rows, checked = {}, [], set()
    for week, values in outcomes.items():
        batch = [values[p] for p in sorted(pairs)]
        skipped = Counter(x for x in batch if isinstance(x, str))
        planned = [x for x in batch if not isinstance(x, str)]
        weeks[week] = {"scheduled": len(batch), "short_circuits": skipped.total(),
                       "missing": {k: skipped[k] for k in MISSING}, **comparison(planned)}
        rows.extend(planned)
        for nonempty in (False, True):
            part = [r for r in planned if bool(r.answer) == nonempty]
            if part:
                r = max(part, key=lambda x: abs(savings(x)))
                check_query(databases[week], r)
                checked.add(r)
    missing = {k: sum(w["missing"][k] for w in weeks.values()) for k in MISSING}
    require(len(pairs) * len(weeks) == sum(missing.values()) + len(rows), "schedule mismatch")
    summary = {"scheduled": len(pairs) * len(weeks), "short_circuits": sum(missing.values()),
               "missing": missing,
               "materialized_queries": len(checked), "weeks": weeks, **comparison(rows)}
    for name, flag in (("empty_answers", False), ("nonempty_answers", True)):
        part = [r for r in rows if bool(r.answer) == flag]
        summary[name] = comparison(part)
    if rows:
        r = max(rows, key=lambda x: abs(savings(x)))
        require(r in checked, "unchecked example")
        q = r.choice
        summary["example"] = dict(week=q.week, country=q.country, term=q.term, listings=q.listings,
                                  AB=r.ab, ABC=r.abc, CD=r.cd, answer=r.answer,
                                  tree_rows=list(r.costs), tree_indices=dict(zip(METHODS, q.plans)))
    return summary


def run(archive, check=False):
    with ExitStack() as stack, threadpool_limits(limits=1):
        train = stack.enter_context(closing(sqlite3.connect(":memory:")))
        load(train)
        development = catalogue(train)
        terms, _ = predicates(train, development)
        model = fit(listing_features(train, development, terms), training_labels(train, terms))
        dbs = load_periods(archive, stack, JAN + REPLAY)
        january = {week_name(s): dbs.pop(week_name(s)) for s in JAN}
        lists, info = freeze(january, development, model if check else None)
        frozen = json.loads((ROOT / "repeat_lists.json").read_text(encoding="utf-8"))
        protocol = (ROOT / "REPEATS.md").read_text(encoding="utf-8").split("\n## Results")[0]
        require(frozen.pop("protocol_sha256") == sha256(protocol.encode()).hexdigest(),
                "protocol changed")
        require(info == frozen, "January lists changed")
        outcomes, seal = replay(dbs, lists["watch"] | lists["volume"], model)
        return {"choices_sha256": seal, **{k: series(outcomes, pairs, dbs)
                                           for k, pairs in lists.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="original UCI Online Retail ZIP")
    parser.add_argument("--check", action="store_true", help="check invoice ranks and saved results")
    args = parser.parse_args()
    result = run(args.archive, args.check)
    if args.check:
        require(result == json.loads(RESULT.read_text(encoding="utf-8")), "replay mismatch")
        print("Verified both lists, all scheduled queries, plan digest and summaries.")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

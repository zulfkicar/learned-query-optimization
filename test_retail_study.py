"""Offline tests for the purchase experiment. No external workbook required."""

from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import json
from math import log
import sqlite3
import unittest
from unittest.mock import patch

import numpy as np

from retail import build, study
from retail.__main__ import ROOT, estimate, load
from retail.estimates import (
    Choice, Frequencies, Listing, METHODS, TREES, catalogue, fit, listing_features,
    matching, plan_week, predicates, vocabulary,
)
from retail.measurement import Measurement, check_grid, check_query, measure, training_labels
from retail.reporting import bootstrap, summarize, table
from plan import solve


def product_db(names):
    db = sqlite3.connect(":memory:")
    db.executescript((ROOT / "schema.sql").read_text(encoding="utf-8"))
    db.executemany("INSERT INTO products VALUES (?, ?, ?)",
                   [(i, str(i), name) for i, name in enumerate(names, 1)])
    return db


class SplitTests(unittest.TestCase):
    def test_calendar_and_line_multiplicity(self):
        self.assertEqual(list(map(study.week_name, study.STARTS)),
                         ["2010-12-06", "2011-01-10", "2011-01-17", "2011-01-24"])
        start = study.STARTS[1]
        header = "InvoiceNo StockCode Description Quantity InvoiceDate UnitPrice CustomerID Country"
        rows = [[str(j), "12345A", " Blue vase ", "2", str(start + offset), "1", "X", "Here"]
                for j, offset in enumerate([-0.1, 0, 6.9, 7])]
        records = build.tables(iter([header.split(), *rows, rows[1]]), start=start)
        self.assertEqual([r[2] for r in records["invoices"][1]], ["2011-01-10", "2011-01-16"])
        self.assertEqual(len(records["lines"][1]), 3)
        self.assertEqual(len(records["products"][1]), 1)

    def test_literal_sql_and_aliases(self):
        with closing(product_db(["bell GIFT", "BACKPACK", "RED"])) as db:
            old = catalogue(db)
            self.assertEqual(predicates(db, old)[0], {"BELL": (1,), "BACKPACK": (2,)})
        with closing(product_db(["BACK", "BELLS", "bike GIFT", "mint vase", "MINTED",
                                 "tall GLASS", "CUP 12A4", "café BLUE%"])) as db:
            goods = catalogue(db)
            self.assertEqual(matching(db, "mInt"), (4, 5))
            self.assertEqual(matching(db, "%"), (8,))  # not LIKE
            self.assertEqual(matching(db, "CAFÉ"), ())  # built-in upper is ASCII only
            self.assertFalse({"CAFÉ", "CUP", "12A4", "BLUE%"} & vocabulary(goods))
            terms, info = predicates(db, goods, old)
            # BACK is in BACKPACK. BELLS contains BELL. BIKE aliases discarded GIFT.
            # Local IDs can recur across weeks. Equal IDs within this week collapse.
            self.assertEqual(terms, {"MINT": (4, 5), "MINTED": (5,), "VASE": (4,), "TALL": (6,)})
            self.assertEqual(info, dict(words=9, development_overlap=3, development_aliases=1,
                                        duplicate_filters=1, terms=4, single_listing_terms=3))

    def test_development_filters(self):
        with closing(sqlite3.connect(":memory:")) as db:
            load(db)
            terms, info = predicates(db, catalogue(db))
            self.assertEqual((info["words"], len(terms), len(set(terms.values()))),
                             (1222, 1134, 1134))
            self.assertEqual(info["duplicate_filters"], 88)


class EstimatorTests(unittest.TestCase):
    def test_top_keys_and_unknown_tail(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE TABLE sample (k INTEGER)")
            db.executemany("INSERT INTO sample VALUES (?)",
                           [(i,) for i in range(1, 34) for _ in range(3)] + [(34,)])
            stats = Frequencies.collect(db, "sample", "k")
            self.assertEqual(set(stats.head), set(range(1, 33)))
            self.assertEqual(stats.parts([32, 33, 34]), (1, 3, 2))
            self.assertEqual(stats.mean, 2)
            self.assertAlmostEqual(stats.log_mean, 8**0.5 - 1)
            self.assertEqual(Listing((), 4, 4, 4, 0).correct(2), 4)
            self.assertEqual(Listing((), 8, 7, 4, 2).correct(-20), 6)

    def test_fit_learns_a_residual_and_requires_paired_labels(self):
        x = {i: Listing((i // 50,), 6, 5, 0, 1) for i in range(100)}
        y = {i: (2 if i < 50 else 12) for i in x}
        with self.assertRaisesRegex(ValueError, "unpaired"):
            fit(x, {0: 4})
        predictions = fit(x, y).predict([[0], [1]])
        self.assertLess(x[0].correct(predictions[0]), 3)
        self.assertGreater(x[99].correct(predictions[1]), 11)


class ChainTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        load(self.db)
        self.products = catalogue(self.db)
        self.terms = {t: matching(self.db, t) for t in ("MUG", "CANDLE")}

    def test_single_table_planning_then_real_joins(self):
        trace = []
        self.db.set_trace_callback(trace.append)
        with patch("retail.estimates.GradientBoostingRegressor") as predictor:
            predictor.predict.return_value = np.zeros(2)
            choices = plan_week(self.db, "example", self.products, self.terms, predictor)
        self.db.set_trace_callback(None)
        self.assertFalse(any("JOIN" in s.upper() for s in trace))
        self.assertEqual(np.shape(predictor.predict.call_args.args[0]), (2, 9))
        self.assertEqual(len(choices), 26)
        self.assertTrue(all(q.plans[1] == q.plans[3] for q in choices))
        for q in choices:
            payload = estimate(self.db, {"term": q.term, "country": q.country})
            self.assertEqual(solve(payload)["plan"], TREES[q.plans[0]])
        seal = study.digest({"example": choices})
        rows = measure(self.db, self.terms, choices)
        self.assertEqual(study.digest({"example": choices}), seal)
        self.assertEqual(training_labels(self.db, self.terms), {"MUG": 193, "CANDLE": 283})
        france = next(r for r in rows if r.choice.country == "France" and r.choice.term == "MUG")
        self.assertEqual(france.costs, (186, 394, 209, 9714, 9737))
        check_query(self.db, france)
        empty = next(r for r in rows if r.choice.country == "Iceland" and r.choice.term == "MUG")
        self.assertEqual(empty.answer, 0)
        check_query(self.db, empty)
        check_grid(self.db, rows)
        with self.assertRaisesRegex(ValueError, "literal join mismatch"):
            check_grid(self.db, [replace(france, answer=france.answer + 1)])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            measure(self.db, self.terms, choices[:-1])

    def test_frequency_features_ignore_non_head_line_assignments(self):
        # Rotating the tail frequencies preserves its histogram but changes labels.
        keys = [i for i, in self.db.execute("SELECT product_id FROM lines GROUP BY product_id "
                                            "ORDER BY count(*) DESC, product_id")]
        first, second = keys[40], keys[-1]
        filters = {"EXAMPLE": (first,)}
        before = listing_features(self.db, self.products, filters)
        label = training_labels(self.db, filters)
        self.db.execute("UPDATE lines SET product_id = CASE product_id WHEN ? THEN ? "
                        "WHEN ? THEN ? ELSE product_id END", (first, second, second, first))
        self.assertNotEqual(label, training_labels(self.db, filters))
        self.assertEqual(before, listing_features(self.db, self.products, filters))


class PipelineTests(unittest.TestCase):
    def test_all_decisions_precede_any_test_joins(self):
        databases, events = {}, []
        for start, word in zip(study.STARTS, ("OLDEN", "GREEN", "WATER", "GREEN")):
            db = product_db([word])
            self.addCleanup(db.close)
            db.execute("INSERT INTO customers VALUES (1, 'Here')")
            db.execute("INSERT INTO invoices VALUES (1, 1, ?)", (study.week_name(start),))
            db.execute("INSERT INTO lines VALUES (1, 1, 1, 2)")
            databases[study.week_name(start)] = db
            if start != build.START:
                db.set_trace_callback(lambda sql: events.append("join") if " JOIN " in sql else None)

        original = study.digest

        def record(decisions):
            events.append([q.term for week in decisions.values() for q in week])
            return original(decisions)

        with (patch.object(study, "load_weeks", return_value=databases),
              patch.object(study, "digest", side_effect=record),
              patch.object(study, "fit", wraps=study.fit) as fitting):
            results = study.run(None, verify_grid=True)
        fitting.assert_called_once()
        self.assertEqual(fitting.call_args.args[1], {"OLDEN": 1})
        self.assertEqual(events[0], ["GREEN", "WATER", "GREEN"])
        self.assertIn("join", events[1:-1])
        self.assertEqual(events[-1], events[0])
        self.assertEqual((results["all"]["queries"], results["all"]["terms"]), (3, 2))


class ReportingTests(unittest.TestCase):
    def test_resample_whole_terms_with_unequal_query_counts(self):
        # Each of two words has mean 2, but one has three queries. Resampling
        # individual queries would give positive width, as would averaging sums.
        values = np.array([[0, 1], [2, 1], [4, 1], [2, 1]])
        self.assertTrue(np.array_equal(bootstrap(["A", "A", "A", "B"], values),
                                       [[2, 2], [1, 1]]))

    def test_ties_root_charge_and_direction(self):
        q = Choice("week", "WORD", "Here", 1, 1, (0, 0, 1, 2))
        r = Measurement(q, ab=2, bc=40, cd=2, abc=6, answer=1)
        self.assertEqual(r.costs, (9, 5, 5, 47, 43))
        summary = summarize([r])
        self.assertEqual(summary["minimum_ties"], 1)
        self.assertEqual(summary["methods"]["learned"]["optimal"], 1)
        self.assertEqual(summary["methods"]["log_tail"]["optimal"], 1)
        self.assertAlmostEqual(summary["methods"]["uniform"]["mean_log1p_extra"], log(5))
        delta = summary["learned_minus"]["frequency"]
        self.assertEqual((delta["wins"], delta["extra"]["difference"]), (1, -4))
        self.assertAlmostEqual(delta["log_regret"]["difference"], -log(10 / 6))

    def test_saved_table_and_partitions(self):
        results = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
        protocol = (ROOT / "PROTOCOL.md").read_text(encoding="utf-8")
        self.assertEqual(sha256(protocol.encode()).hexdigest(), results["protocol_sha256"])
        self.assertEqual(table(results), (ROOT / "results.md").read_text(encoding="utf-8"))
        overall, subsets = results["all"], results["subsets"]
        self.assertEqual((overall["terms"], overall["queries"]), (88, 2078))
        inventory = [results["weeks"][study.week_name(s)] for s in study.STARTS[1:]]
        self.assertEqual(sum(w["single_listing_terms"] for w in inventory), 122)
        self.assertEqual(sum(w["terms"] * w["countries"] for w in inventory), overall["queries"])
        readme = (ROOT.parent / "README.md").read_text(encoding="utf-8")
        for method, label in zip(METHODS, ("Uniform", "Frequency", "Log tail", "Learned")):
            m = overall["methods"][method]
            self.assertIn(f"| {label} | {m['optimal']:,} ({m['optimal_fraction']:.2%}) | "
                          f"{m['total_extra']:,} | {m['mean_log_regret']:.5f} |", readme)
        for partition in (("empty", "nonempty"), ("1 customer", "2-9 customers", "10+ customers"),
                          tuple(map(study.week_name, study.STARTS[1:]))):
            for key in ("queries", "minimum_rows", "minimum_ties"):
                self.assertEqual(sum(subsets[k][key] for k in partition), overall[key])
            for method in METHODS:
                for key in ("optimal", "total_extra"):
                    self.assertEqual(sum(subsets[k]["methods"][method][key] for k in partition),
                                     overall["methods"][method][key])
        for method in METHODS:
            self.assertEqual(sum(results["choices"][method]), overall["queries"])
            for metric in ("extra", "log_regret"):
                worst = results["worst"][method][metric]
                self.assertEqual(worst[metric], overall["methods"][method]["max_" + metric])
                costs = worst["tree_rows"]
                self.assertEqual(costs[TREES.index(worst["chosen"])] - min(costs), worst["extra"])


if __name__ == "__main__":
    unittest.main()

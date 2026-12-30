"""Small in-memory checks for January selection and the fixed replay schedule."""

import json
import sqlite3
import unittest
from unittest.mock import Mock, patch

from retail import repeats as r


class RepeatTests(unittest.TestCase):
    def shop(self, names):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript((r.ROOT / "schema.sql").read_text(encoding="utf-8"))
        db.execute("INSERT INTO customers VALUES (1, 'Here')")
        db.execute("INSERT INTO invoices VALUES (1, 1, '2011-01-10')")
        for i, name in enumerate(names, 1):
            db.execute("INSERT INTO products VALUES (?, ?, ?)", (i, str(i), name))
            db.execute("INSERT INTO lines VALUES (?, 1, ?, 1)", (i, i))
        return db

    def test_pooled_invoice_ranks_not_line_counts_or_local_ids(self):
        names = ["ALPHA BRAVO", "CANDY", "DELTA", "ECHO", "FROG", "GOLF",
                 "HALL", "INDIA", "JULY", "KILO", "ZULU"]
        first = self.shop(names)
        first.executemany("INSERT INTO lines VALUES (?, 1, 10, 1)", [(i,) for i in range(20, 40)])
        # Same local invoice number, different week. ZULU now has two invoices.
        pairs, info = r.volume_list({"a": first, "b": self.shop(["ZULU"])}, check=True)
        self.assertEqual(info["distinct_filters"], 11)
        self.assertEqual({w for _, w in pairs}, {"ALPHA", "ZULU", *names[1:9]})
        self.assertEqual(r.invoice_counts(first, "KILO"), {"Here": 1})

    def test_watch_union_and_december_overlap(self):
        weeks = {"a": self.shop(["CANDLE", "WATCH"]), "b": self.shop(["WATCH"])}
        lists, info = r.freeze(weeks, {1: ("1", "CANDLE")})
        self.assertEqual(info["watch_hits"], 2)
        self.assertEqual(lists["watch"], {("Here", "WATCH")})
        self.assertEqual(info["volume"]["december_words"], 1)
        self.assertEqual(info["shared_pairs"], 1)

    def test_no_credit_for_either_missing_leaf(self):
        db = self.shop(["BLUE", "GREEN"])
        db.execute("INSERT INTO customers VALUES (2, 'There')")
        db.execute("INSERT INTO invoices VALUES (2, 2, '2011-01-11')")
        db.execute("UPDATE lines SET invoice_id = 2 WHERE product_id = 2")
        pairs = {("Here", "BLUE"), ("Here", "GREEN"), ("Here", "ABSENT"),
                 ("Away", "BLUE"), ("Away", "ABSENT")}
        model = Mock()
        model.predict.return_value = [0, 0]
        weeks = {"w": db}
        outcomes, _ = r.replay(weeks, pairs, model)
        summary = r.series(outcomes, pairs, weeks)
        self.assertEqual(summary["missing"], dict(country=1, listing=1, both=1))
        self.assertEqual((summary["scheduled"], summary["planned"], summary["empty"],
                          summary["nonempty"]), (5, 2, 1, 1))
        self.assertEqual(summary["learned_win_tie_loss"]["frequency"], [0, 2, 0])
        model.fit.assert_not_called()

    def test_wholly_missing_week(self):
        db = self.shop(["CANDLE"])
        pairs = {("Away", "CANDLE")}
        model = Mock()
        with patch.object(r, "plan_week", side_effect=AssertionError):
            outcomes, _ = r.replay({"w": db}, pairs, model)
        result = r.series(outcomes, pairs, {"w": db})
        self.assertEqual((result["planned"], result["short_circuits"]), (0, 1))
        self.assertNotIn("methods", result)

    def test_results_reconcile(self):
        saved = json.loads(r.RESULT.read_text(encoding="utf-8"))
        self.assertEqual([r.week_name(s) for s in r.REPLAY],
                         ["2011-02-07", "2011-02-14", "2011-02-21", "2011-02-28"])
        for name, n in (("watch", 123), ("volume", 200)):
            s = saved[name]
            self.assertEqual(s["scheduled"], 4 * n)
            weeks = list(s["weeks"].values())
            parts = [s["empty_answers"], s["nonempty_answers"]]
            for batch in [s, *weeks]:
                self.assertEqual(batch["planned"] + sum(batch["missing"].values()), batch["scheduled"])
                self.assertEqual(batch["nonempty"] + batch["empty"], batch["planned"])
                for counts in batch["learned_win_tie_loss"].values():
                    self.assertEqual(sum(counts), batch["planned"])
            for groups in (weeks, parts):
                self.assertEqual(sum(g["rows_saved"] for g in groups), s["rows_saved"])
                for method in r.METHODS:
                    for key in ("optimal", "total_extra"):
                        self.assertEqual(sum(g["methods"][method][key] for g in groups),
                                         s["methods"][method][key])


if __name__ == "__main__":
    unittest.main()

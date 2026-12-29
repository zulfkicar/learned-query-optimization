"""The retail tests use only the bundled extract and an in-memory database."""

from collections import Counter
import csv
from pathlib import Path
from sqlite3 import connect
import unittest

from retail.__main__ import compare, load

DATA = Path(__file__).parent / "retail" / "data"
CUSTOMERS = "(((A join B) join C) join D)"
PRODUCTS = "(A join (B join (C join D)))"
BOTH = "((A join B) join (C join D))"


def records(file):
    with (DATA / file).open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))[1:]


class RetailTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = connect(":memory:")
        cls.addClassCleanup(cls.db.close)
        load(cls.db)
        cls.buyers = dict(records("customers.csv"))
        cls.orders = {o: (c, d) for o, c, d in records("invoices.csv")}
        cls.goods = {p: (s, n) for p, s, n in records("products.csv")}
        cls.lines = records("lines.csv")

    def test_extract(self):
        self.assertEqual(tuple(map(len, [self.buyers, self.orders, self.lines, self.goods])),
                         (406, 487, 9536, 1788))
        self.assertEqual(self.db.execute("PRAGMA foreign_key_check").fetchall(), [])
        duplicates = Counter(tuple(row[1:]) for row in self.lines)
        self.assertEqual(sum(n - 1 for n in duplicates.values()), 191)
        self.assertEqual(len({code for code, _ in self.goods.values()}), 1784)

    def case(self, country, term):
        payload, choice, native, result, outcomes, optimum = compare(self.db, country, term)
        # Independent line-by-line lookup. Do not deduplicate equal purchases.
        expected = []
        for line, order, product, qty in self.lines:
            buyer, day = self.orders[order]
            code, name = self.goods[product]
            if self.buyers[buyer] == country and term.upper() in name.upper():
                expected.append((int(line), int(order), day, country, code, name, int(qty)))
        self.assertEqual(result, expected)
        self.assertTrue(native)
        self.assertEqual(len(outcomes), 5)
        self.assertTrue(all(o["ABCD"] == len(result) for o in outcomes.values()))
        self.assertEqual(self.db.execute("SELECT name FROM sqlite_temp_master").fetchall(), [])
        return payload, choice["plan"], len(result), outcomes, optimum["plan"]

    def test_france(self):
        payload, choice, n, costs, optimum = self.case("France", "MUG")
        self.assertEqual((choice, n, optimum), (CUSTOMERS, 8, CUSTOMERS))
        self.assertEqual(payload["estimates"]["ABC"], 164)
        self.assertEqual(costs[CUSTOMERS], {"AB": 8, "ABC": 170, "ABCD": 8})
        self.assertEqual(sorted(sum(x.values()) for x in costs.values()), [186, 209, 394, 9714, 9737])

    def test_united_kingdom(self):
        _, choice, n, costs, optimum = self.case("United Kingdom", "mug")
        self.assertEqual((choice, n, optimum), (PRODUCTS, 179, PRODUCTS))
        self.assertEqual(costs[PRODUCTS], {"CD": 193, "BCD": 193, "ABCD": 179})
        self.assertEqual(sorted(sum(x.values()) for x in costs.values()), [565, 826, 9447, 9908, 18529])

    def test_uniform_estimate_picks_wrong_tree(self):
        payload, choice, n, costs, optimum = self.case("United Kingdom", "CANDLE")
        self.assertEqual((choice, n, optimum), (BOTH, 267, PRODUCTS))
        self.assertEqual(payload["estimates"]["CD"], 480)
        self.assertEqual(costs[choice]["CD"], 283)
        self.assertEqual((sum(costs[choice].values()), sum(costs[optimum].values())), (1004, 833))

    def test_filters_can_match_separately_but_not_together(self):
        _, _, n, _, _ = self.case("Iceland", "MUG")
        self.assertEqual(n, 0)

    def test_missing_leaf_is_reported(self):
        with self.assertRaisesRegex(ValueError, "No customers or products"):
            compare(self.db, "France", "not sold in this extract")


if __name__ == "__main__":
    unittest.main()

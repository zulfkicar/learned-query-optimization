"""Check the signed row differences and figure without the source workbook."""
import csv
import json
import unittest
from xml.etree import ElementTree

from retail import impact


class ImpactTest(unittest.TestCase):
    def setUp(self):
        with (impact.ROOT / "impact.csv").open(encoding="utf8", newline="") as stream:
            rows = list(csv.reader(stream))
        self.rows = [(*r[:4], *map(int, r[4:])) for r in rows[1:]]
        self.results = json.loads((impact.ROOT / "repeats.json").read_bytes())

    def test_every_week_and_answer_type(self):
        for name in ("watch", "volume"):
            rows = [r for r in self.rows if r[0] == name]
            stats = self.results[name]
            for week, actual in stats["weeks"].items():
                self.assertEqual(sum(r[-1] for r in rows if r[1] == week), actual["rows_saved"])
            for group in ("empty_answers", "nonempty_answers"):
                hits = [r for r in rows if bool(r[4]) == (group == "nonempty_answers")]
                self.assertEqual(sum(r[-1] for r in hits), stats[group]["rows_saved"])
            self.assertEqual(stats["methods"]["frequency"]["total_extra"] -
                             stats["methods"]["learned"]["total_extra"], sum(r[-1] for r in rows))

    def test_figure(self):
        picture = impact.figure(self.rows)
        self.assertEqual(picture, (impact.ROOT / "impact.svg").read_text(encoding="utf8"))
        root = ElementTree.fromstring(picture)
        self.assertEqual(len(root.findall(".//{*}circle")), 10)
        self.assertIn("Without Finland / HEARTS: -15", picture)

    def test_wrong_sign_or_duplicate(self):
        first = self.rows[0]
        with self.assertRaises(ValueError):
            impact.figure([(*first[:-1], -first[-1]), *self.rows[1:]])
        with self.assertRaises(ValueError):
            impact.figure([*self.rows, first])

"""Public command examples and boundary conditions. No model training."""

import json
from pathlib import Path
import unittest
from inputs import verify_inputs, partition
from plan import expression, graph, solve
from search import Space

ROOT = Path(__file__).resolve().parent


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.demo = json.loads((ROOT / "example.json").read_bytes())

    def test_change_order(self):
        base = solve(self.demo)
        self.assertEqual(base["estimated_cost_without_root"], 70)
        self.assertEqual(base["plan"], "((A join B) join (C join D))")
        self.demo["estimates"]["AB"] = 400
        self.assertNotEqual(base["plan"], solve(self.demo)["plan"])

    def test_reject_invalid_tree_or_sizes(self):
        for edges in (
            ["AB", "BC", "AC"],
            ["AB", "AB", "CD"],
            ["AB", "AA", "CD"],
            ["AD", "BCD", "AX"],
        ):
            with self.assertRaises(ValueError):
                solve(dict(self.demo, edges=edges))
        for value in (0, True, -100, 1.5):
            with self.assertRaises(ValueError):
                solve(dict(self.demo, sizes=dict(self.demo["sizes"], A=value)))

    def test_missing_or_invalid_estimates(self):
        for values in [
            {},
            dict(self.demo["estimates"], AD=1),
            dict(self.demo["estimates"], AB=-1),
        ]:
            with self.assertRaises(ValueError):
                solve(dict(self.demo, estimates=values))

    def test_three_table_ties(self):
        q = dict(
            sizes=dict(A=10, B=20, C=20), edges=["AB", "BC"], estimates=dict(AB=0, BC=0)
        )
        for mode in ("output", "peak", "both"):
            self.assertEqual(solve(q, mode)["optimal_trees"], 2)

    def test_saved_case(self):
        entry = json.loads((ROOT / "evidence.json").read_bytes())
        sizes = dict(A=48, B=192, C=48, D=48, E=48)
        space = Space(graph(sizes, entry["edges"], *entry["case"][:2]))
        self.assertEqual(len(space.trees), 18)
        self.assertEqual(len(set(expression(t, 31) for t in space.trees)), 18)
        truth = space.oracle({int(k): v for k, v in entry["actual"].items()}, "output")
        self.assertEqual(min(truth), 635)
        for name, rows in entry["estimates"].items():
            selected = space.checked({int(k): v for k, v in rows.items()}, "output")[0]
            self.assertEqual(selected, entry["plan_ids"][name])
            self.assertEqual(
                [truth[i] for i in selected],
                [760 if name == "frequency" else 7038] * 20,
            )

    def test_train_partition(self):
        cases = verify_inputs()
        for family in range(9):
            train, test = partition(cases, family)
            self.assertTrue(all(k[0] != family for k in train))
            self.assertTrue(all(k[0] == family for k in test))
        with self.assertRaises(ValueError):
            partition(cases, 9)


if __name__ == "__main__":
    unittest.main()

"""Independent checks. Only seed 900000..900008 data and derived fixtures."""

import itertools as it
import unittest
from dataclasses import replace
import numpy as np
import data
import models
from search import Space, permutations, MODES


def decode(seq):
    nodes = set(range(len(seq) + 2))
    edges = []
    for i, v in enumerate(seq):
        leaf = min(nodes - set(seq[i:]))
        edges.append((v, leaf))
        nodes.remove(leaf)
    return edges + [tuple(nodes)]


def shape(edges):
    def rooted(v, parent):
        return (
            "("
            + "".join(
                sorted(
                    rooted(b, v)
                    for e in edges
                    if v in e
                    for b in e
                    if b != v and b != parent
                )
            )
            + ")"
        )

    return min(rooted(v, -1) for v in range(len(edges) + 1))


def relabel(c, p):
    # Reverse each table's column order as well as the edge orientation.
    tables = [None] * len(p)
    for v, i in enumerate(p):
        tables[i] = tuple(reversed(c.tables[v]))
    return replace(
        c,
        tables=tuple(tables),
        edges=tuple(
            (p[b], len(c.tables[b]) - 1 - j, p[a], len(c.tables[a]) - 1 - i)
            for a, i, b, j in reversed(c.edges)
        ),
    )


def mapped(s, p):
    return sum(1 << p[i] for i in data.members(s))


def tiny(c):
    return replace(c, tables=tuple(tuple(col[:6] for col in t) for t in c.tables))


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = data.dev_cases()
        cls.rows = {c.key: models.features(c) for c in cls.cases}
        cls.truth = {c.key: data.label(c) for c in cls.cases}
        cls.train = [(k, x, cls.truth[k]) for k, x in cls.rows.items()]

    def test_prufer_inventory(self):
        actual = []
        for n in (5, 6):
            classes = {}
            for seq in it.product(range(n), repeat=n - 2):
                e = decode(seq)
                classes.setdefault(shape(e), e)
            self.assertEqual(len(classes), 3 if n == 5 else 6)

            def code(es):
                adj = np.zeros((n, n), dtype=int)
                for u, v in es:
                    adj[u, v] = adj[v, u] = 1
                return min(
                    "".join(str(adj[a, b]) for a, b in it.combinations(p, 2))
                    for p in it.permutations(range(n))
                )

            actual.extend(sorted(map(code, classes.values())))
        ids = [data.bits(len(e) + 1, e, range(len(e) + 1)) for e in data.FAMILIES]
        self.assertEqual(actual, ids)
        self.assertEqual(len({shape(e) for e in data.FAMILIES}), 9)

        for f, want in [
            (1, [2, 1, 1]),
            (4, [2, 1, 1, 1]),
            (6, [3, 1, 1]),
            (7, [2, 2, 1]),
        ]:
            adj = self.cases[f].links()
            center = max(range(len(adj)), key=lambda v: len(adj[v]))

            def length(v, u):
                return 1 + sum(length(w, v) for w in adj[v] if w != u)

            self.assertEqual(
                sorted((length(v, center) for v in adj[center]), reverse=True), want
            )

    def test_edges_and_relabelling(self):
        for f in range(9):
            c = data.generate(f, 0, "split", "misaligned")
            p = permutations(c)[0]
            b = relabel(c, p)
            for i, j in enumerate(p):
                for v, col in c.links()[i].items():
                    self.assertEqual(c.tables[i][col], b.tables[j][b.links()[j][p[v]]])
            left = data.label(tiny(c), True)
            right = data.label(tiny(b), True)
            self.assertEqual({mapped(s, p): v for s, v in left.items()}, right)
            rows = models.features(c)
            self.assertEqual(
                {replace(r, mask=mapped(r.mask, p)) for r in rows},
                set(models.features(b)),
            )

    def test_multiplicity_and_zero(self):
        c = tiny(self.cases[0])
        equal = replace(c, tables=tuple(((1,) * 6,) for t in c.tables))
        self.assertEqual(
            data.label(equal, True), {s: 6 ** s.bit_count() for s in data.masks(c)}
        )
        different = replace(equal, tables=(((2,) * 6,),) + equal.tables[1:])
        vals = data.label(different, True)
        self.assertTrue(all(v == 0 for s, v in vals.items() if s & 1 and s != 1))

    def test_equal_query_weight_and_backoff(self):
        w = models.weights(self.train)
        offset = 0
        for k, rows, y in self.train:
            self.assertAlmostEqual(sum(w[offset : offset + len(rows)]), 1)
            offset += len(rows)

        offsets, limits = models.reference(self.train)
        self.assertEqual(set(offsets), {0})
        self.assertFalse(limits)
        self.assertEqual(models.weighted([(9, 2), (1, 3)], 50), 1)
        # Controlled references only, no extra labels or training.
        k, x, y = self.train[0]
        at20 = [((i, 0, "x", "r"), x, y) for i in range(20)]
        self.assertFalse(models.reference(at20[:-1])[1])
        self.assertTrue(models.reference(at20)[1])
        self.assertFalse(
            models.reference([((0, 0, "x", i), x, y) for i in range(20)])[1]
        )

    def test_gate(self):
        rows = self.train[0][1]
        for r in rows:
            for spread, gap in it.product((0, 2), repeat=2):
                expected = (
                    float(spread == 0) if r.k == 2 else ((spread == 0) + (gap == 0)) / 2
                )
                self.assertEqual(
                    models.gate(
                        replace(r, spread=spread, gap=gap), {r.k: ((0, 1), (0, 1))}
                    ),
                    expected,
                )

    def test_hist(self):
        _, top, p = models.summary([4] * 5)
        self.assertEqual((top, sum(p)), ({4: 5, 1: 0}, 1))
        _, top, p = models.summary([4, 3, 2, 1])
        self.assertEqual(top, {1: 1, 2: 1})
        self.assertEqual(p[2], models.Fraction(1, 28))
        c = self.cases[0]
        uniform = replace(c, tables=tuple((tuple(range(1, 17)) * 3,) for _ in c.tables))
        for r in models.features(uniform):
            self.assertEqual(r.fixed, (48 * 3 ** (r.k - 1),) * 3)
        # Preserve full frequencies by swapping positions of two non-top keys.
        c = self.cases[1]
        t = c.tables[0]
        vals = list(t[0])
        top = models.summary(vals)[1]
        i, j = next(
            (i, j)
            for i, x in enumerate(vals)
            for j, y in enumerate(vals)
            if x != y and x not in top and y not in top
        )
        vals[i], vals[j] = vals[j], vals[i]
        altered = replace(c, tables=((tuple(vals), *t[1:]), *c.tables[1:]))
        self.assertNotEqual(c, altered)

        self.assertEqual(models.features(c), models.features(altered))

    def test_skew_invariance(self):
        for c in self.cases:
            for r in data.REGIMES:
                b = data.generate(c.family, 0, c.schema, r)
                self.assertEqual(c.sizes, b.sizes)
                self.assertEqual(permutations(c), permutations(b))
                self.assertEqual(
                    [v.graph for v in models.features(b)],
                    [v.graph for v in self.rows[c.key]],
                )

    def test_partial_peak_ties(self):
        sp = Space(self.cases[0])
        rows = {s: 100 if s.bit_count() == 4 else s for s in sp.proper}
        indices, ties, _, _ = sp.checked(rows, "peak")
        self.assertEqual(len(ties), 24)
        self.assertLess(len(set(indices)), len(ties))
        # Enumerate leaf orders of this star independently.
        center = max(range(5), key=lambda i: len(self.cases[0].links()[i]))
        trees = set()
        for perm in it.permutations(set(range(5)) - {center}):
            masks = tuple(sum(1 << i for i in (center, *perm[:j])) for j in (1, 2, 3))
            trees.add(masks)
        self.assertEqual(set(sp.trees), trees)
        truth = self.truth[self.cases[0].key]
        exact = [max(truth[s] for s in t) for t in trees]
        totals = sp.oracle(truth, "peak")
        self.assertEqual(
            (min(exact), max(exact)),
            (min(totals[i] for i in ties), max(totals[i] for i in ties)),
        )

    def test_exact_ties_and_permutations(self):
        # Independent recurrence on physically remapped masks.
        from functools import lru_cache

        for c in self.cases:
            sp = Space(c)
            self.assertEqual(len(sp.ranks), 20)
            for rows in (
                dict.fromkeys(sp.proper, 100),
                {s: self.truth[c.key][s] for s in sp.proper},
            ):
                for mode in MODES:
                    selected, ties, _, _ = sp.checked(rows, mode)
                    if len(set(rows.values())) == 1:
                        self.assertEqual(len(ties), len(sp.trees))
                    for p, idx in zip(permutations(c), selected):
                        values = {mapped(s, p): v for s, v in rows.items()}
                        values.update({1 << p[u]: n for u, n in enumerate(c.sizes)})
                        values[sp.root] = 0

                        @lru_cache(None)
                        def solve(s):
                            if s.bit_count() == 1:
                                return 0, ()
                            opts = []
                            for a in values:
                                b = s ^ a
                                if a & s != a or not (a & (s & -s)) or b not in values:
                                    continue
                                x, left = solve(a)
                                y, right = solve(b)
                                cost = (
                                    max(x, y, values[s])
                                    if mode == "peak"
                                    else x + y + values[s]
                                )
                                if mode == "both":
                                    cost += values[a] + values[b]
                                opts.append((cost, a, left + right + (s,)))
                            cost, _, parts = min(opts)
                            return cost, parts

                        self.assertEqual(
                            sorted(solve(sp.root)[1][:-1]),
                            sorted(mapped(s, p) for s in sp.trees[idx]),
                        )


if __name__ == "__main__":
    unittest.main()

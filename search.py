"""Connected subset DP and a separate exhaustive forest-merge oracle."""

import itertools as it
import random
from functools import lru_cache
from time import perf_counter
from data import masks, members, require

MODES = ("output", "both", "peak")


def permutations(case):
    rng = random.Random(700000 + 1000 * case.family + case.draw)
    return tuple(
        tuple(rng.sample(range(len(case.tables)), len(case.tables))) for _ in range(20)
    )


@lru_cache(None)
def forests(n, edges):
    # Distinct sets of internal clusters identify unordered binary trees.
    answers = set()

    def grow(parts, history):
        if len(parts) == 1:
            answers.add(tuple(sorted(history)))
            return
        for a, b in it.combinations(parts, 2):
            if any((u in a and v in b) or (v in a and u in b) for u, v in edges):
                merged = a | b
                cluster = sum(1 << v for v in merged)
                grow(
                    (parts - {a, b}) | {merged},
                    history + ([cluster] if len(parts) > 2 else []),
                )

    grow({frozenset([i]) for i in range(n)}, [])
    return tuple(sorted(answers))


class Space:
    def __init__(self, c):
        self.sizes = c.sizes
        n = len(c.tables)
        self.root = (1 << n) - 1
        self.proper = tuple(s for s in masks(c) if s.bit_count() > 1 and s != self.root)
        self.trees = forests(n, tuple((a, b) for a, _, b, _ in c.edges))
        self.index = {t: i for i, t in enumerate(self.trees)}
        self.splits = []
        legal = set(masks(c))
        for s in (*self.proper, self.root):
            # Connected children partitioning a connected parent must share an edge.
            pairs = [
                (a, s ^ a)
                for a in legal
                if a & s == a and a < (s ^ a) and s ^ a in legal
            ]
            self.splits.append((s, pairs))
        self.ranks = []
        for p in permutations(c):
            rank = {s: sum(1 << p[v] for v in members(s)) for s in legal}
            self.ranks.append(rank)

    def opt(self, rows, mode):
        require(mode in MODES and set(rows) == set(self.proper), "estimate coverage")
        require(
            all(type(x) is int and x >= 0 for x in rows.values()), "invalid estimate"
        )
        start = perf_counter()
        costs = {1 << i: 0 for i in range(len(self.sizes))}
        local = {1 << i: v for i, v in enumerate(self.sizes)}
        local.update(rows)
        local[self.root] = 0
        choices = {}
        for s, pairs in self.splits:
            vals = []
            for a, b in pairs:
                if mode == "peak":
                    v = max(costs[a], costs[b], local[s])
                else:
                    v = costs[a] + costs[b] + local[s]
                    if mode == "both":
                        v += local[a] + local[b]
                vals.append((v, a, b))
            costs[s] = min(vals)[0]
            choices[s] = [(a, b) for v, a, b in vals if v == costs[s]]
        core = perf_counter() - start
        selected = []
        for rank in self.ranks:
            clusters = []

            def walk(s):
                if s in choices:
                    low = rank[s] & -rank[s]
                    a, b = min(
                        choices[s],
                        key=lambda ab: rank[ab[0]]
                        if rank[ab[0]] & low
                        else rank[ab[1]],
                    )
                    if s != self.root:
                        clusters.append(s)
                    walk(a)
                    walk(b)

            walk(self.root)
            selected.append(self.index[tuple(sorted(clusters))])
        return costs[self.root], selected, core, perf_counter() - start - core

    def exhaustive(self, rows, mode, root=0):
        def charge(tree):
            if mode == "peak":
                return max(rows[s] for s in tree)
            work = sum(rows[s] for s in tree)
            return root + (work if mode == "output" else sum(self.sizes) + 2 * work)

        return [charge(t) for t in self.trees]

    def checked(self, rows, mode):
        value, indices, core, perm = self.opt(rows, mode)
        all_costs = self.exhaustive(rows, mode)
        require(
            value == min(all_costs) and all(all_costs[i] == value for i in indices),
            "DP mismatch",
        )
        # Peak-optimal trees can have locally suboptimal children. Include those too.
        return indices, [i for i, v in enumerate(all_costs) if v == value], core, perm

    def oracle(self, labels, mode):
        rows = {s: labels[s] for s in self.proper}
        selected, _, _, _ = self.checked(rows, mode)
        totals = self.exhaustive(rows, mode, labels[self.root])
        require(all(totals[i] == min(totals) for i in selected), "oracle mismatch")
        return totals

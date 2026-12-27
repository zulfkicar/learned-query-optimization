"""Recompute costs and comparisons from saved estimates without fitting any model."""

from pathlib import Path
from hashlib import sha256
import csv
import gzip
import itertools
import json
import math
import random
from functools import lru_cache
from statistics import mean
import numpy as np
from data import FAMILIES

ROOT = Path(__file__).resolve().parent
run = ROOT / "records"


def read(name, sha=None):
    b = (run / name).read_bytes()
    if sha is not None:
        assert sha256(b).hexdigest() == sha, name
    return json.loads(gzip.decompress(b) if name.endswith(".gz") else b)


def eq(x, y):
    assert math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-11), (x, y)


def valid(k):
    f, d, s, r = k
    return (
        0 <= f < 9
        and 0 <= d < 24
        and s in ("shared", "split")
        and r in ("uniform", "aligned", "misaligned")
    )


@lru_cache(None)
def legal(f):
    edges = FAMILIES[f]
    forest = set()
    for order in itertools.permutations(edges):
        part = {v: 1 << v for v in range(len(edges) + 1)}
        plan = []
        for u, v in order:
            m = part[u] | part[v]
            for j in part:
                if m >> j & 1:
                    part[j] = m
            plan.append(m)
        forest.add(tuple(sorted(plan[:-1])))
    return sorted(forest)


def cost(order, counts, mode, n):
    if mode == "peak":
        return max(counts[m] for m in order)
    terms = sum(counts[m] for m in order)
    if mode == "both":
        terms = 2 * terms + sum(counts[1 << j] for j in range(n))
    return terms + counts.get((1 << n) - 1, 0)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable the checks.")
    recorded = json.loads((ROOT / "evidence.json").read_bytes())
    for file, digest in recorded["source_hashes"].items():
        assert sha256((run / file).read_bytes()).hexdigest() == digest, file
    seal = read(
        "sealed.json",
        "861ad2a53ff4885f7ffc13521b9251b225d98a90078b587b4c7395e86c64a0c2",
    )
    assert seal["cases"] == 1296 and seal["selections"] == 855360
    cases = {
        tuple(k): {int(m): v for m, v in arr.items()}
        for k, arr in read("labels.json.gz")
    }
    assert len(cases) == 1296 and all(map(valid, cases))
    splits = read("splits.json", seal["splits"])
    assert len(splits) == 9
    reported = read("results.json")
    percase = read("queries.json.gz")
    perrows = {(tuple(row["id"]), row["mode"], row["arm"]): row for row in percase}
    assert len(perrows) == len(percase) == 1296 * 33
    arms = {
        "largest",
        "median",
        "distinct",
        "uniform16",
        "frequency",
        "graph",
        "schema",
        "stats",
        "graph_gate",
        "schema_gate",
        "stats_gate",
    }

    # Rebuild the robust median offset and gate boundaries directly from training counts.
    def support(k):
        y = cases[k]
        edges = FAMILIES[k[0]]
        n = len(edges) + 1
        vals = []
        for mask, label in y.items():
            count = mask.bit_count()
            if not 1 < count < n:
                continue
            sizes = [y[1 << i] for i in range(n) if mask >> i & 1]
            assert all(x in (48, 96, 192) for x in sizes)
            h = math.log1p(max(sizes))
            spread = h - math.log1p(min(sizes))
            gap = max(
                abs(math.log1p(y[1 << u]) - math.log1p(y[1 << v]))
                for u, v in edges
                if mask >> u & 1 and mask >> v & 1
            )
            vals.append((mask, count, label, max(sizes), math.prod(sizes), spread, gap))
        return vals

    data = {k: support(k) for k in cases}
    den = math.lcm(*(len(data[k]) for k in cases))

    def qtile(d, p):
        goal = (sum(d.values()) * p + 99) // 100
        for x in sorted(d):
            goal -= d[x]
            if goal <= 0:
                return x
        raise AssertionError("weighted quantile")

    def training_thresholds(held):
        from collections import Counter, defaultdict

        stats = defaultdict(lambda: [Counter(), Counter(), Counter(), set()])
        for key, vals in data.items():
            if key[0] == held:
                continue
            for m, sz, label, largest, prod, spread, gap in vals:
                diff = math.log1p(label) - math.log1p(largest)
                b = stats[sz]
                for j, v in enumerate((diff, spread, gap)):
                    b[j][v] += den // len(vals)
                b[3].add(key[:2])
        out = {}
        for sz, (res, x, y, keys) in stats.items():
            assert len(keys) >= 20
            out[sz] = (
                qtile(res, 50),
                qtile(x, 5),
                qtile(x, 95),
                qtile(y, 5),
                qtile(y, 95),
            )
        return out

    def check_controls(k, stats, p, gate):
        for m, sz, _, largest, prod, spread, gap in data[k]:
            offset, lo, hi, lo2, hi2 = stats[sz]
            s = str(m)
            assert p["largest"][s] == largest
            assert p["median"][s] == max(
                0, min(prod, round(math.expm1(math.log1p(largest) + offset)))
            )
            assert p["uniform16"][s] == round(prod / (16 ** (sz - 1)))
            expected = (
                float(lo <= spread <= hi)
                if sz == 2
                else (int(lo <= spread <= hi) + int(lo2 <= gap <= hi2)) / 2
            )
            assert expected == gate[s]
            if expected in (0.0, 1.0):
                for method in ("stats", "graph", "schema"):
                    assert (
                        p[method + "_gate"][s] == p[method if expected else "median"][s]
                    )
            for arm in p:
                assert type(p[arm][s]) is int and 0 <= p[arm][s] <= prod

    checks = 0
    with (ROOT / "cases.csv").open(newline="", encoding="utf-8") as stream:
        table = list(csv.DictReader(stream))
    assert len(table) == len(cases)
    keys = set()
    for r in table:
        key = int(r["family"]), int(r["draw"]), r["schema"], r["regime"]
        keys.add(key)
        for arm in ("frequency", "stats", "stats_gate"):
            eq(float(r[arm]), perrows[key, "output", arm]["regret"])
    assert keys == set(cases)
    for f, (train, test) in enumerate(splits):
        hold = list(map(tuple, test))
        assert len(hold) == 144 and len(train) == 1152
        assert set(hold) == {key for key in cases if key[0] == f}
        assert set(map(tuple, train)) == (set(cases) - set(hold))
        plans = read(f"plans-{f}.json.gz", seal["plans"][f"plans-{f}.json.gz"])
        preds = read(
            f"prediction-{f}.json.gz", seal["predictions"][f"prediction-{f}.json.gz"]
        )
        assert (
            [tuple(k) for k, _, _ in plans] == [tuple(k) for k, _, _ in preds] == hold
        )
        trees = legal(f)
        stats = training_thresholds(f)
        n = len(FAMILIES[f]) + 1
        for (key, positions, plans_for_case), (_, p, gate) in zip(plans, preds):
            k = tuple(key)
            assert set(p) == arms
            check_controls(k, stats, p, gate)
            rng = random.Random(700000 + 1000 * f + k[1])
            assert positions == [rng.sample(range(n), n) for _ in range(20)]
            labels = cases[k]
            assert set(map(int, gate)) == set().union(*trees)
            assert all(
                v in ((0, 1) if int(m).bit_count() == 2 else (0, 0.5, 1))
                for m, v in gate.items()
            )
            costs = {
                mode: [cost(t, labels, mode, n) for t in trees]
                for mode in ("output", "both", "peak")
            }
            assert len(plans_for_case) == 33
            for mode, arm, picks in plans_for_case:
                assert len(picks) == 20
                row = perrows[k, mode, arm]
                estimated = {int(mask): v for mask, v in p[arm].items()}
                # Prediction files contain proper joins only. Leaf sizes are known inputs.
                assert set(estimated) == set().union(*trees)
                with_leaves = {
                    **estimated,
                    **{1 << j: labels[1 << j] for j in range(n)},
                }
                charges = [cost(t, with_leaves, mode, n) for t in trees]
                opt = min(charges)
                winners = {i for i, v in enumerate(charges) if v == opt}
                assert set(picks) <= winners and row["selected"] == picks
                real = costs[mode]
                assert row["ties"] == len(winners) and row["tie_min"] == min(
                    real[i] for i in winners
                )
                assert row["tie_max"] == max(real[i] for i in winners)
                assert row["costs"] == [real[i] for i in picks] and row[
                    "oracle"
                ] == min(real)
                eq(
                    row["regret"],
                    mean(math.log1p(real[i]) - math.log1p(min(real)) for i in picks),
                )
                if mode == "output":
                    q = [
                        max(v + 1, labels[m] + 1) / min(v + 1, labels[m] + 1)
                        for m, v in sorted(estimated.items())
                    ]
                    assert row["q"] == q
                checks += len(picks)
        print(
            f,
            len(trees),
            "legal orders;",
            len(hold),
            "held cases; cumulative decisions",
            checks,
            flush=True,
        )
    assert checks == 855360
    # Check intervals, win/draw/loss counts, and every deletion estimate.
    for mode in ("output", "both", "peak"):
        for arm in sorted(arms):
            summary = reported[mode + "/" + arm]
            items = [
                (k, perrows[k, mode, arm], perrows[k, mode, "frequency"])
                for k in sorted(cases)
            ]
            estimates = [row["regret"] for _, row, _ in items]
            diffs = [row["regret"] - baseline["regret"] for _, row, baseline in items]
            fold = []
            for i in range(9):
                part = [d for (k, _, _), d in zip(items, diffs) if k[0] == i]
                assert len(part) == 144
                fold.append(mean(part))
                eq(fold[-1], summary["folds"][i]["paired"])
            rng = random.Random(43)
            samples = [
                mean([fold[int(9 * rng.random())] for _ in range(9)])
                for _ in range(2000)
            ]
            np.testing.assert_allclose(
                np.quantile(samples, [0.025, 0.975]),
                summary["interval"],
                rtol=0,
                atol=1e-12,
            )
            for i, omitted in enumerate(summary["omit"]):
                eq(omitted, mean(fold[:i] + fold[i + 1 :]))
            total = summary["total"]
            eq(total["mean"], mean(estimates))
            eq(total["p95"], np.quantile(estimates, 0.95))
            eq(total["paired"], mean(fold))
            assert [total[x] for x in ("wins", "ties", "losses")] == [
                sum(d < 0 for d in diffs),
                sum(d == 0 for d in diffs),
                sum(d > 0 for d in diffs),
            ]
            changes = sum(
                a != b
                for k, x, y in items
                for a, b in zip(x["selected"], y["selected"])
            )
            eq(changes / len(items) / 20, total["changes"])
            for k, row, baseline in items:
                eq(row["delta"], row["regret"] - baseline["regret"])
            if mode == "output":
                all_q = [v for k, row, _ in items for v in row["q"]]
                assert len(all_q) == 22608
                np.testing.assert_allclose(
                    np.quantile(all_q, [0.50, 0.95]),
                    [total["q50"], total["q95"]],
                    atol=1e-10,
                )
                print(
                    arm,
                    "mean regret %.6f, p95 %.6f, change %.6f"
                    % (total["mean"], total["p95"], total["paired"]),
                )
    primary = reported["output/stats_gate"]
    g, a, b = (
        reported["output/" + k]["total"] for k in ("stats_gate", "stats", "frequency")
    )
    assert (
        bool(
            g["paired"] <= -0.01
            and max(primary["omit"]) < 0
            and g["p95"] <= b["p95"] + 0.01
        )
        == reported["advance"]
    )
    assert (
        bool(g["mean"] < a["mean"] and g["p95"] <= a["p95"])
        == reported["gate_supported"]
    )
    print(
        "Verified",
        checks,
        "sealed plans; all 33 arm/objective summaries; primary difference, interval, advance, gate supported:",
        g["paired"],
        primary["interval"],
        reported["advance"],
        reported["gate_supported"],
    )


if __name__ == "__main__":
    main()

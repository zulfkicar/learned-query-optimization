"""Features have no label argument. Fit receives training records only."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import expm1, fsum, log, log1p, prod
from time import perf_counter
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from data import masks, members, require

ARMS = ("graph", "schema", "stats")
CONTROLS = ("largest", "median", "distinct", "frequency", "uniform16")
METHODS = CONTROLS + tuple(a + t for a in ARMS for t in ("", "_gate"))


def summary(values):
    counts = Counter(values)
    n = len(values)
    keys = sorted(range(1, 17), key=lambda k: (-counts[k], k))[:2]
    top = {k: counts[k] for k in keys}
    tail = Fraction(n - sum(top.values()), 14)
    dist = tuple(Fraction(top.get(k, tail), n) for k in range(1, 17))
    entropy = -fsum((x / n) * log(x / n) for x in sorted(counts.values()))
    return (
        (len(counts), max(counts.values()), entropy, *(v / n for v in top.values())),
        top,
        dist,
    )


def agg(xs):
    vals = sorted(xs)
    return (vals[0], fsum(vals) / len(vals), vals[-1])


@dataclass(frozen=True)
class Row:
    mask: int
    k: int
    largest: int
    bound: int
    graph: tuple
    schema: tuple
    stats: tuple
    fixed: tuple
    spread: float
    gap: float


def features(case, timing=None):
    start = perf_counter()
    hist = {
        (u, i): summary(col)
        for u, t in enumerate(case.tables)
        for i, col in enumerate(t)
    }
    if timing is not None:
        timing["summary"] = perf_counter() - start
    start = perf_counter()
    sizes = case.sizes
    logs = list(map(log1p, sizes))
    edgeinfo = {}
    for u, i, v, j in case.edges:
        a, ta, da = hist[u, i]
        b, tb, db = hist[v, j]
        # Only reconstructed distributions. No full histogram crosses an edge.
        dot = sum(x * y for x, y in zip(da, db))
        shared = set(ta) & set(tb)
        matches = sum(ta[k] * tb[k] for k in shared) / (sizes[u] * sizes[v])
        edgeinfo[u, i, v, j] = (
            max(a[0], b[0]),
            dot,
            (sum(ta[k] * tb[k] > 0 for k in shared), matches, float(dot)),
        )
    rows = []
    for s in masks(case):
        vs = members(s)
        k = len(vs)
        if k in (1, len(sizes)):
            continue
        edges = [e for e in case.edges if s >> e[0] & s >> e[2] & 1]
        degree = Counter(u for a, i, b, j in edges for u in (a, b))
        uses = Counter(col for a, i, b, j in edges for col in ((a, i), (b, j)))
        gaps = sorted(abs(logs[a] - logs[b]) for a, i, b, j in edges)
        z = sorted(logs[v] for v in vs)
        spread = z[-1] - z[0]
        graph = (
            k,
            len(edges),
            min(degree.values()),
            max(degree.values()),
            sum(d == 1 for d in degree.values()),
            *np.quantile(z, [0, 0.25, 0.5, 0.75, 1]),
            gaps[0],
            float(np.median(gaps)),
            gaps[-1],
        )
        schema = graph + (len(uses), *agg(uses.values()))
        stats = schema + tuple(
            x
            for group in ([hist[c][0] for c in uses], [edgeinfo[e][2] for e in edges])
            for col in zip(*group)
            for x in agg(col)
        )
        bound = prod(sizes[v] for v in vs)
        fixed = (
            round(Fraction(bound, prod(edgeinfo[e][0] for e in edges))),
            round(bound * prod(edgeinfo[e][1] for e in edges)),
            round(Fraction(bound, 16 ** len(edges))),
        )
        rows.append(
            Row(
                s,
                k,
                max(sizes[v] for v in vs),
                bound,
                graph,
                schema,
                stats,
                fixed,
                spread,
                gaps[-1],
            )
        )
    if timing is not None:
        timing["features"] = perf_counter() - start
    return rows


def weighted(values, q):
    # Left-continuous inverse empirical CDF, integer weights after common scaling.
    pairs = sorted(values)
    total = sum(w for x, w in pairs)
    seen = 0
    for x, w in pairs:
        seen += w
        if seen * 100 >= q * total:
            return x
    raise ValueError("empty distribution")


def reference(train):
    # Every graph is a tree, so cycle rank is always zero.
    from math import lcm

    scale = lcm(*(len(rows) for key, rows, y in train))
    buckets = defaultdict(list)
    for key, rows, y in train:
        for r in rows:
            item = (
                key[:2],
                log1p(y[r.mask]) - log1p(r.largest),
                r.spread,
                r.gap,
                scale // len(rows),
            )
            buckets[0].append(item)
            buckets[r.k].append(item)
    offsets, limits = {}, {}
    for k, items in buckets.items():
        enough = len({item[0] for item in items}) >= 20
        if enough or k == 0:
            offsets[k] = weighted([(x, w) for _, x, _, _, w in items], 50)
        if k and enough:
            limits[k] = tuple(
                tuple(
                    weighted([(item[i], item[-1]) for item in items], q)
                    for q in (5, 95)
                )
                for i in (2, 3)
            )
    return offsets, limits


def base(r, offsets):
    return log1p(r.largest) + offsets.get(r.k, offsets[0])


def gate(r, limits):
    if r.k not in limits:
        return 0.0
    a, b = limits[r.k]
    inside = a[0] <= r.spread <= a[1]
    return float(inside) if r.k == 2 else (inside + (b[0] <= r.gap <= b[1])) / 2


def weights(train):
    return np.array([1 / len(rows) for _, rows, _ in train for r in rows])


def fit(train):
    train = sorted(train, key=lambda t: t[0])
    require(len({k for k, _, _ in train}) == len(train), "duplicate training query")
    inner = {
        f: reference([t for t in train if t[0][0] != f])[0]
        for f in sorted({k[0] for k, _, _ in train})
    }
    target = [
        log1p(y[r.mask]) - base(r, inner[k[0]]) for k, rows, y in train for r in rows
    ]
    w = weights(train)
    models = {}
    for arm in ARMS:
        x = [getattr(r, arm) for _, rows, _ in train for r in rows]
        model = GradientBoostingRegressor(
            loss="absolute_error",
            n_estimators=80,
            max_depth=3,
            learning_rate=0.05,
            random_state=42,
        )
        models[arm] = model.fit(x, target, sample_weight=w)
    return (*reference(train), models)


def predict(rows, fitted):
    offsets, limits, models = fitted
    pred = {m: {} for m in METHODS}
    corrections = {a: models[a].predict([getattr(r, a) for r in rows]) for a in ARMS}
    gates = {}
    for i, r in enumerate(rows):
        z = base(r, offsets)
        gates[r.mask] = gate(r, limits)

        def invert(value):
            return min(r.bound, max(0, round(expm1(value))))

        for name, v in zip(CONTROLS, (r.largest, invert(z), *r.fixed)):
            pred[name][r.mask] = v
        for a in ARMS:
            correction = corrections[a][i]
            pred[a][r.mask] = invert(z + correction)
            pred[a + "_gate"][r.mask] = invert(z + gates[r.mask] * correction)
    return pred, gates

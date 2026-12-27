"""Synthetic trees, column ownership and two independent counting methods."""

import itertools as it
import random
import sqlite3
import time
from dataclasses import dataclass
from functools import lru_cache
from math import prod


def require(ok, message):
    if not ok:
        raise ValueError(message)


def forks(arms):
    edges = []
    for length in arms:
        parent = 0
        for _ in range(length):
            child = len(edges) + 1
            edges.append((parent, child))
            parent = child
    return edges


def bits(n, edges, order):
    pairs = {frozenset(e) for e in edges}
    return "".join(
        "1" if frozenset((i, j)) in pairs else "0" for i, j in it.combinations(order, 2)
    )


def canonical(n, edges):
    return min(bits(n, edges, p) for p in it.permutations(range(n)))


def families():
    shapes = [
        forks(a)
        for a in [
            (4,),
            (1, 1, 1, 1),
            (2, 1, 1),
            (5,),
            (1, 1, 1, 1, 1),
            (2, 1, 1, 1),
            (3, 1, 1),
            (2, 2, 1),
        ]
    ]
    shapes.append([(0, 1), (0, 2), (0, 3), (1, 4), (1, 5)])
    codes = sorted((len(e) + 1, canonical(len(e) + 1, e)) for e in shapes)
    require(len(set(codes)) == 9, "duplicate topology")
    return tuple(
        tuple(e for e, b in zip(it.combinations(range(n), 2), code) if b == "1")
        for n, code in codes
    )


FAMILIES = families()
REGIMES = ("uniform", "aligned", "misaligned")
DEV = tuple(range(900000, 900009))


@dataclass(frozen=True)
class Case:
    seed: int
    family: int
    draw: int
    schema: str
    regime: str
    # Each table is a tuple of columns. Each edge owns two local column indices.
    tables: tuple
    edges: tuple

    @property
    def key(self):
        return (self.family, self.draw, self.schema, self.regime)

    @property
    def sizes(self):
        return tuple(len(t[0]) for t in self.tables)

    def links(self):
        adj = [dict() for _ in self.tables]
        for u, i, v, j in self.edges:
            require(u != v and v not in adj[u], "bad edge")
            require(
                0 <= i < len(self.tables[u]) and 0 <= j < len(self.tables[v]),
                "bad column",
            )
            adj[u][v] = i
            adj[v][u] = j
        return adj


def generate(f, draw, schema, regime, development=True):
    require(
        f in range(9)
        and ((development and draw == 0) or (not development and draw in range(24))),
        "draw outside synthetic grid",
    )
    seed = DEV[f] if development else 100000 + 1000 * f + draw
    require(schema in ("shared", "split") and regime in REGIMES, "bad variant")
    rng = random.Random(seed)
    edges = FAMILIES[f]
    n = len(edges) + 1
    sizes = [rng.choice((48, 96, 192)) for _ in range(n)]
    colors = {0: 1}
    for _ in range(n):
        for a, b in edges:
            if a in colors:
                colors[b] = 3 - colors[a]
            elif b in colors:
                colors[a] = 3 - colors[b]
    tables = []
    columns = {}
    for u, size in enumerate(sizes):
        nbr = sorted(v for e in edges if u in e for v in e if v != u)
        for i, v in enumerate(nbr):
            columns[u, v] = i if schema == "split" else 0
        table = []
        for i in range(len(nbr) if schema == "split" else 1):
            r = random.Random(f"{seed}/{u}/{i}")
            vals = [r.randint(1, 16) for _ in range(size)]
            hot = r.sample(range(size), size // 2)
            if regime != "uniform":
                for j in hot:
                    vals[j] = 1 if regime == "aligned" else colors[u]
            r.shuffle(vals)
            table.append(tuple(vals))
        tables.append(tuple(table))
    return Case(
        seed,
        f,
        draw,
        schema,
        regime,
        tuple(tables),
        tuple((u, columns[u, v], v, columns[v, u]) for u, v in edges),
    )


def dev_cases():
    return [
        generate(f, 0, ("shared", "split")[f % 2], REGIMES[f % 3]) for f in range(9)
    ]


def members(mask):
    return tuple(i for i in range(mask.bit_length()) if mask >> i & 1)


@lru_cache(None)
def subsets(n, edges):
    # A subgraph of a tree is connected iff it has |V|-1 edges.
    return tuple(
        s
        for s in range(1, 1 << n)
        if sum(s >> a & s >> b & 1 for a, b in edges) == s.bit_count() - 1
    )


def masks(case):
    return subsets(len(case.tables), tuple((a, b) for a, _, b, _ in case.edges))


def python_counts(case):
    # Condition on one row, then independently extend each incident branch.
    # Read edge tuples directly, independently of SQL's adjacency map.
    @lru_cache(None)
    def visit(mask, u, parent, required):
        branches = []
        incoming = None
        for a, i, b, j in case.edges:
            if b == u:
                a, i, b, j = b, j, a, i
            if a != u:
                continue
            if b == parent:
                incoming = i
            elif mask >> b & 1:
                branches.append((b, i))
        return sum(
            prod(visit(mask, v, u, row[i]) for v, i in branches)
            for row in zip(*case.tables[u])
            if parent < 0 or row[incoming] == required
        )

    result = {s: visit(s, max(members(s)), -1, None) for s in masks(case)}
    visit.cache_clear()
    return result


def sql_for(adj, s, u, parent=-1):
    joins, factors = [], []
    for v, i in adj[u].items():
        if v == parent or not s >> v & 1:
            continue
        child = sql_for(adj, s, v, u)
        joins.append(f" JOIN ({child}) AS x{v} ON t.c{i}=x{v}.k")
        factors.append(f"x{v}.w")
    key = "" if parent < 0 else f"t.c{adj[u][parent]} AS k,"
    group = "" if parent < 0 else f" GROUP BY t.c{adj[u][parent]}"
    weight = "*".join(factors) or "1"
    return (
        f"SELECT {key} COALESCE(SUM({weight}),0) AS w FROM t{u} t"
        + "".join(joins)
        + group
    )


SQL_CPU = 0.0
SQL_WALL = 0.0


def label(case, tiny=False):
    global SQL_CPU, SQL_WALL
    require(
        len(case.tables) in (5, 6)
        and (
            case.seed in DEV
            or (
                case.family in range(9)
                and case.draw in range(24)
                and case.seed == 100000 + 1000 * case.family + case.draw
            )
        ),
        "not a benchmark case",
    )
    require(
        all(
            0 < len(c) <= (6 if tiny else 192) and len(c) == len(t[0])
            for t in case.tables
            for c in t
        ),
        "unsafe table",
    )
    adj = case.links()
    expected = python_counts(case)
    start = time.process_time()
    wall = time.perf_counter()

    def expired():
        return (
            max(
                SQL_CPU + time.process_time() - start,
                SQL_WALL + time.perf_counter() - wall,
            )
            >= 600
        )

    db = sqlite3.connect(":memory:")
    db.set_progress_handler(expired, 1000)
    result = {}
    try:
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute("PRAGMA threads=0")
        for u, t in enumerate(case.tables):
            db.execute(
                f"CREATE TABLE t{u}("
                + ",".join(f"c{i} INTEGER" for i in range(len(t)))
                + ")"
            )
            db.executemany(
                f"INSERT INTO t{u} VALUES (" + ",".join("?" * len(t)) + ")", zip(*t)
            )
        for s in masks(case):
            require(not expired(), "SQL budget")
            value = db.execute(sql_for(adj, s, min(members(s)))).fetchone()[0]
            require(
                type(value) is int and value == expected[s],
                ("count", case.key, s, value, expected[s]),
            )
            if tiny:
                names = ",".join(f"t{i}" for i in members(s))
                where = (
                    " AND ".join(
                        f"t{a}.c{i}=t{b}.c{j}"
                        for a, i, b, j in case.edges
                        if s >> a & s >> b & 1
                    )
                    or "1"
                )
                direct = db.execute(
                    f"SELECT COUNT(*) FROM {names} WHERE {where}"
                ).fetchone()[0]
                require(direct == value, "literal disagreement")
            result[s] = value
    finally:
        db.close()
        SQL_CPU += time.process_time() - start
        SQL_WALL += time.perf_counter() - wall
    require(max(SQL_CPU, SQL_WALL) < 600, "SQLite budget")
    return result

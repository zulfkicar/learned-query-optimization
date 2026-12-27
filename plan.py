"""Find an exact join plan for a small tree, or replay the worked example."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from collections import Counter
from data import require, members
from search import Space, MODES


@dataclass(frozen=True)
class GraphOnly:
    family: int
    draw: int
    sizes: tuple
    edges: tuple

    @property
    def tables(self):
        return range(len(self.sizes))


def subset(mask):
    return "".join(chr(65 + i) for i in members(mask))


def expression(tree, root):
    """Recover the two children of each cluster without relying on join order."""
    nodes = set(tree) | {1 << i for i in members(root)}

    def walk(parent):
        if parent.bit_count() == 1:
            return subset(parent)
        children = sorted(
            m
            for m in nodes
            if m != parent and m & parent == m and (parent ^ m) in nodes
        )
        require(len(children) == 2, "not a binary tree")
        a, b = children
        return f"({walk(a)} join {walk(b)})"

    return walk(root)


def graph(sizes, edges, family=0, draw=0):
    require(
        isinstance(sizes, dict) and 3 <= len(sizes) <= 6,
        "provide three to six table sizes",
    )
    names = "ABCDEF"[: len(sizes)]
    require(
        set(sizes) == set(names)
        and all(type(v) is int and v > 0 for v in sizes.values()),
        f"table names must be {names} with positive integer sizes",
    )
    require(
        isinstance(edges, list) and len(edges) == len(names) - 1,
        "a tree needs n-1 edges",
    )
    parts = {i: {i} for i in names}
    links = []
    for edge in edges:
        require(
            isinstance(edge, str) and len(edge) == 2 and set(edge) <= set(names),
            "unknown edge",
        )
        a, b = edge
        require(parts[a] != parts[b], "cycle or repeated edge")
        group = parts[a] | parts[b]
        for v in group:
            parts[v] = group
        links.append((names.index(a), 0, names.index(b), 0))
    return GraphOnly(family, draw, tuple(sizes[n] for n in names), tuple(links))


def solve(payload, mode="output"):
    require(
        isinstance(payload, dict) and set(payload) == {"sizes", "edges", "estimates"},
        "expected sizes, edges and estimates",
    )
    space = Space(graph(payload["sizes"], payload["edges"]))
    estimates = payload["estimates"]
    expected = {subset(i) for i in space.proper}
    require(
        isinstance(estimates, dict) and set(estimates) == expected,
        "required subsets: " + ", ".join(sorted(expected)),
    )
    rows = {s: estimates[subset(s)] for s in space.proper}
    plans, ties, _, _ = space.checked(rows, mode)
    cost = space.exhaustive(rows, mode)[plans[0]]
    return dict(
        plan=expression(space.trees[plans[0]], space.root),
        estimated_cost_without_root=cost,
        legal_trees=len(space.trees),
        optimal_trees=len(ties),
        objective=mode,
    )


def worked(mode):
    record = json.loads(Path(__file__).with_name("evidence.json").read_bytes())
    actual = {int(k): v for k, v in record["actual"].items()}
    sizes = {subset(i): n for i, n in actual.items() if i.bit_count() == 1}
    space = Space(graph(sizes, record["edges"], *record["case"][:2]))
    print(f"{len(space.trees)} legal plans. Objective: {mode}.")
    choices = {}
    for arm, rows in record["estimates"].items():
        choices[arm] = space.checked({int(k): v for k, v in rows.items()}, mode)[0]
    # Use measured counts only after all three plans have been chosen.
    costs = space.oracle(actual, mode)
    for arm, indices in choices.items():
        for i, n in sorted(Counter(indices).items()):
            print(
                f"{arm:12} {n:2}/20  {expression(space.trees[i], space.root)}  cost {costs[i]:,}"
            )
    print(f"Best possible: {min(costs):,}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("query", type=Path, nargs="?")
    ap.add_argument("--mode", choices=MODES, default="output")
    args = ap.parse_args()
    try:
        if args.query:
            print(
                json.dumps(
                    solve(json.loads(args.query.read_bytes()), args.mode), indent=2
                )
            )
        else:
            worked(args.mode)
    except (ValueError, OSError) as error:
        ap.error(str(error))


if __name__ == "__main__":
    main()

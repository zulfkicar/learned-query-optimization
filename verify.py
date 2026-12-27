"""Read-only verifier. Python 3.10+, standard library. Optional SVG output on stdout."""

import csv
import itertools
import json
import math
import random
import sys
from functools import lru_cache
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent
F, A, G = "frequency", "stats", "stats_gate"
arms = [F, A, G]
names = ["Frequency", "Always-on", "Gated"]
shapes = [
    "5-vertex star",
    "Fork (2, 1, 1)",
    "5-vertex path",
    "6-vertex star",
    "Fork (2, 1, 1, 1)",
    "Two adjacent hubs",
    "Fork (3, 1, 1)",
    "Fork (2, 2, 1)",
    "6-vertex path",
]
e = json.loads((ROOT / "evidence.json").read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(x, y):
    check(abs(x - y) < 1e-12, (x, y))


def mean(xs):
    xs = list(xs)
    return math.fsum(xs) / len(xs)


def quantile(xs, q):
    xs = sorted(xs)
    x = q * (len(xs) - 1)
    i = int(x)
    return xs[i] + (x - i) * (xs[i + 1] - xs[i])


def totals():
    with (ROOT / "cases.csv").open(newline="") as f:
        data = list(csv.DictReader(f))
    keys = [(int(r["family"]), int(r["draw"]), r["schema"], r["regime"]) for r in data]
    expected = itertools.product(
        range(9), range(24), ["shared", "split"], ["aligned", "misaligned", "uniform"]
    )
    check(sorted(keys) == list(expected), "incomplete or duplicated grid")
    values = {a: [float(r[a]) for r in data] for a in arms}
    check(
        all(math.isfinite(x) and x >= 0 for v in values.values() for x in v), "regret"
    )
    table = ["| Estimator | Mean | 95th percentile |", "|---|---:|---:|"]
    for a, name in zip(arms, names):
        v = values[a]
        s = e["recorded_summary"][a]
        close(mean(v), s["mean"])
        close(quantile(v, 0.95), s["p95"])
        table.append(f"| {name} | {mean(v):.6f} | {quantile(v, 0.95):.6f} |")
        for label, sign in zip(["wins", "ties", "losses"], [-1, 0, 1]):
            check(
                sum((x > y) - (x < y) == sign for x, y in zip(v, values[F]))
                == s[label],
                label,
            )
    delta = [x - y for x, y in zip(values[G], values[F])]
    diffs = [mean(x for k, x in zip(keys, delta) if k[0] == i) for i in range(9)]
    for x, y in zip(diffs, e["paired_by_family"], strict=True):
        close(x, y)
    omit = [mean(diffs[:i] + diffs[i + 1 :]) for i in range(9)]
    for x, y in zip(omit, e["omit"], strict=True):
        close(x, y)
    rng = random.Random(43)
    boot = [mean(rng.choices(diffs, k=9)) for _ in range(2000)]
    for p, t in zip([0.025, 0.975], e["interval"], strict=True):
        close(quantile(boot, p), t)

    def tally(a):
        return tuple(
            sum((x > y) - (x < y) == s for x, y in zip(values[G], values[a]))
            for s in (-1, 0, 1)
        )

    check(tally(F) == (151, 823, 322) and tally(A) == (0, 1264, 32), "pairing")
    ix = keys.index(tuple(e["case"]))
    for a in arms:
        close(
            values[a][ix],
            mean(math.log((1 + c) / (1 + e["oracle"])) for c in e["costs"][a]),
        )
    return diffs, "\n".join(table), tally(F), tally(A)


def mask(name):
    return sum(1 << (ord(c) - 65) for c in name)


def lookup(source, name):
    return source[str(mask(name))]


def worked():
    # A legal tree can be identified by its sorted non-root internal masks.
    adj = [mask(edge) for edge in e["edges"]]

    def connected(s):
        seen = s & -s
        while True:
            old = seen
            for edge in adj:
                if edge & s == edge and edge & seen:
                    seen |= edge
            if seen == old:
                return seen == s

    legal = {s for s in range(1, 32) if connected(s)}
    check(legal == set(map(int, e["actual"])), "example masks")

    @lru_cache(None)
    def trees(s):
        if s.bit_count() == 1:
            return [()]
        return sorted(
            tuple(sorted(x + y + ((s,) if s != 31 else ())))
            for a in legal
            if a & s == a and a < (s ^ a) and s ^ a in legal
            for x in trees(a)
            for y in trees(s ^ a)
        )

    orders = trees(31)
    check(len(orders) == 18, "tree count")
    actual = e["actual"]
    costs = [sum(actual[str(m)] for m in tree) + actual["31"] for tree in orders]
    check(min(costs) == e["oracle"], "oracle")
    for arm in arms:
        est = e["estimates"][arm]
        vals = [sum(est[str(m)] for m in tree) for tree in orders]
        ids = e["plan_ids"][arm]
        check(len(ids) == len(e["costs"][arm]) == 20, "permutation count")
        for i, c in zip(ids, e["costs"][arm]):
            check(
                0 <= i < len(orders) and vals[i] == min(vals) and costs[i] == c,
                "recorded plan",
            )
            check(
                set(orders[i])
                == {mask("AE"), mask("CD"), mask("ACDE" if arm == F else "ABE")},
                "divergent join",
            )
    return costs


ink, gray, teal, rust = "#182d43", "#43576b", "#006d70", "#a6381d"


class Figure:
    def __init__(self, height, title, description):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="{height}" viewBox="0 0 1040 {height}" role="img" aria-labelledby="t d">',
            f'<title id="t">{escape(title)}</title><desc id="d">{escape(description)}</desc>',
            f'<rect width="1040" height="{height}" fill="#ffffff"/>',
        ]
        self.text(36, 42, title, 25, ink, "start", 700)

    def text(self, x, y, s, size=18, color=ink, anchor="start", weight=400):
        self.parts.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-family="Helvetica, Arial, sans-serif" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{escape(str(s))}</text>'
        )

    def line(self, x1, y1, x2, y2, color=gray, width=2):
        self.parts.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>'
        )

    def rect(self, x, y, w, h, color):
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="{color}"/>'
        )

    def end(self):
        return "\n".join(self.parts + ["</svg>", ""])


def family_svg(diffs):
    fig = Figure(
        604,
        "How the gated model changed plan cost",
        "Gated minus frequency mean log regret. Only the two-hub family favors gating.",
    )
    fig.text(
        36,
        76,
        "Each shape has 144 paired queries. Positive values mean the gated plans cost more.",
        18,
        gray,
    )
    zero, scale = 386, 26600
    fig.text(36, 117, "Held-out shape", 17, gray, "start", 700)
    fig.text(zero, 117, "0", 17, ink, "middle", 700)
    for i in range(1, 5):
        x = zero + i * 0.005 * scale
        fig.text(x, 117, f"+{i * 0.005:.3f}", 16, gray, "middle")
        fig.line(x, 131, x, 519, "#d5dfe5", 1)
    fig.line(zero, 130, zero, 519, ink, 2)
    for i, (name, d) in enumerate(zip(shapes, diffs)):
        y = 152 + 43 * i
        fig.text(36, y + 6, str(i), 16, gray)
        fig.text(68, y + 6, name, 18)
        x = zero + d * scale
        color = teal if d < 0 else rust
        fig.line(zero, y, x, y, color, 3)
        if d < 0:
            fig.parts.append(
                f'<path d="M{x} {y - 7} l7 7 -7 7 -7 -7 Z" fill="{color}"/>'
            )
        else:
            fig.parts.append(f'<circle cx="{x}" cy="{y}" r="5.5" fill="{color}"/>')
        fig.text(1002, y + 6, f"{d:+.6f}", 17, color, "end", 700)
    fig.line(36, 534, 1004, 534, "#c4d0da", 1)
    fig.text(36, 574, "Mean across nine shapes", 19, ink, "start", 700)
    fig.text(1002, 574, f"{mean(diffs):+.6f}", 20, ink, "end", 700)
    fig.text(619, 574, "Difference in mean log regret", 17, gray, "middle")
    return fig.end()


def join_svg():
    actual = e["actual"]
    fig = Figure(
        536,
        "The first different join",
        "Two common pairs leave three inputs. Frequency combines AE with CD. Gated combines AE with B.",
    )
    fig.text(
        36,
        76,
        "Both plans first form A joined to E and C joined to D. Table B is still separate.",
        18,
        gray,
    )
    for x, key in [(253, "CD"), (520, "AE"), (787, "B")]:
        fig.rect(x - 99, 100, 198, 50, "#edf2f6")
        fig.text(
            x, 132, f"{key}    {lookup(actual, key):,} rows", 18, ink, "middle", 700
        )
    for arm, x, title, color, bg, mid, last, points in [
        (F, 268, "Frequency", teal, "#e4f4f2", "ACDE", "B", (253, 496)),
        (G, 772, "Gated", rust, "#fbece6", "ABE", "CD", (544, 787)),
    ]:
        for j, start in enumerate(points):
            end = x + (-65 if j == 0 else 65)
            fig.line(start, 150, end, 201, color, 2.5)
        fig.rect(x - 228, 200, 456, 133, bg)
        fig.text(x, 229, title, 20, color, "middle", 700)
        label = "CD + AE" if arm == F else "AE + B"
        fig.text(x, 266, f"{label}   →   {mid}", 22, ink, "middle", 700)
        est = lookup(e["estimates"][arm], mid)
        fig.text(
            x,
            306,
            f"Estimated {est:,}   |  Actual {lookup(actual, mid):,}",
            19,
            color,
            "middle",
            700,
        )
        fig.line(x, 333, x, 361, color, 2)
        fig.text(
            x,
            385,
            f"Join {last} last   →   {actual['31']:,} final rows",
            18,
            ink,
            "middle",
        )
        fig.line(x - 228, 410, x + 228, 410, "#b3c4d1", 1)
        cost = e["costs"][arm][0]
        fig.text(x, 451, f"{cost:,} total rows", 25, color, "middle", 700)
        fig.text(
            x,
            486,
            " + ".join(f"{lookup(actual, k):,}" for k in ("CD", "AE", mid, "ABCDE")),
            19,
            gray,
            "middle",
        )
    return fig.end()


def main():
    diffs, table, tf, ta = totals()
    costs = worked()
    svg = {"families.svg": family_svg(diffs), "joins.svg": join_svg()}
    if sys.argv[1:]:
        check(
            len(sys.argv) == 3 and sys.argv[1] == "--emit",
            "use --emit families.svg or --emit joins.svg",
        )
        sys.stdout.buffer.write(svg[sys.argv[2]].encode())
        return
    for name, body in svg.items():
        check((ROOT / name).read_bytes() == body.encode(), name)
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    check(table in text, "summary table")
    for key, label in [("ACDE", "Join AE with CD"), ("ABE", "Join AE with B")]:
        nums = [
            lookup(source, key)
            for source in (e["estimates"][F], e["estimates"][G], e["actual"])
        ]
        check(
            "| " + label + " | " + " | ".join(f"{x:,}" for x in nums) + " |" in text,
            "example table",
        )
    print(table)
    print("Gated wins/ties/losses vs frequency", tf, "vs always-on", ta)
    print(
        "Mean difference, interval, omission range",
        mean(diffs),
        e["interval"],
        (min(e["omit"]), max(e["omit"])),
    )
    print("Example frequency, gated, minimum", costs[1], costs[0], min(costs))
    print("Verified 1,296 case summaries, 9 families, 18 example trees, 2 SVG files.")


if __name__ == "__main__":
    main()

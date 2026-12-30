"""List every replay search for which learned and frequency costs differ."""
import argparse
from contextlib import ExitStack, closing
from datetime import date
import csv
from html import escape
from io import StringIO
import json
from pathlib import Path
import sqlite3

from data import require
from . import repeats as rp
from .measurement import check_query

ROOT = Path(__file__).parent


def differences(archive):
    with ExitStack() as stack, rp.threadpool_limits(limits=1):
        train = stack.enter_context(closing(sqlite3.connect(":memory:")))
        rp.load(train)
        catalogue = rp.catalogue(train)
        terms, _ = rp.predicates(train, catalogue)
        model = rp.fit(rp.listing_features(train, catalogue, terms), rp.training_labels(train, terms))
        dbs = rp.load_periods(archive, stack, rp.JAN + rp.REPLAY)
        january = {rp.week_name(s): dbs.pop(rp.week_name(s)) for s in rp.JAN}
        lists, _ = rp.freeze(january, catalogue)
        outcomes, seal = rp.replay(dbs, lists["watch"] | lists["volume"], model)
        saved = json.loads(rp.RESULT.read_bytes())
        require(seal == saved["choices_sha256"], "different replay decisions")
        for label, pairs in lists.items():
            for week, batch in outcomes.items():
                for country, term in sorted(pairs):
                    row = batch[country, term]
                    if isinstance(row, str) or not rp.savings(row):
                        continue
                    check_query(dbs[week], row)
                    first, second = (row.choice.plans[rp.METHODS.index(m)]
                                     for m in ("frequency", "learned"))
                    yield (label, week, country, term, row.answer, row.costs[first],
                           row.costs[second], rp.savings(row))


def table(rows):
    data = StringIO()
    writer = csv.writer(data, lineterminator="\n")
    writer.writerow("list week country term matches frequency learned saved".split())
    writer.writerows(rows)
    return data.getvalue()


def figure(rows):
    """Show every nonzero difference, with a common zero and signed row counts."""
    data = json.loads(rp.RESULT.read_bytes())
    seen = set()
    for key, week, country, term, matches, freq, learned, saving in rows:
        tag = key, week, country, term
        require(key in ("watch", "volume") and tag not in seen, "unexpected or duplicate search")
        require(0 <= matches <= min(freq, learned) and saving == freq - learned and saving != 0,
                "invalid costs")
        seen.add(tag)
    for series in ("watch", "volume"):
        subset = [r for r in rows if r[0] == series]
        stats = data[series]
        wins, ties, losses = stats["learned_win_tie_loss"]["frequency"]
        require(sum(x[-1] > 0 for x in subset) == wins and len(subset) == wins + losses,
                "effect counts")
        require(sum(x[-1] for x in subset) == stats["rows_saved"], "effect total")
    volume = [r for r in rows if r[0] == "volume"]
    wins, ties, losses = data["volume"]["learned_win_tie_loss"]["frequency"]
    ordered = sorted(volume, key=lambda x: x[-1], reverse=True)
    net = sum(x[-1] for x in ordered)
    rest = net - ordered[0][-1]
    require(len(ordered) == 10 and all(-65 <= x[-1] <= 150 for x in ordered), "revisit axes")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="570" '
           'viewBox="0 0 1060 570" role="img" aria-labelledby="t d">',
           '<title id="t">Popular searches: rows saved by changing the estimate</title>',
           f'<desc id="d">Learning saves {net} rows overall. Excluding the largest saving, '
           f'it produces {-rest} more. The other {ties} query costs tie.</desc>',
           '<rect width="1060" height="570" fill="white"/>',
           '<g font-family="Helvetica, Arial, sans-serif" fill="#182b3b">']

    def label(x, y, txt, size=17, weight=400, anchor="start", color="#182b3b"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}" fill="{color}">{escape(str(txt))}</text>')

    def pos(n):
        return 605 + 2.4 * n

    label(28, 36, "One purchase search reverses the overall result", 26, 700)
    label(28, 67, f"Frequency minus learned join rows. {wins} searches cost less with learning, "
          f"{losses} cost more and {ties} tied.", 18)
    for x, t in [(28, "Week"), (112, "Country"), (265, "Term")]:
        label(x, 111, t, 16, 700)
    label(580, 111, "More rows", 16, 700, "end", "#923e1f")
    label(633, 111, "Fewer rows", 16, 700, "start", "#005d77")
    for step in (-50, 0, 50, 100, 150):
        x = pos(step)
        stroke = "#526778" if step == 0 else "#d9e1e5"
        svg.append(f'<path d="M{x} 124 V482" stroke="{stroke}" stroke-width="1.4"/>')
        label(x, 505, step, 16, 400, "middle")
    for i, (_, day, country, term, _, _, _, saved) in enumerate(ordered):
        y = 143 + i * 36
        label(28, y + 6, f"{date.fromisoformat(day).day} Feb")
        label(112, y + 6, country)
        label(265, y + 6, term, 16)
        right = saved > 0
        colour = "#00657e" if right else "#a04620"
        svg.append(f'<path d="M605 {y} H{pos(saved)}" stroke="{colour}" stroke-width="4"/>')
        svg.append(f'<circle cx="{pos(saved)}" cy="{y}" r="5" fill="{colour}"/>')
        label(pos(saved)+(12 if right else -12), y+6, f"{saved:+d}", 17, 700,
              "start" if right else "end", colour)
    label(28, 545, f"All: {net:+d} rows saved. Without {ordered[0][2]} / {ordered[0][3]}: "
          f"{rest:+d}.", 18, 700)
    label(1028, 545, "UCI Online Retail · 7 Feb – 6 Mar 2011", 16, 400, "end", "#43576b")
    return "\n".join([*svg, "</g></svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, help="optional original UCI ZIP")
    parser.add_argument("--write", action="store_true", help="regenerate impact.csv and impact.svg")
    args = parser.parse_args()
    saved = ROOT / "impact.csv"
    if args.archive:
        rows = list(differences(args.archive))
    else:
        require(not args.write, "supply the UCI archive to regenerate")
        with saved.open(encoding="utf8", newline="") as file:
            rows = [(*r[:4], *map(int, r[4:])) for r in list(csv.reader(file))[1:]]
    for filename, content in [(saved, table(rows)), (ROOT / "impact.svg", figure(rows))]:
        if args.write:
            filename.write_text(content, encoding="utf8", newline="\n")
        else:
            require(filename.read_text(encoding="utf8") == content, f"check {filename.name}")
    print(len(rows), "differences across both workloads.")


if __name__ == "__main__":
    main()

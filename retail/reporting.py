"""Query-weighted summaries and paired uncertainty by whole search term."""

import numpy as np

from .estimates import METHODS, TREES
from .measurement import extremes

DRAWS = 2000
SEED = 43


def rounded(value):
    return round(float(value), 9)


def bootstrap(terms, values):
    """Each draw repeats *all* searches of the sampled words, including other weeks."""
    words, inverse, counts = np.unique(terms, return_inverse=True, return_counts=True)
    totals = np.zeros((len(words), values.shape[1]))
    np.add.at(totals, inverse, values)
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(len(words), np.full(len(words), 1 / len(words)), DRAWS)
    means = (weights @ totals) / (weights @ counts)[:, None]
    return np.percentile(means, [2.5, 97.5], axis=0).T


def paired(terms, values, baseline):
    delta = values[:, METHODS.index("learned")] - values[:, METHODS.index(baseline)]
    intervals = bootstrap(terms, delta)
    result = {"wins": int(sum(delta[:, 1] < 0)), "ties": int(sum(delta[:, 1] == 0)),
              "losses": int(sum(delta[:, 1] > 0))}
    for i, metric in enumerate(("optimal_fraction", "extra", "log_regret")):
        result[metric] = {"difference": rounded(delta[:, i].mean()),
                          "interval": list(map(rounded, intervals[i]))}
    return result


def summarize(rows, *, overall=False):
    terms = [r.choice.term for r in rows]
    best = [min(r.costs) for r in rows]
    values = np.empty((len(rows), len(METHODS), 3))
    methods = {}
    for i, name in enumerate(METHODS):
        extra = np.array([r.extra(i) for r in rows])
        regret = np.log1p(extra / (1 + np.asarray(best)))
        values[:, i] = np.column_stack((extra == 0, extra, regret))
        methods[name] = {
            "optimal": int(sum(extra == 0)), "optimal_fraction": rounded(np.mean(extra == 0)),
            "total_extra": int(extra.sum()), "mean_extra": rounded(extra.mean()),
            "median_extra": rounded(np.median(extra)), "p95_extra": rounded(np.percentile(extra, 95)),
            "max_extra": int(extra.max()), "mean_log1p_extra": rounded(np.log1p(extra).mean()),
            "mean_log_regret": rounded(regret.mean()), "median_log_regret": rounded(np.median(regret)),
            "p95_log_regret": rounded(np.percentile(regret, 95)), "max_log_regret": rounded(regret.max()),
        }
    baselines = METHODS[:-1] if overall else ("frequency",)
    return {
        "queries": len(rows), "terms": len(set(terms)), "minimum_rows": sum(best),
        "minimum_ties": sum(r.costs.count(min(r.costs)) > 1 for r in rows),
        "methods": methods,
        "learned_minus": {b: paired(terms, values, b) for b in baselines},
    }


def example(r, method):
    q = r.choice
    return {
        "week": q.week, "country": q.country, "term": q.term,
        "answer_rows": r.answer, "chosen": TREES[q.plans[method]],
        "cheapest": [t for t, c in zip(TREES, r.costs) if c == min(r.costs)],
        "tree_rows": list(r.costs), "extra": r.extra(method),
        "log_regret": rounded(r.regret(method)),
    }


def report(rows):
    groups = {
        "empty": [r for r in rows if not r.answer],
        "nonempty": [r for r in rows if r.answer],
        "1 customer": [r for r in rows if r.choice.customers == 1],
        "2-9 customers": [r for r in rows if 2 <= r.choice.customers < 10],
        "10+ customers": [r for r in rows if r.choice.customers >= 10],
    }
    for week in sorted({r.choice.week for r in rows}):
        groups[week] = [r for r in rows if r.choice.week == week]
    return {
        "bootstrap": {"draws": DRAWS, "seed": SEED, "unit": "term"},
        "all": summarize(rows, overall=True),
        "subsets": {k: summarize(v) if v else {"queries": 0} for k, v in groups.items()},
        "tree_order": list(TREES),
        "choices": {m: [sum(r.choice.plans[i] == t for r in rows) for t in range(len(TREES))]
                    for i, m in enumerate(METHODS)},
        "worst": {m: {k: example(r, i) for k, r in zip(("extra", "log_regret"), extremes(rows, i))}
                  for i, m in enumerate(METHODS)},
    }


def table(results):
    overall = results["all"]
    lines = [
        "# Join order on later purchases", "",
        f"{overall['queries']:,} generated country and term searches, "
        f"{overall['terms']:,} distinct held-out terms, three January 2011 weeks. "
        "The unit is a join output row, including the final answer.", "",
        "| Estimate | Optimal | Total extra | Mean extra | P95 extra | Max extra | Mean log regret |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    labels = ("Uniform", "Frequency", "Log tail", "Learned")
    for name, label in zip(METHODS, labels):
        m = overall["methods"][name]
        lines.append(f"| {label} | {m['optimal_fraction']:.2%} | {m['total_extra']:,} | "
                     f"{m['mean_extra']:.2f} | {m['p95_extra']:g} | {m['max_extra']:,} | "
                     f"{m['mean_log_regret']:.5f} |")
    lines.extend([
        "", "## Learned versus frequency", "",
        "The last column is the paired difference in mean log regret (learned minus "
        "frequency) with a 95% interval from 2,000 resamples of whole terms. "
        "Negative values favour learning. Each pair of percentages or means "
        "shows frequency first, then learned.", "",
        "| Searches | Queries | Terms | Optimal (%) | Mean extra rows | Log regret difference [95%] |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for name, group in {"All": overall, **results["subsets"]}.items():
        if not group["queries"]:
            lines.append(f"| {name} | 0 | - | - | - | - |")
            continue
        f, l = (group["methods"][m] for m in ("frequency", "learned"))
        effect = group["learned_minus"]["frequency"]["log_regret"]
        lo, hi = effect["interval"]
        lines.append(f"| {name} | {group['queries']:,} | {group['terms']} | "
                     f"{100*f['optimal_fraction']:.1f} / {100*l['optimal_fraction']:.1f} | "
                     f"{f['mean_extra']:.2f} / {l['mean_extra']:.2f} | "
                     f"{effect['difference']:+.5f} [{lo:+.5f}, {hi:+.5f}] |")
    lines.extend([
        "", "Dates identify week starts. Country size counts customers that week. "
        "Empty searches still produce intermediate rows. Resampling describes "
        "sensitivity to the observed words, not uncertainty about another retailer.", "",
        "[Protocol](PROTOCOL.md) · [Full summaries and worst searches](results.json)",
    ])
    return "\n".join(lines) + "\n"

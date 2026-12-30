"""Single-table statistics and one fitted correction for the retail chain."""

from dataclasses import dataclass
from functools import lru_cache
from math import expm1, log1p
from statistics import fmean

from sklearn.ensemble import GradientBoostingRegressor

from data import require
from plan import solve
from .__main__ import PRODUCT, size

METHODS = ("uniform", "frequency", "log_tail", "learned")
# Same order as the executable trees in retail.__main__.ORDERS.
TREES = (
    "(((A join B) join C) join D)",
    "(A join (B join (C join D)))",
    "((A join B) join (C join D))",
    "((A join (B join C)) join D)",
    "(A join ((B join C) join D))",
)


def catalogue(db):
    return {i: (sku, name) for i, sku, name in db.execute(
        "SELECT product_id, stock_code, upper(description) FROM products"
    )}


def vocabulary(products):
    return {w for _, name in products.values() for w in name.split()
            if len(w) >= 4 and w.isascii() and w.isalpha()}


def matching(db, term):
    return tuple(i for i, in db.execute(
        f"SELECT product_id FROM products WHERE {PRODUCT} ORDER BY product_id",
        {"term": term},
    ))


def predicates(db, products, development=None):
    """Apply the split before seeing countries, joins or answer sizes."""
    words = vocabulary(products)
    excluded = set()
    candidates = words
    if development is not None:
        old_words = vocabulary(development)
        old_names = [name for _, name in development.values()]
        candidates = {w for w in words if not any(w in name for name in old_names)
                      and not any(old in w for old in old_words)}
        # IDs are local. Re-evaluate even discarded aliases on this catalogue.
        excluded = {matching(db, word) for word in old_words} - {()}

    selected = {}
    aliases = 0
    for term in sorted(candidates, key=lambda w: (len(w), w)):
        ids = matching(db, term)
        require(ids, "word did not match its own catalogue")
        if ids in excluded:
            aliases += 1
        else:
            selected.setdefault(ids, term)
    return {term: ids for ids, term in selected.items()}, {
        "words": len(words), "development_overlap": len(words) - len(candidates),
        "development_aliases": aliases,
        "duplicate_filters": len(candidates) - aliases - len(selected),
        "terms": len(selected),
        "single_listing_terms": sum(len(ids) == 1 for ids in selected),
    }


@dataclass(frozen=True)
class Frequencies:
    head: dict
    mean: float
    log_mean: float

    @classmethod
    def collect(cls, db, table, key):
        # Keep only a bounded synopsis. No tail-key lookup at prediction time.
        rows = db.execute(f"SELECT {key}, count(*) AS n FROM {table} "
                          f"GROUP BY {key} ORDER BY n DESC, {key}")
        head = dict(rows.fetchmany(32))
        tail = [n for _, n in rows]
        if not tail:
            return cls(head, 0.0, 0.0)
        return cls(head, fmean(tail), expm1(fmean(map(log1p, tail))))

    def parts(self, ids):
        known = [self.head[i] for i in ids if i in self.head]
        return len(known), sum(known), len(ids) - len(known)


@dataclass(frozen=True)
class Listing:
    features: tuple
    frequency: float
    log_tail: float
    known: int
    remaining: int

    def correct(self, residual):
        if not self.remaining:
            return self.known
        prediction = expm1(log1p(self.frequency) + residual)
        return max(self.known + self.remaining, prediction)


def listing_features(db, products, terms):
    stats = Frequencies.collect(db, "lines", "product_id")
    result = {}
    for term, ids in terms.items():
        hits, known, remaining = stats.parts(ids)
        frequency = known + remaining * stats.mean
        names = [products[i][1] for i in ids]
        features = (
            log1p(len(ids)), log1p(hits), log1p(known), log1p(frequency),
            len(term), fmean(map(len, names)), fmean(len(s.split()) for s in names),
            fmean(term in s.split() for s in names),
            len({products[i][0] for i in ids}) / len(ids),
        )
        result[term] = Listing(features, frequency, known + remaining * stats.log_mean,
                               known, remaining)
    return result


def fit(listings, measured_cd):
    require(listings.keys() == measured_cd.keys(), "unpaired development terms")
    residuals = [log1p(measured_cd[t]) - log1p(x.frequency) for t, x in listings.items()]
    model = GradientBoostingRegressor(
        loss="squared_error", n_estimators=60, max_depth=2, min_samples_leaf=20,
        learning_rate=0.05, random_state=42,
    )
    return model.fit([x.features for x in listings.values()], residuals)


@lru_cache(maxsize=8192)
def choose(a, b, c, d, ab, abc, cd):
    # Identical payloads are frequent, especially with one matching listing.
    result = solve({
        "sizes": dict(A=a, B=b, C=c, D=d), "edges": ["AB", "BC", "CD"],
        "estimates": dict(AB=ab, BC=c, CD=cd, ABC=abc, BCD=cd),
    })
    require(result["legal_trees"] == len(TREES), "unexpected search space")
    return TREES.index(result["plan"])


@dataclass(frozen=True)
class Choice:
    week: str
    term: str
    country: str
    customers: int
    listings: int
    plans: tuple


def plan_week(db, week, products, terms, model):
    """One immutable decision vector per search. No measured join sizes."""
    buyers = {}
    for i, country in db.execute("SELECT customer_id, country FROM customers"):
        buyers.setdefault(country, []).append(i)
    n, b, c = (size(db, table) for table in ("customers", "invoices", "lines"))
    stats = Frequencies.collect(db, "invoices", "customer_id")
    country_counts = {}
    for country, ids in sorted(buyers.items()):
        _, known, remaining = stats.parts(ids)
        ab = known + remaining * stats.mean
        country_counts[country] = (len(ids), round(ab), round(ab * c / b))

    items = listing_features(db, products, terms)
    corrections = model.predict([x.features for x in items.values()])
    choices = []
    for (term, x), correction in zip(items.items(), corrections, strict=True):
        d = len(terms[term])
        estimates = (x.frequency, x.log_tail, x.correct(correction))
        for country, (a, ab, abc) in country_counts.items():
            uniform = choose(a, b, c, d, round(b * a / n), round(c * a / n),
                             round(c * d / len(products)))
            others = tuple(choose(a, b, c, d, ab, abc, round(cd)) for cd in estimates)
            choices.append(Choice(week, term, country, a, d, (uniform, *others)))
    return tuple(choices)

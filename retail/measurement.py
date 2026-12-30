"""Measure joined rows after planning. Keep the reference rows in memory only."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import log1p

from data import require
from .__main__ import QUERY, compare, size
from .estimates import Choice, METHODS, TREES

AB = "customers JOIN invoices USING (customer_id)"
BC = "invoices JOIN lines USING (invoice_id)"
CD = "lines JOIN products USING (product_id)"
ABC = AB + " JOIN lines USING (invoice_id)"
BCD = BC + " JOIN products USING (product_id)"
ABCD = ABC + " JOIN products USING (product_id)"


def by_listing(db, relation):
    return dict(db.execute(f"SELECT product_id, count(*) FROM {relation} GROUP BY product_id"))


def training_labels(db, terms):
    counts = by_listing(db, CD)
    return {term: sum(counts[i] for i in ids) for term, ids in terms.items()}


@dataclass(frozen=True)
class Measurement:
    choice: Choice
    ab: int
    bc: int
    cd: int
    abc: int
    answer: int

    @property
    def costs(self):
        # Two proper joins per tree, followed by the common final answer.
        return tuple(self.answer + n for n in (
            self.ab + self.abc, 2 * self.cd, self.ab + self.cd,
            self.bc + self.abc, self.bc + self.cd,
        ))

    def extra(self, method):
        costs = self.costs
        return costs[self.choice.plans[method]] - min(costs)

    def regret(self, method):
        return log1p(self.extra(method) / (1 + min(self.costs)))


def measure(db, terms, choices):
    """Group actual joined rows once; the predicates select unions of these groups."""
    ab = dict(db.execute(f"SELECT country, count(*) FROM {AB} GROUP BY country"))
    bc = size(db, BC)
    cd = by_listing(db, CD)
    abc = dict(db.execute(f"SELECT country, count(*) FROM {ABC} GROUP BY country"))
    bcd = by_listing(db, BCD)
    full = defaultdict(Counter)
    for country, item, n in db.execute(
        f"SELECT country, product_id, count(*) FROM {ABCD} GROUP BY country, product_id"
    ):
        full[country][item] = n

    require(sum(ab.values()) == size(db, "invoices"), "invoice total")
    require(bc == size(db, "lines") == sum(cd.values()) == sum(abc.values()), "line totals")
    require(cd == bcd and len(cd) == size(db, "products"), "listing coverage")
    require({k: v.total() for k, v in full.items()} == abc, "country totals")
    totals = Counter()
    for part in full.values():
        totals.update(part)
    require(totals == cd, "listing totals")
    require(len(choices) == len(terms) * len(ab) and
            {(q.term, q.country) for q in choices} ==
            {(term, country) for term in terms for country in ab}, "incomplete query grid")

    rows = []
    for q in choices:
        ids = terms[q.term]
        lines = sum(cd[i] for i in ids)
        answer = sum(full[q.country][i] for i in ids)
        rows.append(Measurement(q, ab[q.country], bc, lines, abc[q.country], answer))
    return rows


def check_query(db, row):
    """compare() materializes each tree and checks ordered tuples, not just sizes."""
    q = row.choice
    payload, chosen, native, result, outputs, _ = compare(db, q.country, q.term)
    require(native and len(result) == row.answer, "direct answer mismatch")
    require(payload["sizes"] == dict(A=q.customers, B=size(db, "invoices"),
                                    C=row.bc, D=q.listings), "leaf mismatch")
    require(chosen["plan"] == TREES[q.plans[0]], "uniform decision mismatch")
    require(tuple(outputs) == TREES, "tree labels changed")
    actual = dict(AB=row.ab, BC=row.bc, CD=row.cd, ABC=row.abc, BCD=row.cd, ABCD=row.answer)
    for label, counts in outputs.items():
        require(all(actual[k] == v for k, v in counts.items()), "materialized step mismatch")
        require(sum(counts.values()) == row.costs[TREES.index(label)], "tree cost mismatch")


def check_grid(db, rows):
    """Check the grouped counts using literal SQL predicates without grouping.

    Only the final SELECT depends on both parameters. Run the other checks
    once per distinct filter, with no reliance on the stored listing IDs.
    """
    country_counts, listing_counts = {}, {}
    bc = db.execute("SELECT count(*) FROM invoices i JOIN lines l "
                    "ON i.invoice_id = l.invoice_id").fetchone()[0]
    for row in rows:
        q = row.choice
        params = {"country": q.country, "term": q.term}
        if q.country not in country_counts:
            country_counts[q.country] = tuple(
                db.execute("SELECT count(*) FROM customers a JOIN invoices b "
                           "ON a.customer_id = b.customer_id " + suffix +
                           " WHERE a.country = :country", params).fetchone()[0]
                for suffix in ("", "JOIN lines l ON b.invoice_id = l.invoice_id")
            )
        if q.term not in listing_counts:
            listing_counts[q.term] = tuple(
                db.execute("SELECT count(*) FROM lines l " + extra +
                           "JOIN products p ON l.product_id = p.product_id "
                           "WHERE instr(upper(p.description), upper(:term)) > 0",
                           params).fetchone()[0]
                for extra in ("", "JOIN invoices i ON i.invoice_id = l.invoice_id ")
            )
        answer = sum(1 for _ in db.execute(QUERY, params))
        ab, abc = country_counts[q.country]
        cd, bcd = listing_counts[q.term]
        require((ab, bc, cd, abc, bcd, answer) ==
                (row.ab, row.bc, row.cd, row.abc, row.cd, row.answer), "literal join mismatch")


def extremes(rows, method):
    return max(rows, key=lambda r: r.extra(method)), max(rows, key=lambda r: r.regret(method))


def check_representatives(databases, rows):
    selected = set()
    for week in databases:
        weekly = [r for r in rows if r.choice.week == week]
        for sign in (1, -1):
            term = min((sign * r.choice.listings, r.choice.term) for r in weekly)[1]
            selected.update(r for r in weekly if r.choice.term == term)
    for i in range(len(METHODS)):
        selected.update(extremes(rows, i))
    for row in selected:
        check_query(databases[row.choice.week], row)
    return {"queries": len(selected), "materialized_trees": len(selected) * len(TREES),
            "empty": sum(r.answer == 0 for r in selected),
            "nonempty": sum(r.answer > 0 for r in selected)}

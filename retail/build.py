"""Reproduce the small four-table extract from UCI Online Retail (dataset 352)."""

import argparse
import csv
from datetime import date, timedelta
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ARCHIVE_SHA256 = "f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b"
DATA = Path(__file__).with_name("data")
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
EPOCH = date(1899, 12, 30)
START = (date(2010, 12, 6) - EPOCH).days


def source_rows(path):
    # Only the pinned XLSX: one sheet, Excel's 1900 calendar, text in sharedStrings.
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Expected the original Online Retail ZIP from UCI.")
    with ZipFile(BytesIO(raw)) as archive:
        data = archive.read("Online Retail.xlsx")
    with ZipFile(BytesIO(data)) as book:
        strings = ["".join(si.itertext()) for si in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        with book.open("xl/worksheets/sheet1.xml") as sheet:
            for _, row in ET.iterparse(sheet):
                if row.tag != NS + "row":
                    continue
                values = [""] * 8
                for cell in row:
                    col = ord(cell.get("r")[0]) - ord("A")
                    text = cell.findtext(NS + "v", "")
                    values[col] = strings[int(text)] if cell.get("t") == "s" else text
                row.clear()
                yield values


def tables(rows, *, start=START):
    header = "InvoiceNo StockCode Description Quantity InvoiceDate UnitPrice CustomerID Country"
    if next(rows) != header.split():
        raise ValueError("Unexpected input columns.")
    customers, invoices, products, lines = {}, {}, {}, []
    for inv, sku, name, qty, when, price, customer, country in rows:
        day = int(float(when))
        if not start <= day < start + 7:
            continue
        if (not inv.isdigit() or not customer or not name.strip() or not country
                or int(qty) <= 0 or float(price) <= 0 or not re.fullmatch(r"[0-9]{5}[A-Za-z]*", sku)):
            continue
        # Local IDs in first appearance order. Keep repeated lines even if identical.
        buyer, saved_country = customers.setdefault(customer, (len(customers) + 1, country))
        stamp = (EPOCH + timedelta(days=day)).isoformat()
        order, saved_buyer, saved_date = invoices.setdefault(inv, (len(invoices) + 1, buyer, stamp))
        if (saved_country, saved_buyer, saved_date) != (country, buyer, stamp):
            raise ValueError("Inconsistent customer country or invoice header.")
        item = products.setdefault((sku, name.strip()), len(products) + 1)
        lines.append((len(lines) + 1, order, item, int(qty)))
    return {
        "customers": (("customer_id", "country"), customers.values()),
        "invoices": (("invoice_id", "customer_id", "day"), invoices.values()),
        "lines": (("line_id", "invoice_id", "product_id", "quantity"), lines),
        "products": (("product_id", "stock_code", "description"),
                     [(key, *product) for product, key in products.items()]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Original UCI online+retail.zip")
    parser.add_argument("--out", type=Path, help="Export to a NEW directory instead of verifying")
    args = parser.parse_args()
    result = tables(source_rows(args.archive))
    if args.out:
        args.out.mkdir()
    for table, (header, rows) in result.items():
        buf = StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
        raw = buf.getvalue().encode("utf-8")
        name = table + ".csv"
        if args.out:
            (args.out / name).write_bytes(raw)
        elif (DATA / name).read_bytes().replace(b"\r\n", b"\n") != raw:
            raise ValueError(f"{name} differs from the UCI extract.")
        print(f"{name}: {len(rows):,} rows")


if __name__ == "__main__":
    main()

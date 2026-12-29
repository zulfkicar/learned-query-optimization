PRAGMA foreign_keys = ON;
PRAGMA temp_store = MEMORY;

CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    country TEXT NOT NULL
);

CREATE TABLE invoices (
    invoice_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers,
    day TEXT NOT NULL
);

CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    stock_code TEXT NOT NULL,
    description TEXT NOT NULL,
    UNIQUE (stock_code, description)
);

CREATE TABLE lines (
    line_id INTEGER PRIMARY KEY,
    invoice_id INTEGER NOT NULL REFERENCES invoices,
    product_id INTEGER NOT NULL REFERENCES products,
    quantity INTEGER NOT NULL CHECK (quantity > 0)
);

CREATE INDEX customer_country ON customers(country);
CREATE INDEX customer_invoices ON invoices(customer_id);
CREATE INDEX invoice_lines ON lines(invoice_id);
CREATE INDEX product_lines ON lines(product_id);

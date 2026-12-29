-- One result per invoice line, including lines repeated on the same invoice.
SELECT l.line_id, i.invoice_id, i.day, c.country, p.stock_code,
       p.description, l.quantity
FROM customers AS c
JOIN invoices AS i ON i.customer_id = c.customer_id
JOIN lines AS l ON l.invoice_id = i.invoice_id
JOIN products AS p ON p.product_id = l.product_id
WHERE c.country = :country
  AND instr(upper(p.description), upper(:term)) > 0
ORDER BY l.line_id;

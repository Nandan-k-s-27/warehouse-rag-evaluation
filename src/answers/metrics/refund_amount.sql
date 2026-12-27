/*
name: refund_amount
title: Refunds paid
unit: inr
allowed_roles: [staff]
phrases: [refunds paid, refund amount, value of refunds, how much did we refund, paid out in refunds, refunded]
description: >-
  Money paid back to customers, in INR, by the date of the return and not the date of the order.
*/
SELECT COALESCE(SUM(r.refund_amount), 0) AS value,
       COUNT(*) AS source_rows
FROM gold.fact_order_line AS l
JOIN gold.dim_store AS s USING (store_key)
JOIN gold.dim_product AS p USING (product_key)
JOIN gold.fact_return AS r USING (order_id, line_number)
WHERE r.return_date >= %(start)s AND r.return_date < %(end)s
  AND (%(city)s::text IS NULL OR s.city = %(city)s)
  AND (%(category)s::text IS NULL OR p.category = %(category)s);

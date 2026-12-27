/*
name: net_revenue
title: Net revenue
unit: inr
allowed_roles: [staff]
phrases: [net revenue, net sales, revenue, turnover]
description: >-
  Gross sales less discounts and less refunds, in INR. A refund counts against the date of the original order, not the date of the return.
*/
SELECT COALESCE(SUM(l.gross_amount - l.discount_amount - COALESCE(r.refund_amount, 0)), 0) AS value,
       COUNT(*) AS source_rows
FROM gold.fact_order_line AS l
JOIN gold.dim_store AS s USING (store_key)
JOIN gold.dim_product AS p USING (product_key)
LEFT JOIN gold.fact_return AS r USING (order_id, line_number)
WHERE l.order_date >= %(start)s AND l.order_date < %(end)s
  AND (%(city)s::text IS NULL OR s.city = %(city)s)
  AND (%(category)s::text IS NULL OR p.category = %(category)s);

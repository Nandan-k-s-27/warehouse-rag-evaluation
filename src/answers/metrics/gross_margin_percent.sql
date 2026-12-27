/*
name: gross_margin_percent
title: Gross margin
unit: percent
allowed_roles: [finance, store_manager]
phrases: [gross margin, margin, profit margin]
description: >-
  Gross sales less discounts and product cost, divided by gross sales less discounts, in percent. Refunds are not subtracted. Limited to finance and store managers.
*/
SELECT ROUND(100.0 * SUM(l.gross_amount - l.discount_amount - l.cost_amount)
             / NULLIF(SUM(l.gross_amount - l.discount_amount), 0), 2) AS value,
       COUNT(*) AS source_rows
FROM gold.fact_order_line AS l
JOIN gold.dim_store AS s USING (store_key)
JOIN gold.dim_product AS p USING (product_key)
WHERE l.order_date >= %(start)s AND l.order_date < %(end)s
  AND (%(city)s::text IS NULL OR s.city = %(city)s)
  AND (%(category)s::text IS NULL OR p.category = %(category)s);

-- A request that failed is neither refused nor answered.
ALTER TABLE ops.answer_log DROP CONSTRAINT answer_log_status_check;
ALTER TABLE ops.answer_log
    ADD CONSTRAINT answer_log_status_check
    CHECK (status IN ('answered', 'not_found', 'unsupported', 'refused', 'truncated', 'blocked', 'error'));

CREATE OR REPLACE VIEW ops.daily_health AS
SELECT asked_at::date AS day,
       COUNT(*) AS answers,
       ROUND(100.0 * AVG((status = 'not_found')::int), 1) AS declined_percent,
       ROUND(100.0 * AVG((status = 'unsupported')::int), 1) AS unsupported_percent,
       ROUND(100.0 * AVG((status = 'blocked')::int), 1) AS blocked_percent,
       ROUND(100.0 * AVG(fallback_used::int), 1) AS fallback_percent,
       ROUND(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY (latency_ms ->> 'total')::float8)::numeric, 0) AS p50_ms,
       ROUND(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY (latency_ms ->> 'total')::float8)::numeric, 0) AS p95_ms,
       SUM(cost_usd) AS cost_usd,
       ROUND(100.0 * AVG((status = 'error')::int), 1) AS error_percent
FROM ops.answer_log
WHERE question_id IS NULL -- the evaluation is not traffic
GROUP BY 1;

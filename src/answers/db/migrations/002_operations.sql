CREATE SCHEMA IF NOT EXISTS ops;

-- One row per answer. The question and the answer are not stored, because people type personal data.
CREATE TABLE ops.answer_log (
    answer_id     uuid PRIMARY KEY,
    asked_at      timestamptz NOT NULL DEFAULT now(),
    question_id   text,
    user_name     text NOT NULL,
    roles         text[] NOT NULL,
    route         text NOT NULL,
    metric        text,
    status        text NOT NULL,
    chunk_ids     text[] NOT NULL,
    model         text NOT NULL,
    fallback_used boolean NOT NULL,
    input_tokens  integer NOT NULL,
    output_tokens integer NOT NULL,
    cost_usd      numeric(12, 6) NOT NULL,
    latency_ms    jsonb NOT NULL
);
CREATE INDEX answer_log_asked_at ON ops.answer_log (asked_at);

-- Money is reserved before a paid call and settled after it, so that parallel requests cannot pass the limit.
CREATE TABLE ops.daily_spend (
    day          date PRIMARY KEY,
    spent_usd    numeric(12, 6) NOT NULL DEFAULT 0 CHECK (spent_usd >= 0),
    reserved_usd numeric(12, 6) NOT NULL DEFAULT 0 CHECK (reserved_usd >= 0)
);

CREATE TABLE ops.request_window (
    user_name    text NOT NULL,
    window_start timestamptz NOT NULL,
    requests     integer NOT NULL,
    PRIMARY KEY (user_name, window_start)
);

CREATE VIEW ops.daily_health AS
SELECT asked_at::date AS day,
       COUNT(*) AS answers,
       ROUND(100.0 * AVG((status = 'not_found')::int), 1) AS declined_percent,
       ROUND(100.0 * AVG((status = 'unsupported')::int), 1) AS unsupported_percent,
       ROUND(100.0 * AVG((status = 'blocked')::int), 1) AS blocked_percent,
       ROUND(100.0 * AVG(fallback_used::int), 1) AS fallback_percent,
       ROUND(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY (latency_ms ->> 'total')::float8)::numeric, 0) AS p50_ms,
       ROUND(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY (latency_ms ->> 'total')::float8)::numeric, 0) AS p95_ms,
       SUM(cost_usd) AS cost_usd
FROM ops.answer_log
WHERE question_id IS NULL -- the evaluation is not traffic
GROUP BY 1;

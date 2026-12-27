-- Additive indexes, HOT-update fillfactor, and answer_log domain checks.
CREATE INDEX IF NOT EXISTS request_window_start ON ops.request_window (window_start);
CREATE INDEX IF NOT EXISTS chunk_allowed_roles ON rag.chunk USING gin (allowed_roles);
CREATE INDEX IF NOT EXISTS chunk_validity ON rag.chunk (valid_from, valid_to);
CREATE INDEX IF NOT EXISTS chunk_embedding_model ON rag.chunk (embedding_model);
CREATE INDEX IF NOT EXISTS answer_log_live_asked_at ON ops.answer_log (asked_at) WHERE question_id IS NULL;

ALTER TABLE ops.daily_spend SET (fillfactor = 50);
ALTER TABLE ops.request_window SET (fillfactor = 50);

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'answer_log_route_check' AND conrelid = 'ops.answer_log'::regclass
    ) THEN
        ALTER TABLE ops.answer_log
            ADD CONSTRAINT answer_log_route_check
            CHECK (route IN ('document', 'metric', 'decline'));
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'answer_log_status_check' AND conrelid = 'ops.answer_log'::regclass
    ) THEN
        ALTER TABLE ops.answer_log
            ADD CONSTRAINT answer_log_status_check
            CHECK (status IN ('answered', 'not_found', 'unsupported', 'refused', 'truncated', 'blocked'));
    END IF;
END $$;

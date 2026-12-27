CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS rag;

CREATE TABLE rag.chunk (
    chunk_id        text PRIMARY KEY,
    source_id       text NOT NULL,
    title           text NOT NULL,
    body            text NOT NULL,
    owner           text NOT NULL,
    allowed_roles   text[] NOT NULL CHECK (cardinality(allowed_roles) > 0),
    valid_from      date NOT NULL,
    valid_to        date CHECK (valid_to > valid_from),
    content_hash    text NOT NULL,
    embedding_model text NOT NULL,
    embedding       vector(1024) NOT NULL,
    search_text     tsvector GENERATED ALWAYS AS (to_tsvector('english', title || ' ' || body)) STORED,
    updated_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX chunk_embedding ON rag.chunk USING hnsw (embedding vector_cosine_ops);
CREATE INDEX chunk_search    ON rag.chunk USING gin (search_text);
CREATE INDEX chunk_source    ON rag.chunk (source_id);

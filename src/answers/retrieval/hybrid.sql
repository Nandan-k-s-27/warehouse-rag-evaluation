-- One query, two searches, merged by rank (reciprocal rank fusion).
-- The role and date filter sits in `visible`, so both searches can only ever see what this user may read.
-- NOT MATERIALIZED lets Postgres push the filter down and use the vector index on a large table.
WITH visible AS NOT MATERIALIZED (
    SELECT chunk_id, embedding, search_text
    FROM rag.chunk
    WHERE allowed_roles && %(roles)s::text[]
      AND valid_from <= %(as_of)s::date
      AND (valid_to IS NULL OR valid_to > %(as_of)s::date)
),
nearest AS MATERIALIZED (
    SELECT chunk_id, embedding <=> %(query_vector)s::vector AS distance
    FROM visible
    WHERE %(use_vectors)s
    ORDER BY embedding <=> %(query_vector)s::vector
    LIMIT %(depth)s
),
dense AS (
    SELECT chunk_id, ROW_NUMBER() OVER (ORDER BY distance, chunk_id) AS position
    FROM nearest
),
words AS (
    -- Postgres joins the words with AND. A question in plain language needs OR.
    -- Hoist query lexemes once instead of re-tokenizing %(question)s per row.
    SELECT replace(plainto_tsquery('english', %(question)s)::text, ' & ', ' | ')::tsquery AS any_word,
           tsvector_to_array(to_tsvector('english', %(question)s)) AS query_lexemes
),
-- The length of a chunk for BM25 is its number of distinct lexemes. The released results were measured this way.
-- Counting every occurrence lowers words.mrr on the development questions: run the gate before changing it.
doc_lengths AS (
    SELECT v.chunk_id,
           v.search_text,
           length(v.search_text)::float8 AS words_in_chunk
    FROM visible AS v
    WHERE %(use_words)s
),
matches AS (
    SELECT d.chunk_id, t.lexeme, cardinality(t.positions) AS uses, d.words_in_chunk
    FROM doc_lengths AS d
    CROSS JOIN words
    CROSS JOIN LATERAL unnest(d.search_text) AS t
    WHERE d.search_text @@ words.any_word
      AND t.lexeme = ANY(words.query_lexemes)
),
-- BM25. The ranking functions of Postgres treat "vacation" and "many" alike; here a rare word counts for more.
-- The counts cover visible chunks only, so a score cannot reveal that a hidden document exists.
totals AS (
    SELECT COUNT(*)::float8 AS chunks, AVG(words_in_chunk)::float8 AS average_words
    FROM doc_lengths
),
rarity AS (
    SELECT lexeme, ln(1 + (chunks - COUNT(*) + 0.5) / (COUNT(*) + 0.5)) AS weight
    FROM matches CROSS JOIN totals
    GROUP BY lexeme, chunks
),
-- BM25 constants: k1 = 1.2 (term-frequency saturation), b = 0.75 (length norm); k1 + 1 = 2.2, 1 - b = 0.25.
scored AS (
    SELECT chunk_id,
           SUM(
               weight * uses * 2.2
               / NULLIF(uses + 1.2 * (0.25 + 0.75 * words_in_chunk / NULLIF(average_words, 0)), 0)
           ) AS bm25
    FROM matches JOIN rarity USING (lexeme) CROSS JOIN totals
    GROUP BY chunk_id
),
lexical AS (
    SELECT chunk_id, ROW_NUMBER() OVER (ORDER BY bm25 DESC, chunk_id) AS position
    FROM scored
    ORDER BY bm25 DESC, chunk_id
    LIMIT %(depth)s
),
-- Reciprocal rank fusion with k = 60. Aggregate before joining rag.chunk to fetch each row once.
fused AS (
    SELECT chunk_id, SUM(1.0 / (60 + position))::float8 AS score
    FROM (SELECT chunk_id, position FROM dense UNION ALL SELECT chunk_id, position FROM lexical) AS r
    GROUP BY chunk_id
)
SELECT c.chunk_id, c.source_id, c.title, c.body, f.score
FROM fused AS f
JOIN rag.chunk AS c USING (chunk_id)
ORDER BY f.score DESC, c.chunk_id
LIMIT %(limit)s;

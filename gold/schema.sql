-- Gold star schema. Money is INR with two decimals. Comments are read by people and by the document generator.
CREATE SCHEMA IF NOT EXISTS gold;

CREATE TABLE IF NOT EXISTS gold.dim_store (
    store_key  integer PRIMARY KEY,
    store_code text NOT NULL UNIQUE,
    store_name text NOT NULL,
    city       text NOT NULL,
    state      text NOT NULL,
    region     text NOT NULL,
    opened_on  date NOT NULL
);

CREATE TABLE IF NOT EXISTS gold.dim_product (
    product_key integer PRIMARY KEY,
    sku         text NOT NULL UNIQUE,
    name        text NOT NULL,
    category    text NOT NULL,
    brand       text NOT NULL,
    list_price  numeric(12, 2) NOT NULL CHECK (list_price > 0),
    unit_cost   numeric(12, 2) NOT NULL CHECK (unit_cost > 0)
);

-- One row per order line. A return refers to the line it reverses.
CREATE TABLE IF NOT EXISTS gold.fact_order_line (
    order_id        bigint NOT NULL,
    line_number     smallint NOT NULL,
    order_date      date NOT NULL,
    store_key       integer NOT NULL REFERENCES gold.dim_store,
    product_key     integer NOT NULL REFERENCES gold.dim_product,
    customer_key    integer NOT NULL,
    channel         text NOT NULL CHECK (channel IN ('store', 'online')),
    quantity        integer NOT NULL CHECK (quantity > 0),
    gross_amount    numeric(12, 2) NOT NULL CHECK (gross_amount >= 0),
    discount_amount numeric(12, 2) NOT NULL CHECK (discount_amount BETWEEN 0 AND gross_amount),
    cost_amount     numeric(12, 2) NOT NULL CHECK (cost_amount >= 0),
    PRIMARY KEY (order_id, line_number)
);
CREATE INDEX IF NOT EXISTS fact_order_line_date ON gold.fact_order_line (order_date, store_key);

CREATE TABLE IF NOT EXISTS gold.fact_return (
    order_id          bigint NOT NULL,
    line_number       smallint NOT NULL,
    return_date       date NOT NULL,
    quantity_returned integer NOT NULL CHECK (quantity_returned > 0),
    refund_amount     numeric(12, 2) NOT NULL CHECK (refund_amount >= 0),
    reason            text NOT NULL,
    PRIMARY KEY (order_id, line_number),
    FOREIGN KEY (order_id, line_number) REFERENCES gold.fact_order_line
);
CREATE INDEX IF NOT EXISTS fact_return_date ON gold.fact_return (return_date);

-- datasets metadata
CREATE TABLE IF NOT EXISTS datasets (
    id SERIAL PRIMARY KEY,
    name TEXT,
    uploaded_at TIMESTAMP DEFAULT now(),
    row_count INTEGER,
    col_count INTEGER
);

-- eda results (JSON + heatmap)
CREATE TABLE IF NOT EXISTS eda_results (
    id SERIAL PRIMARY KEY,
    dataset_id INTEGER REFERENCES datasets(id),
    eda_json JSONB,
    heatmap BYTEA,
    dist_images JSONB,
    created_at TIMESTAMP DEFAULT now()
);

-- reports and insights
CREATE TABLE IF NOT EXISTS reports (
    id SERIAL PRIMARY KEY,
    dataset_id INTEGER REFERENCES datasets(id),
    insights TEXT,
    report TEXT,
    created_at TIMESTAMP DEFAULT now()
);

-- modeling artifacts (store metrics + model bytes as bytea)
CREATE TABLE IF NOT EXISTS models (
    id SERIAL PRIMARY KEY,
    dataset_id INTEGER REFERENCES datasets(id),
    target_column TEXT,
    task TEXT,
    metrics JSONB,
    model BYTEA,
    created_at TIMESTAMP DEFAULT now()
);

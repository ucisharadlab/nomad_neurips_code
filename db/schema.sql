-- NOMAD experiment database schema.
-- Run via init_db() or: psql $DATABASE_URL -f schema.sql

CREATE TABLE IF NOT EXISTS experiments (
    id          SERIAL PRIMARY KEY,
    dataset     TEXT NOT NULL,
    method      TEXT NOT NULL,
    epsilon     FLOAT NOT NULL,
    created_at  TIMESTAMP DEFAULT NOW(),
    git_commit  TEXT,
    hardware    TEXT,
    config      JSONB
);

CREATE TABLE IF NOT EXISTS folds (
    id               SERIAL PRIMARY KEY,
    experiment_id    INT NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    fold_idx         INT,
    macro_f1         FLOAT,
    avg_cost         FLOAT,
    speedup          FLOAT,
    n_violations     INT,
    violated_classes INT[]
);

CREATE TABLE IF NOT EXISTS per_class_metrics (
    id            SERIAL PRIMARY KEY,
    fold_id       INT NOT NULL REFERENCES folds(id) ON DELETE CASCADE,
    class_idx     INT,
    class_name    TEXT,
    f1_score      FLOAT,
    role_model_f1 FLOAT,
    is_violation  BOOLEAN,
    exit_model    TEXT
);

CREATE TABLE IF NOT EXISTS cascade_traces (
    id             SERIAL PRIMARY KEY,
    experiment_id  INT NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    event_idx      INT,
    chain          INT[],
    prediction     INT,
    true_class     INT,
    total_cost     FLOAT,
    used_fallback  BOOLEAN,
    epoch          INT
);

-- Indexes for common query patterns.
CREATE INDEX IF NOT EXISTS idx_folds_experiment_id
    ON folds(experiment_id);

CREATE INDEX IF NOT EXISTS idx_per_class_fold_id
    ON per_class_metrics(fold_id);

CREATE INDEX IF NOT EXISTS idx_traces_experiment_id
    ON cascade_traces(experiment_id);

CREATE INDEX IF NOT EXISTS idx_experiments_dataset_method_epsilon
    ON experiments(dataset, method, epsilon);

CREATE INDEX IF NOT EXISTS idx_traces_epoch
    ON cascade_traces(experiment_id, epoch);

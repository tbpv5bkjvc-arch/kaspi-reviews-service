CREATE TABLE IF NOT EXISTS public.kaspi_niche_train_sample (
    product_id VARCHAR(64) NOT NULL,
    snapshot_date DATE NOT NULL,
    category_slug TEXT NOT NULL,
    brand TEXT NOT NULL,
    min_price NUMERIC(12, 2) NOT NULL,
    price_ratio_to_cat NUMERIC(12, 4),
    rating NUMERIC(4, 2) NOT NULL,
    reviews_count INTEGER NOT NULL,
    reviews_gain_prev_7d INTEGER NOT NULL,
    target_reviews_gain_7d INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_kaspi_niche_snapshot_date
    ON public.kaspi_niche_train_sample (snapshot_date);

CREATE INDEX IF NOT EXISTS idx_kaspi_niche_category
    ON public.kaspi_niche_train_sample (category_slug);

TRUNCATE TABLE public.kaspi_niche_train_sample;

\copy public.kaspi_niche_train_sample FROM '/docker-entrypoint-initdb.d/data.csv' WITH (FORMAT csv, HEADER true, ENCODING 'UTF8');

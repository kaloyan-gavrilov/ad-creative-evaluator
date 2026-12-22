CREATE EXTENSION IF NOT EXISTS vector;

-- A brand can own several Facebook pages (IKEA has two in the corpus). Train/test splits
-- are made on brands, never on pages, so that no brand leaks across the split.
CREATE TABLE brands (
    brand_id    text PRIMARY KEY,
    split       text CHECK (split IN ('train', 'val', 'test'))
);

CREATE TABLE advertisers (
    page_id     text PRIMARY KEY,
    brand_id    text REFERENCES brands,
    page_name   text NOT NULL,
    page_likes  integer NOT NULL CHECK (page_likes >= 0),
    categories  text[] NOT NULL
);

CREATE TABLE ads (
    ad_id            text PRIMARY KEY,
    page_id          text NOT NULL REFERENCES advertisers,
    source           text NOT NULL,
    country          text NOT NULL,
    segment          text NOT NULL,
    display_format   text NOT NULL,
    designed_static  boolean NOT NULL,
    start_date       date NOT NULL,
    last_seen_date   date NOT NULL,
    is_active        boolean NOT NULL,
    ad_text          text NOT NULL,
    ad_title         text NOT NULL,
    cta_type         text,
    link_url         text,
    image_file       text NOT NULL,
    image_width      integer NOT NULL,
    image_height     integer NOT NULL,
    CHECK (last_seen_date >= start_date)
);
CREATE INDEX ads_page_start ON ads (page_id, start_date);

COMMENT ON COLUMN ads.last_seen_date IS
    'For inactive ads the real end date. For active ads only the scrape date, so the run length is a lower bound.';

-- Labels written by a large vision model (the teacher).
CREATE TABLE teacher_labels (
    ad_id           text NOT NULL REFERENCES ads ON DELETE CASCADE,
    model           text NOT NULL,
    schema_version  text NOT NULL,
    label_reason    text NOT NULL,
    payload         jsonb NOT NULL,
    PRIMARY KEY (ad_id, model, schema_version)
);

-- Human triage of real ads: is this a designed static worth imitating?
CREATE TABLE human_verdicts (
    ad_id    text NOT NULL REFERENCES ads ON DELETE CASCADE,
    rater    text NOT NULL,
    verdict  text NOT NULL CHECK (verdict IN ('good', 'bad', 'skip')),
    PRIMARY KEY (ad_id, rater)
);

-- Several grouping methods are kept side by side so they can be compared.
CREATE TABLE campaign_members (
    method       text NOT NULL,
    ad_id        text NOT NULL REFERENCES ads ON DELETE CASCADE,
    campaign_id  text NOT NULL,
    PRIMARY KEY (method, ad_id)
);
CREATE INDEX campaign_members_campaign ON campaign_members (method, campaign_id);

-- No fixed vector size: the encoder is chosen later. Exact search is fast enough for a
-- few thousand ads, so there is no approximate index.
CREATE TABLE image_embeddings (
    ad_id      text NOT NULL REFERENCES ads ON DELETE CASCADE,
    model      text NOT NULL,
    embedding  vector NOT NULL,
    PRIMARY KEY (ad_id, model)
);

-- Every problem found while importing, including the ones that did not block a row.
CREATE TABLE import_issues (
    source    text NOT NULL,
    record    text NOT NULL,
    check_name text NOT NULL,
    severity  text NOT NULL CHECK (severity IN ('error', 'warning')),
    detail    text NOT NULL
);

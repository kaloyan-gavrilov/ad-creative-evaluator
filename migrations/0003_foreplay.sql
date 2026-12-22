-- Foreplay gives no page likes and no country, so both can be unknown now.
ALTER TABLE advertisers ALTER COLUMN page_likes DROP NOT NULL;
ALTER TABLE ads
    ALTER COLUMN country DROP NOT NULL,
    ALTER COLUMN segment DROP NOT NULL,
    ALTER COLUMN image_width DROP NOT NULL,
    ALTER COLUMN image_height DROP NOT NULL,
    ADD COLUMN contributor text NOT NULL DEFAULT 'author'
        CHECK (contributor IN ('author', 'cofounder')),
    ADD COLUMN pull_slices text[],
    ADD COLUMN curation text CHECK (curation IN ('kept', 'duplicate', 'rejected')),
    ADD COLUMN image_dhash text;

COMMENT ON COLUMN ads.contributor IS
    'Whose account collected the ad. Lets the co-founder''s ads be left out.';
COMMENT ON COLUMN ads.pull_slices IS
    'Queries that returned a Foreplay ad, such as ended_longest. The pull is not a random sample.';
COMMENT ON COLUMN ads.curation IS
    'Manual cleaning of the November 2026 pull. NULL when nobody has cleaned the ad.';
COMMENT ON COLUMN ads.image_dhash IS
    'Set by "adeval scan-images". 256-bit difference hash: close hashes are the same picture resized or recompressed.';
COMMENT ON COLUMN ads.image_file IS 'Path relative to the image folder of the Meta corpus.';

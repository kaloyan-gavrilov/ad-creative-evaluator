ALTER TABLE ads ADD COLUMN image_sha256 text;
CREATE INDEX ads_image_sha256 ON ads (image_sha256);

COMMENT ON COLUMN ads.image_sha256 IS
    'Set by "adeval scan-images". Equal hashes are byte-identical creatives.';

"""Normalise landing URLs so that two links to the same page compare equal."""

from urllib.parse import parse_qsl, unquote, urlencode, urlsplit

import tldextract

# Only the suffix list bundled with the package, so results do not depend on the network.
_extract = tldextract.TLDExtract(suffix_list_urls=())

# Many unrelated advertisers link here, so the domain says nothing about who they are.
SHARED_DOMAINS = frozenset(
    {
        "fb.me",
        "fb.com",
        "facebook.com",
        "instagram.com",
        "whatsapp.com",
        "wa.me",
        "threads.net",
        "m.me",
        "google.com",
        "doubleclick.net",
        "adform.net",
        "apple.com",
        "bit.ly",
        "shorturl.at",
        "tinyurl.com",
        "linktr.ee",
        "convertbuilder.com",
        "booksy.com",
        "doctoranytime.gr",
        "znanylekarz.pl",
        "trendyol.com",
        "emag.bg",
        "temu.com",
        "youtube.com",
        "youtu.be",
        "spotify.com",
        # Links that open an app, and ad servers.
        "app.link",
        "sng.link",
        "criteo.com",
        # Shops and review sites that brands send people to.
        "amazon.com",
        "amazon.ca",
        "amazon.co.uk",
        "amazon.de",
        "amazon.es",
        "amazon.fr",
        "amazon.it",
        "costco.com",
        "klipem.com",
        "sephora.com",
        "shopee.co.th",
        "target.com",
        "thekids-table.com",
        "thequalityedit.com",
        "ulta.com",
        "walmart.com",
    }
)

TRACKING_PREFIXES = ("utm_", "_x_", "_p_", "ext", "tw_", "hsa_", "be-")
TRACKING_KEYS = frozenset(
    {
        "fbclid",
        "gclid",
        "gbraid",
        "wbraid",
        "msclkid",
        "_gl",
        "ad_id",
        "adid",
        "campaign_id",
        "cid",
        "tag",
        "source",
        "ref",
        "ref_",
        "_pos",
        "_ss",
        "_psq",
        "_v",
        "_bg_fs",
        "_oak_mp_inf",
    }
)


def site(url: str | None) -> str | None:
    """Domain that identifies the advertiser, or None for shared platforms and bad links."""
    if not url:
        return None
    domain = _extract(url).top_domain_under_public_suffix.lower()
    return domain if domain and domain not in SHARED_DOMAINS else None


def landing_page(url: str | None) -> str | None:
    """A specific page of the advertiser's own site. None for home pages and shared platforms."""
    if not url or site(url) is None:
        return None
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    path = unquote(parts.path).rstrip("/").lower()
    query = sorted((k, v) for k, v in parse_qsl(parts.query) if not _is_tracking(k))
    if not path and not query:
        return None
    host = (parts.hostname or "").removeprefix("www.")
    return f"{host}{path}" + (f"?{urlencode(query)}" if query else "")


def _is_tracking(key: str) -> bool:
    key = key.lower()
    return key in TRACKING_KEYS or key.startswith(TRACKING_PREFIXES)

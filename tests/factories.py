from typing import Any


def raw_ad(ad_id: str = "1", **changes: Any) -> dict[str, Any]:
    """A valid corpus.jsonl row. Override only the fields a test is about."""
    row: dict[str, Any] = {
        "ad_archive_id": ad_id,
        "page_id": "100",
        "page_name": "Фирма",
        "page_like_count": 50,
        "page_categories": ["Shopping"],
        "country": "BG",
        "segment": "bulgarian_smb",
        "display_format": "IMAGE",
        "start_date": "2026-01-01",
        "end_date": "2026-01-11",
        "run_duration_days": 10,
        "is_active": True,
        "ad_text": "Кухни по поръчка",
        "ad_title": "",
        "cta_type": "SHOP_NOW",
        "link_url": "https://example.bg/kuhni",
        "image_path": "/somewhere/else/images/1.jpg",
        "image_w": 600,
        "image_h": 600,
    }
    return row | changes

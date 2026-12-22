from collections import Counter

import psycopg

from adeval.splits import (
    PageEvidence,
    assign_splits,
    choose_split,
    hash_split,
    merge_pages,
    same_pictures,
    split_fingerprint,
)


def test_each_kind_of_evidence_merges_pages() -> None:
    pages = [
        PageEvidence("1", "IKEA"),
        PageEvidence("2", " ikea "),
        PageEvidence("3", "Other", sites=frozenset({"ikea.com"})),
        PageEvidence("4", "IKEA", sites=frozenset({"ikea.com"})),
        PageEvidence("5", "A", image_hashes=frozenset({"x"})),
        PageEvidence("6", "B", image_hashes=frozenset({"x"})),
        PageEvidence("7", "Alone"),
    ]
    assert merge_pages(pages) == [["1", "2", "3", "4"], ["5", "6"], ["7"]]


def test_hash_split_shares() -> None:
    counts = Counter(hash_split(str(i)) for i in range(10_000))
    assert 0.68 < counts["train"] / 10_000 < 0.72
    assert 0.13 < counts["val"] / 10_000 < 0.17
    assert 0.13 < counts["test"] / 10_000 < 0.17


def test_merged_brand_never_moves_from_training_to_test() -> None:
    assert choose_split("1", {"train", "test"}) == "train"
    assert choose_split("1", {"val", "test"}) == "val"
    assert choose_split("1", {"test"}) == "test"


def test_new_pages_do_not_move_old_ones(conn: psycopg.Connection) -> None:
    add = "INSERT INTO advertisers VALUES (%s, NULL, %s, 0, '{}')"
    for i in range(50, 100):
        conn.execute(add, (str(i), f"Brand {i}"))
    assign_splits(conn)
    query = """SELECT page_id, split FROM advertisers JOIN brands USING (brand_id)
               WHERE page_id::int >= 50 ORDER BY 1"""
    before = conn.execute(query).fetchall()
    fingerprint = split_fingerprint(conn)
    assign_splits(conn)
    assert split_fingerprint(conn) == fingerprint
    # A smaller page id joins every second brand and becomes its brand id.
    for i in range(0, 50, 2):
        conn.execute(add, (str(i), f"Brand {i + 50}"))
    assign_splits(conn)
    assert conn.execute(query).fetchall() == before


def test_brand_name_given_by_hand_joins_pages() -> None:
    pages = [
        PageEvidence("1", "Lidl"),
        PageEvidence("2", "Lidl Bulgaria", brand="Lidl"),
        PageEvidence("3", "Lidl Bulgaria"),
        PageEvidence("4", "Other"),
    ]
    assert merge_pages(pages) == [["1", "2", "3"], ["4"]]


def test_same_pictures_ignores_flat_ones() -> None:
    picture, nearly = f"{2**100 - 1:064x}", f"{2**100 - 1 - 7:064x}"
    different, flat = f"{(2**100 - 1) << 120:064x}", f"{1:064x}"
    assert same_pictures([picture, different, nearly, flat, flat]) == [(0, 2)]
    assert same_pictures([]) == []


def test_reused_picture_and_page_without_meta_id_stay_on_one_side(
    conn: psycopg.Connection,
) -> None:
    for page_id, picture in (("foreplay:abc", 2**100 - 1), ("7", 2**100 - 2)):
        conn.execute("INSERT INTO advertisers VALUES (%s, NULL, %s, 0, '{}')", (page_id, page_id))
        conn.execute(
            """INSERT INTO ads (ad_id, page_id, source, display_format, designed_static,
                   start_date, last_seen_date, is_active, ad_text, ad_title, image_file,
                   image_dhash)
               VALUES (%s, %s, 's', 'IMAGE', true, '2026-01-01', '2026-01-01', true, '', '', '',
                   %s)""",
            (page_id, page_id, f"{picture:064x}"),
        )
    assign_splits(conn)
    assert conn.execute("SELECT DISTINCT brand_id FROM advertisers").fetchall() == [("7",)]

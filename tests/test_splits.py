from collections import Counter

import psycopg

from adeval.splits import (
    PageEvidence,
    assign_splits,
    choose_split,
    hash_split,
    merge_pages,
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

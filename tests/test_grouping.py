from datetime import date, timedelta

import psycopg

from adeval.grouping import AdFacts, assign_campaigns, group_baseline, group_v1

TEXT = "Кухни по поръчка с безплатна доставка до края на месеца"


def ad(
    ad_id: str,
    day: int = 0,
    text: str = TEXT,
    landing: str | None = None,
    image: str | None = None,
) -> AdFacts:
    return AdFacts(ad_id, date(2026, 1, 1) + timedelta(days=day), text, landing, image)


def test_baseline_uses_only_the_date() -> None:
    assert group_baseline([ad("1"), ad("2", text="x"), ad("3", day=1)]) == [["1", "2"], ["3"]]


def test_same_text_a_few_days_apart() -> None:
    assert group_v1([ad("1"), ad("2", day=3, text=f"🔥 {TEXT}!!!")]) == [["1", "2"]]


def test_same_day_but_different_offer() -> None:
    ads = [ad("1"), ad("2", text="Счетоводни услуги за малки фирми в София")]
    assert group_v1(ads) == [["1"], ["2"]]


def test_template_text_for_different_products() -> None:
    assert group_v1([ad("1", landing="a.bg/1"), ad("2", landing="a.bg/2")]) == [["1"], ["2"]]


def test_same_landing_page_with_new_text() -> None:
    ads = [ad("1", landing="a.bg/1"), ad("2", text="Съвсем друго послание", landing="a.bg/1")]
    assert group_v1(ads) == [["1", "2"]]


def test_same_image_when_text_says_nothing() -> None:
    assert group_v1([ad("1", text="", image="x"), ad("2", text="", image="x")]) == [["1", "2"]]


def test_empty_and_very_short_texts_are_not_evidence() -> None:
    assert group_v1([ad("1", text=""), ad("2", text="")]) == [["1"], ["2"]]
    assert group_v1([ad("1", text="Виж тук"), ad("2", text="Виж тук")]) == [["1"], ["2"]]


def test_weekly_relaunch_does_not_chain() -> None:
    groups = group_v1([ad(str(i), day=7 * i) for i in range(6)])
    assert groups == [["0", "1", "2"], ["3", "4", "5"]]


def test_order_of_input_does_not_matter() -> None:
    ads = [ad(str(i), day=i * 5 % 17) for i in range(8)]
    assert group_v1(ads) == group_v1(ads[::-1])


def test_assign_is_repeatable_and_skips_catalog_ads(conn: psycopg.Connection) -> None:
    conn.execute("INSERT INTO advertisers VALUES ('1', NULL, 'A', 0, '{}')")
    for ad_id, designed in (("10", True), ("11", True), ("12", False)):
        conn.execute(
            """INSERT INTO ads VALUES (%s, '1', 's', 'BG', 'x', 'IMAGE', %s, '2026-01-01',
               '2026-01-02', true, %s, '', NULL, NULL, 'a.jpg', 1, 1)""",
            (ad_id, designed, TEXT),
        )
    query = "SELECT * FROM campaign_members ORDER BY method, ad_id"
    assign_campaigns(conn)
    first = conn.execute(query).fetchall()
    assert [row for row in first if row[0] == "v1"] == [("v1", "10", "10"), ("v1", "11", "10")]
    assign_campaigns(conn)
    assert conn.execute(query).fetchall() == first

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import psycopg
import pytest
from PIL import Image

from adeval.degrade.pairs import MANIFEST, Triple
from adeval.embeddings import Embeddings, file_hash, merge_embeddings
from adeval.scorer.evaluate import accuracy, control_gap, evaluate, lead
from adeval.scorer.experiment import as_metrics, compare, differences, leads, run
from adeval.scorer.model import LinearScorer, train
from adeval.scorer.pairs import Matrix, Pair, PairSet, PairSource, Run, collect_pairs, compare_runs

RNG = np.random.default_rng(0)


def pair(
    number: int,
    source: PairSource = "degraded",
    kind: str = "clutter",
    split: str = "train",
    contributor: str = "author",
) -> Pair:
    strength = None if source == "longevity" else 0.5
    better, worse = f"b{number}", f"w{number}"
    return Pair(source, kind, better, worse, f"brand{number // 2}", split, contributor, strength)


def make_set() -> tuple[PairSet, Embeddings]:
    """Damage always lowers the first number of an embedding. Noise features are random."""
    pairs: list[Pair] = []
    vectors: dict[str, Matrix] = {}
    for i in range(240):
        split = "train" if i < 160 else "val"
        kind = ("clutter", "bad_crop")[i % 2]
        good = RNG.normal(size=16)
        bad = good + RNG.normal(scale=0.1, size=16)
        bad[0] -= 1
        harmless = good + RNG.normal(scale=0.01, size=16)
        vectors |= {f"b{i}": good, f"w{i}": bad, f"o{i}": harmless}
        pairs.append(pair(i, kind=kind, split=split))
        pairs.append(
            Pair("control", kind, f"o{i}", f"b{i}", f"brand{i // 2}", split, "author", 0.5)
        )
    noise: dict[str, Matrix] = {name: RNG.normal(size=3) for name in vectors}
    matrix = np.array(list(vectors.values()), np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    return PairSet(pairs, noise, "split"), Embeddings("m", list(vectors), matrix)


def test_accuracy_counts_ties_as_half_and_weighs_brands() -> None:
    result = accuracy(np.array([1.0, 2.0, 3.0, -1.0, 0.0]), ["a", "a", "a", "b", "b"])
    assert result.value == pytest.approx(0.7)
    assert result.per_brand == pytest.approx((1 + 0.25) / 2)
    assert (result.pairs, result.brands) == (5, 2)
    assert result.low <= result.value <= result.high


def test_interval_is_wider_when_pairs_share_brands() -> None:
    margins = np.repeat(RNG.choice([-1.0, 1.0], 40), 10)
    clustered = accuracy(margins, [str(i // 10) for i in range(400)])
    independent = accuracy(margins, [str(i) for i in range(400)])
    assert clustered.high - clustered.low > 2 * (independent.high - independent.low)


def test_broken_margins_are_refused() -> None:
    with pytest.raises(ValueError):
        accuracy(np.array([1.0, np.nan]), ["a", "b"])
    with pytest.raises(ValueError):
        evaluate([pair(1)], np.array([1.0, 2.0]))


def test_sources_are_never_mixed() -> None:
    pairs = [pair(0), pair(2), pair(4, "longevity", "still_running")]
    result = evaluate(pairs, np.array([1.0, 1.0, -1.0]))
    assert result["degraded/all"].value == 1
    assert result["longevity/all"].value == result["longevity/still_running"].value == 0
    assert "longevity/mild" not in result


def test_lead_and_control_gap() -> None:
    pairs = [pair(0), pair(2), pair(4, "control"), pair(6, "control")]
    margins = np.array([4.0, 4.0, 1.0, -1.0])
    assert control_gap(pairs, margins) == 0.25
    assert lead(margins, -margins, pairs)[0] == pytest.approx(0.5)


def test_training_finds_the_direction_and_is_symmetric(tmp_path: Path) -> None:
    better = RNG.normal(size=(200, 8))
    worse = better + RNG.normal(scale=0.2, size=(200, 8))
    worse[:, 3] -= 0.5
    scorer = train(better - worse, [str(i // 4) for i in range(200)], "test")
    assert np.argmax(np.abs(scorer.weights)) == 3
    assert (scorer.score(better) > scorer.score(worse)).mean() > 0.95
    scorer.save(tmp_path / "scorer.npz")
    loaded = LinearScorer.load(tmp_path / "scorer.npz")
    assert np.array_equal(loaded.score(better), scorer.score(better))
    assert (loaded.features, loaded.c) == ("test", scorer.c)


def test_a_feature_that_never_changes_is_harmless() -> None:
    rows = RNG.normal(size=(40, 3)) + 1
    rows[:, 2] = 0
    scorer = train(rows, [str(i) for i in range(40)], "test")
    assert np.isfinite(scorer.weights).all() and scorer.weights[2] == 0


def test_experiment_beats_noise_and_ignores_harmless_edits() -> None:
    data, embeddings = make_set()
    results = compare(data, embeddings, "degraded", "val")
    found = results["scorer"].accuracies
    assert found["degraded/all"].value > 0.95 > 0.7 > found["control/all"].value
    assert found["degraded/kind not in training"].value > 0.9
    assert results["noise"].accuracies["degraded/all"].value < 0.7
    assert (results["scorer"].control_gap or 1) < 0.2
    gained = leads(data, results, "val")
    assert gained.keys() == {"degraded"} and gained["degraded"][1] > 0
    metrics = as_metrics(results, gained)
    assert metrics["scorer/degraded/all/pairs"] == 80
    json.dumps(metrics, allow_nan=False)


def test_test_brands_do_not_influence_training() -> None:
    data, embeddings = make_set()
    vectors = dict(zip(embeddings.hashes, embeddings.vectors.astype(np.float64), strict=True))
    before = run(data.pairs, vectors, "m", "degraded", "val").scorer
    for p in data.pairs:
        if p.split == "val":
            vectors[p.better], vectors[p.worse] = vectors[p.worse], vectors[p.better]
    after = run(data.pairs, vectors, "m", "degraded", "val").scorer
    assert np.array_equal(before.weights, after.weights)


def test_measuring_on_training_brands_or_without_vectors_is_refused() -> None:
    data, embeddings = make_set()
    for split in ("train", "test"):  # The made-up set has no test brands.
        with pytest.raises(ValueError):
            compare(data, embeddings, "degraded", split)
    short = Embeddings("m", embeddings.hashes[1:], embeddings.vectors[1:])
    with pytest.raises(ValueError, match="1 of 720"):
        compare(data, short, "degraded", "val")


def test_pair_set_round_trip_and_cofounder_filter(tmp_path: Path) -> None:
    pairs = [pair(0), pair(1, contributor="cofounder")]
    noise = {h: np.arange(3.0) for p in pairs for h in (p.better, p.worse)}
    data = PairSet(pairs, noise, "abc")
    data.save(tmp_path / "set")
    loaded = PairSet.load(tmp_path / "set")
    assert loaded.pairs == pairs and loaded.split_fingerprint == "abc"
    assert loaded.fingerprint() == data.fingerprint()
    assert np.array_equal(differences(loaded.pairs, loaded.noise), np.zeros((2, 3)))
    alone = loaded.without_cofounder()
    assert alone.pairs == pairs[:1] and alone.fingerprint() != data.fingerprint()


def test_merging_embeddings() -> None:
    a = Embeddings("m", ["x", "y"], np.eye(2, dtype=np.float32))
    b = Embeddings("m", ["y", "z"], np.eye(2, dtype=np.float32)[::-1])
    merged = merge_embeddings([a, b])
    assert merged.hashes == ["x", "y", "z"]
    with pytest.raises(ValueError, match="mixed"):
        merge_embeddings([a, Embeddings("other", ["z"], np.eye(2, dtype=np.float32)[:1])])


def ad_run(name: str, days: int, active: bool = False, dhash: str | None = None) -> Run:
    return Run(name, dhash, days, active, "author")


def names(pairs: list[tuple[Run, Run]]) -> list[tuple[str, str]]:
    return [(longer.sha256, shorter.sha256) for longer, shorter in pairs]


def test_every_stopped_ad_meets_the_longest_one() -> None:
    ads = [ad_run("long", 90, True), ad_run("mid", 30), ad_run("short", 5)]
    assert names(compare_runs(ads)) == [("long", "mid"), ("long", "short")]


def test_unclear_run_lengths_give_no_pair() -> None:
    assert not compare_runs([ad_run("a", 30, True), ad_run("b", 20)])  # not twice as long
    assert not compare_runs([ad_run("a", 10, True), ad_run("b", 1)])  # only 9 days more
    assert not compare_runs([ad_run("a", 90, True), ad_run("b", 5, True)])  # b still runs
    assert not compare_runs([ad_run("a", 0), ad_run("b", 0)])


def test_the_same_picture_is_never_compared_with_itself() -> None:
    same = [ad_run("a", 90), ad_run("a", 5)]
    assert not compare_runs(same)
    close, other = "ff" * 32, "0f" * 32
    ads = [ad_run("a", 90, dhash=close), ad_run("b", 80, dhash=other), ad_run("c", 5, dhash=close)]
    assert names(compare_runs(ads)) == [("b", "c")]


def test_collected_pairs_use_the_split_of_the_database(
    conn: psycopg.Connection, tmp_path: Path
) -> None:
    images = tmp_path / "images"
    images.mkdir()
    start = date(2026, 1, 1)
    conn.execute("INSERT INTO brands VALUES ('1', 'test')")
    conn.execute("INSERT INTO advertisers VALUES ('1', '1', 'A', NULL, '{}')")
    for ad_id, days, active, contributor in (
        ("10", 90, True, "author"),
        ("11", 5, False, "cofounder"),
        ("12", 6, False, "author"),
    ):
        noise = RNG.integers(0, 255, (64, 64, 3), np.uint8)
        Image.fromarray(noise).save(images / f"{ad_id}.jpg")
        conn.execute(
            """INSERT INTO ads (ad_id, page_id, source, display_format, designed_static, start_date,
                   last_seen_date, is_active, ad_text, ad_title, image_file, image_sha256,
                   contributor)
               VALUES (%s, '1', 's', 'IMAGE', true, %s, %s, %s, '', '', %s, %s, %s)""",
            (
                ad_id,
                start,
                start + timedelta(days),
                active,
                f"{ad_id}.jpg",
                file_hash(images / f"{ad_id}.jpg"),
                contributor,
            ),
        )
        conn.execute("INSERT INTO campaign_members VALUES ('v1', %s, '10')", (ad_id,))
    # A fourth, animated ad would make a second pair with ad 10.
    frames = [Image.new("RGB", (64, 64), colour) for colour in ("red", "blue")]
    frames[0].save(images / "13.gif", save_all=True, append_images=frames[1:])
    conn.execute(
        """INSERT INTO ads (ad_id, page_id, source, display_format, designed_static, start_date,
               last_seen_date, is_active, ad_text, ad_title, image_file, image_sha256)
           VALUES ('13', '1', 's', 'IMAGE', true, %s, %s, false, '', '', '13.gif', %s)""",
        (start, start + timedelta(7), file_hash(images / "13.gif")),
    )
    conn.execute("INSERT INTO campaign_members VALUES ('v1', '13', '10')")
    row = Triple("10", "old brand", "train", "clutter", 0.5, "10.jpg", "11.jpg", "12.jpg")
    (images / MANIFEST).write_text(json.dumps(vars(row)) + "\n")

    for ad_id, verdict in (("10", "good"), ("11", "skip"), ("12", "bad")):
        conn.execute("INSERT INTO human_verdicts VALUES (%s, 'author', %s)", (ad_id, verdict))
    conn.execute("UPDATE ads SET segment = 'smb'")

    data = collect_pairs(conn, images, images)
    assert {(p.brand_id, p.split) for p in data.pairs} == {("1", "test")}
    assert sorted((p.source, p.kind, p.contributor) for p in data.pairs) == [
        ("control", "clutter", "author"),
        ("degraded", "clutter", "author"),
        ("longevity", "still_running", "author"),
        ("longevity", "still_running", "cofounder"),
        ("verdict", "smb", "author"),
    ]
    assert data.noise.keys() == {h for p in data.pairs for h in (p.better, p.worse)}

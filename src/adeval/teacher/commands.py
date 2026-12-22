"""The command line steps of the teacher that need no database."""

import argparse
from pathlib import Path

from adeval.teacher.checks import (
    Labels,
    build_hand_page,
    compare,
    damaged_ads,
    notices_damage,
    read_labels,
    read_old_labels,
)
from adeval.teacher.models import TEACHERS, encode_image
from adeval.teacher.run import estimate, label_ads, read_rows
from adeval.teacher.sample import SPLIT_SHARES, load, save

# Thinking counts as output. An earlier labelling run with gpt-6-luna at the same effort was billed
# about 1,500 tokens per image. The pilot measures the real number for each model.
EXPECTED_OUTPUT = 1500


def add_commands(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    sample = commands.add_parser("sample-ads", help="choose the ads that the teacher labels")
    sample.add_argument("output", type=Path)
    sample.add_argument("--size", type=int, required=True)
    sample.add_argument("--split", choices=SPLIT_SHARES, help="only ads of this split")
    damage = commands.add_parser("sample-damaged", help="list damaged ads to test the teacher")
    damage.add_argument("manifest", type=Path)
    damage.add_argument("output", type=Path)
    run = commands.add_parser("label-ads", help="label ads with a paid vision model")
    run.add_argument("ads", type=Path)
    run.add_argument("image_dir", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--model", choices=TEACHERS, required=True)
    run.add_argument("--budget", type=float, help="dollars; without it only the cost is shown")
    page = commands.add_parser("hand-page", help="build the page for labelling ads by hand")
    page.add_argument("ads", type=Path)
    page.add_argument("image_dir", type=Path)
    page.add_argument("output", type=Path)
    check = commands.add_parser("compare-labels", help="agreement of two label files")
    check.add_argument("first", type=Path)
    check.add_argument("second", type=Path)
    check.add_argument("--old", action="store_true", help="the second file has the August labels")
    seen = commands.add_parser("check-damage", help="does the teacher notice damaged ads?")
    seen.add_argument("labels", type=Path)
    store = commands.add_parser("load-labels", help="copy finished labels into the database")
    store.add_argument("labels", type=Path)


def _sample_damaged(args: argparse.Namespace) -> None:
    ads = damaged_ads(args.manifest)
    save(ads, args.output)
    print(f"{len(ads)} images")


def _label_ads(args: argparse.Namespace) -> None:
    teacher = TEACHERS[args.model]
    ads = load(args.ads)
    if args.budget is None:
        done = {row["ad_id"] for row in read_rows(args.output)}
        sizes = [encode_image(args.image_dir / a.image_file)[1] for a in ads if a.ad_id not in done]
        dollars = estimate(teacher, sizes, EXPECTED_OUTPUT)
        print(f"{len(sizes)} ads to label, about ${dollars:.2f}. Nothing was sent.")
        return
    for number, _ in enumerate(label_ads(teacher, ads, args.image_dir, args.output, args.budget)):
        if number % 100 == 99:
            print(f"{number + 1} labelled", flush=True)
    rows = read_rows(args.output)
    invalid = sum(row["label"] is None for row in rows)
    average = sum(row["tokens_out"] for row in rows) / max(1, len(rows))
    print(
        f"{len(rows)} of {len(ads)} ads, {invalid} invalid, "
        f"${sum(row['usd'] for row in rows):.2f} in total, {average:.0f} output tokens per ad"
    )


def _hand_page(args: argparse.Namespace) -> None:
    images = {ad.ad_id: encode_image(args.image_dir / ad.image_file)[0] for ad in load(args.ads)}
    args.output.write_text(build_hand_page(images), "utf-8")


def _compare_labels(args: argparse.Namespace) -> None:
    second: Labels = (read_old_labels if args.old else read_labels)(args.second)
    for row in compare(read_labels(args.first), second):
        print(
            f"{row.question:16} {row.ads:4} ads, same {row.share:.2f}, "
            f"kappa {row.kappa:.2f} [{row.low:.2f}, {row.high:.2f}]"
        )


def _check_damage(args: argparse.Namespace) -> None:
    for kind, counts in notices_damage(read_labels(args.labels)).items():
        print(kind, ", ".join(f"{name} {count}" for name, count in counts.items()))


FILE_COMMANDS = {
    "sample-damaged": _sample_damaged,
    "label-ads": _label_ads,
    "hand-page": _hand_page,
    "compare-labels": _compare_labels,
    "check-damage": _check_damage,
}

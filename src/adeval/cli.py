"""Command line entry point. Each command is one step of docs/reproduce.md."""

import argparse
from pathlib import Path

from adeval.corpus.foreplay import BRAND_COST, load_brands, pull
from adeval.corpus.foreplay_import import PULLS, import_foreplay
from adeval.corpus.images import scan_images
from adeval.corpus.importer import import_corpus
from adeval.db import connect, migrate
from adeval.grouping import METHODS, assign_campaigns
from adeval.pair_sample import (
    build_label_page,
    draw_sample,
    interval,
    load_answers,
    load_sample,
    save_sample,
    score,
)
from adeval.splits import assign_splits, load_brand_pages, split_fingerprint
from adeval.teacher.commands import FILE_COMMANDS, add_commands
from adeval.teacher.run import load_labels
from adeval.teacher.sample import candidates, choose, save


def main() -> None:
    parser = argparse.ArgumentParser(prog="adeval")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("migrate", help="create or update the database schema")
    imp = commands.add_parser("import", help="load the raw corpus files")
    imp.add_argument("raw_dir", type=Path, help="folder with corpus.jsonl and the label files")
    fore_in = commands.add_parser("import-foreplay", help="load a Foreplay pull")
    fore_in.add_argument("pull", choices=PULLS)
    fore_in.add_argument("folder", type=Path)
    fore_in.add_argument("image_root", type=Path, help="image folder of the Meta corpus")
    scan = commands.add_parser("scan-images", help="check image files and store their hashes")
    scan.add_argument("image_dir", type=Path)
    split = commands.add_parser("split", help="merge pages into brands, assign train/val/test")
    split.add_argument("--brand-pages", type=Path, help="JSON: brand to its pages, set by hand")
    commands.add_parser("group", help="group designed statics into campaigns")
    draw = commands.add_parser("sample-pairs", help="draw ad pairs for hand-labelling")
    draw.add_argument("sample", type=Path)
    page = commands.add_parser("label-page", help="build the page for hand-labelling the pairs")
    page.add_argument("sample", type=Path)
    page.add_argument("image_dir", type=Path)
    page.add_argument("output", type=Path)
    rate = commands.add_parser("score-grouping", help="score the grouping on labelled pairs")
    rate.add_argument("sample", type=Path)
    rate.add_argument("answers", type=Path)
    fore = commands.add_parser("pull-foreplay", help="pull brand ads (costs Foreplay credits)")
    fore.add_argument("brands", type=Path, help="JSON list of brands")
    fore.add_argument("output", type=Path)
    fore.add_argument("--first", type=int, help="only the first N brands")
    add_commands(commands)
    args = parser.parse_args()

    if args.command in FILE_COMMANDS:
        FILE_COMMANDS[args.command](args)
        return
    if args.command == "pull-foreplay":
        brands = load_brands(args.brands)[: args.first]
        for line in pull(brands, args.output, budget=BRAND_COST * len(brands)):
            print(line, flush=True)
        return

    with connect() as conn:
        if args.command == "migrate":
            print("applied:", ", ".join(migrate(conn)) or "nothing new")
        elif args.command == "import":
            print(import_corpus(conn, args.raw_dir).summary())
        elif args.command == "import-foreplay":
            print(import_foreplay(conn, args.pull, args.folder, args.image_root).summary())
        elif args.command == "sample-ads":
            chosen = choose(candidates(conn), args.size, args.split)
            save(chosen, args.output)
            print(f"{len(chosen)} ads of {len({ad.brand_id for ad in chosen})} brands")
        elif args.command == "load-labels":
            print(f"{load_labels(conn, args.labels)} labels")
        elif args.command == "scan-images":
            issues = scan_images(conn, args.image_dir)
            print(f"{len(issues)} problems")
            for issue in issues:
                print(issue.severity, issue.check, issue.detail)
        elif args.command == "split":
            assign_splits(conn, load_brand_pages(args.brand_pages) if args.brand_pages else None)
            for split, brands, designed in conn.execute(
                """SELECT split, count(DISTINCT brand_id),
                          count(ad_id) FILTER (WHERE designed_static)
                   FROM brands JOIN advertisers USING (brand_id) JOIN ads USING (page_id)
                   GROUP BY split ORDER BY split"""
            ):
                print(f"{split}: {brands} brands, {designed} designed statics")
            print("fingerprint:", split_fingerprint(conn))
        elif args.command == "group":
            assign_campaigns(conn)
            for method, groups, ads, usable in conn.execute(
                """WITH g AS (
                       SELECT method, count(*) AS n, count(DISTINCT image_sha256) AS images
                       FROM campaign_members JOIN ads USING (ad_id) GROUP BY method, campaign_id)
                   SELECT method, count(*), sum(n), count(*) FILTER (WHERE images > 1)
                   FROM g WHERE n > 1 GROUP BY method ORDER BY method"""
            ):
                print(f"{method}: {groups} campaigns, {ads} ads, {usable} with 2+ different images")
        elif args.command == "sample-pairs":
            sample = draw_sample(conn)
            save_sample(sample, args.sample)
            print(f"{len(sample)} pairs")
        elif args.command == "label-page":
            html = build_label_page(conn, load_sample(args.sample), args.image_dir)
            args.output.write_text(html, "utf-8")
        elif args.command == "score-grouping":
            sample, answers = load_sample(args.sample), load_answers(args.answers)
            print(f"{len(answers)} of {len(sample)} pairs answered")
            for method in METHODS:
                predicted: dict[str, str] = dict(
                    conn.execute(
                        "SELECT ad_id, campaign_id FROM campaign_members WHERE method = %s",
                        (method,),
                    )
                )
                result = score(sample, answers, predicted)
                low, high = interval(sample, answers, predicted)
                print(
                    f"{method}: precision {result.precision:.2f} "
                    f"[{low.precision:.2f}, {high.precision:.2f}], "
                    f"recall {result.recall:.2f} [{low.recall:.2f}, {high.recall:.2f}]"
                )

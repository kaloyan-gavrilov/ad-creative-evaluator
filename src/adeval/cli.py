"""Command line entry point. Each command is one step of docs/reproduce.md."""

import argparse
from pathlib import Path

from adeval.corpus.images import scan_images
from adeval.corpus.importer import import_corpus
from adeval.db import connect, migrate
from adeval.splits import assign_splits, split_fingerprint


def main() -> None:
    parser = argparse.ArgumentParser(prog="adeval")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("migrate", help="create or update the database schema")
    imp = commands.add_parser("import", help="load the raw corpus files")
    imp.add_argument("raw_dir", type=Path, help="folder with corpus.jsonl and the label files")
    scan = commands.add_parser("scan-images", help="check image files and store their hashes")
    scan.add_argument("image_dir", type=Path)
    commands.add_parser("split", help="merge pages into brands and assign train/val/test")
    args = parser.parse_args()

    with connect() as conn:
        if args.command == "migrate":
            print("applied:", ", ".join(migrate(conn)) or "nothing new")
        elif args.command == "import":
            print(import_corpus(conn, args.raw_dir).summary())
        elif args.command == "scan-images":
            issues = scan_images(conn, args.image_dir)
            print(f"{len(issues)} problems")
            for issue in issues:
                print(issue.severity, issue.check, issue.detail)
        elif args.command == "split":
            assign_splits(conn)
            for split, brands, designed in conn.execute(
                """SELECT split, count(DISTINCT brand_id),
                          count(ad_id) FILTER (WHERE designed_static)
                   FROM brands JOIN advertisers USING (brand_id) JOIN ads USING (page_id)
                   GROUP BY split ORDER BY split"""
            ):
                print(f"{split}: {brands} brands, {designed} designed statics")
            print("fingerprint:", split_fingerprint(conn))

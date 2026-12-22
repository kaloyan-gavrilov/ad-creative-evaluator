"""Command line entry point. Each command is one step of docs/reproduce.md."""

import argparse
from pathlib import Path

from adeval.corpus.images import scan_images
from adeval.corpus.importer import import_corpus
from adeval.db import connect, migrate


def main() -> None:
    parser = argparse.ArgumentParser(prog="adeval")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("migrate", help="create or update the database schema")
    imp = commands.add_parser("import", help="load the raw corpus files")
    imp.add_argument("raw_dir", type=Path, help="folder with corpus.jsonl and the label files")
    scan = commands.add_parser("scan-images", help="check image files and store their hashes")
    scan.add_argument("image_dir", type=Path)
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

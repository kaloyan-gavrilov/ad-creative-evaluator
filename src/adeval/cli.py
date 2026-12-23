"""Command line entry point. Each command is one step of docs/reproduce.md."""

import argparse
import json
from collections import Counter
from pathlib import Path

from adeval.corpus.foreplay import BRAND_COST, load_brands, pull
from adeval.corpus.foreplay_import import PULLS, import_foreplay
from adeval.corpus.images import scan_images
from adeval.corpus.importer import import_corpus
from adeval.db import connect, migrate
from adeval.degrade.judge import build_judge_page, score_answers
from adeval.degrade.pairs import MIN_STRENGTH, SEED, degrade_all, load_sources
from adeval.degrade.trace_check import check_traces
from adeval.embeddings import (
    Embeddings,
    ads_without_embedding,
    embed_images,
    find_images,
    merge_embeddings,
    store_embeddings,
)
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
from adeval.runs import RUNS_FILE, log_run
from adeval.scorer.experiment import as_metrics, compare, leads
from adeval.scorer.judged import (
    build_page,
    judged_pairs,
    load_questions,
    load_real_ads,
    load_vectors,
    save_questions,
    self_agreement,
    without_placeholders,
)
from adeval.scorer.judged import draw_questions as draw_real_questions
from adeval.scorer.judged import load_answers as load_judged_answers
from adeval.scorer.pairs import MIN_EXTRA_DAYS, MIN_RUN_RATIO, Pair, PairSet, collect_pairs
from adeval.splits import assign_splits, load_brand_pages, split_fingerprint


def train_scorer(args: argparse.Namespace) -> None:
    data = PairSet.load(args.pairs)
    if not args.include_cofounder:
        data = data.without_cofounder()
    embeddings = merge_embeddings([Embeddings.load(path) for path in args.embeddings])
    results = compare(data, embeddings, args.train_on, args.split)
    found_leads = leads(data, results, args.split)
    for name, result in results.items():
        print(f"\n{name}: trained on {result.train_pairs} {args.train_on} pairs")
        for group, value in result.accuracies.items():
            print(
                f"  {group:<32} {value.value:.2f} [{value.low:.2f}, {value.high:.2f}]"
                f"  {value.pairs} pairs, {value.brands} brands, {value.per_brand:.2f} per brand"
            )
        if result.control_gap is not None:
            print(f"  gap between equally good versions: {result.control_gap:.2f} of a damage gap")
    print("\nscorer minus noise, same pairs")
    for source, (mean, low, high) in found_leads.items():
        print(f"  {source:<32} {mean:+.2f} [{low:+.2f}, {high:+.2f}]")
    if args.save:
        results["scorer"].scorer.save(args.save)
    log_run(
        "train-scorer",
        {
            "pairs": data.fingerprint(),
            "embeddings": embeddings.model,
            "train_on": args.train_on,
            "measured_on": args.split,
            "cofounder": args.include_cofounder,
            "min_run_ratio": MIN_RUN_RATIO,
            "min_extra_days": MIN_EXTRA_DAYS,
        },
        as_metrics(results, found_leads),
        data.split_fingerprint,
        args.log,
    )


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
    embed = commands.add_parser("embed-images", help="embed a folder of images, no database needed")
    embed.add_argument("image_dir", type=Path)
    embed.add_argument(
        "output", type=Path, help="file to create or extend, for example data/embeddings.npz"
    )
    load = commands.add_parser("load-embeddings", help="store embedded images in the database")
    load.add_argument("embeddings", type=Path)
    damage = commands.add_parser("degrade", help="make degraded and placebo versions of the ads")
    damage.add_argument("image_dir", type=Path)
    damage.add_argument("output", type=Path)
    damage.add_argument("--limit", type=int, help="use only a random sample of this many ads")
    damage.add_argument("--include-cofounder", action="store_true", help="use the co-founder's ads")
    damage.add_argument("--workers", type=int, default=4)
    traces = commands.add_parser("check-traces", help="measure how much noise alone reveals")
    traces.add_argument("folder", type=Path, help="output folder of degrade")
    judge = commands.add_parser("judge-page", help="build the page for judging pairs blind")
    judge.add_argument("folder", type=Path, help="output folder of degrade")
    judge.add_argument("output", type=Path)
    judged = commands.add_parser("score-judge", help="compare the judge's answers with the labels")
    judged.add_argument("folder", type=Path, help="output folder of degrade")
    judged.add_argument("answers", type=Path)
    collect = commands.add_parser("collect-pairs", help="put all scorer pairs in one folder")
    collect.add_argument("image_dir", type=Path, help="image folder of the Meta corpus")
    collect.add_argument("output", type=Path)
    collect.add_argument("--degraded", type=Path, help="output folder of degrade")
    collect.add_argument(
        "--judged", type=Path, nargs=2, metavar=("QUESTIONS", "ANSWERS"), help="see judge-ads"
    )
    real = commands.add_parser("judge-ads", help="build the page for judging pairs of real ads")
    real.add_argument("image_dir", type=Path, help="image folder of the Meta corpus")
    real.add_argument("questions", type=Path, help="JSON file to write, needed for the answers")
    real.add_argument("page", type=Path, help="HTML file to write")
    learn = commands.add_parser("train-scorer", help="train and measure, no database needed")
    learn.add_argument("pairs", type=Path, help="output folder of collect-pairs")
    learn.add_argument("embeddings", type=Path, nargs="+", help="files made by embed-images")
    learn.add_argument(
        "--train-on", choices=["degraded", "longevity", "verdict", "judged"], default="degraded"
    )
    learn.add_argument(
        "--split", choices=["val", "test"], default="val", help="test only for final numbers"
    )
    learn.add_argument("--include-cofounder", action="store_true", help="use the co-founder's ads")
    learn.add_argument("--save", type=Path, help="file for the trained weights")
    learn.add_argument("--log", type=Path, default=RUNS_FILE, help="experiment log to append to")
    args = parser.parse_args()

    if args.command == "pull-foreplay":
        brands = load_brands(args.brands)[: args.first]
        for line in pull(brands, args.output, budget=BRAND_COST * len(brands)):
            print(line, flush=True)
        return

    if args.command == "embed-images":
        # Imported here because PyTorch is an optional package and slow to load.
        from adeval.encoder import Encoder

        images, unreadable = find_images(args.image_dir)
        print(f"{len(images)} different images, {len(unreadable)} unreadable files")
        for path in unreadable:
            print("unreadable", path.name)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        embed_images(Encoder.load(), images, args.output)
        return

    if args.command == "train-scorer":
        train_scorer(args)
        return

    with connect() as conn:
        if args.command == "migrate":
            print("applied:", ", ".join(migrate(conn)) or "nothing new")
        elif args.command == "import":
            print(import_corpus(conn, args.raw_dir).summary())
        elif args.command == "import-foreplay":
            print(import_foreplay(conn, args.pull, args.folder, args.image_root).summary())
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
        elif args.command == "load-embeddings":
            embeddings = Embeddings.load(args.embeddings)
            stored = store_embeddings(conn, embeddings)
            missing = ads_without_embedding(conn, embeddings.model)
            print(f"{embeddings.model}: {stored} ads, {len(missing)} designed statics without one")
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
        elif args.command == "degrade":
            sources = load_sources(conn, args.limit, args.include_cofounder)
            triples = degrade_all(sources, args.image_dir, args.output, args.workers)
            print(f"{len(sources)} ads, {len(triples)} pairs")
            for (kind, side), pairs in sorted(Counter((t.kind, t.split) for t in triples).items()):
                print(f"{kind} {side}: {pairs}")
        elif args.command == "check-traces":
            metrics = check_traces(args.folder)
            for kind, row in metrics.items():
                print(kind, ", ".join(f"{name} {value:.2f}" for name, value in row.items()))
            log_run(
                "trace-check",
                {"seed": SEED, "min_strength": MIN_STRENGTH},
                {f"{kind}/{name}": v for kind, row in metrics.items() for name, v in row.items()},
                split_fingerprint(conn),
            )
        elif args.command == "collect-pairs":
            chosen: list[Pair] = []
            if args.judged:
                questions = load_questions(args.judged[0])
                choices = load_judged_answers(args.judged[1], questions)
                agreed, repeated = self_agreement(questions, choices)
                print(f"same choice in {agreed} of {repeated} repeated pairs")
                chosen = judged_pairs(conn, questions, choices)
            data = collect_pairs(conn, args.image_dir, args.degraded, chosen)
            data.save(args.output)
            for group, count in sorted(
                Counter((p.source, p.split, p.contributor) for p in data.pairs).items()
            ):
                print(*group, count)
        elif args.command == "judge-ads":
            found = load_real_ads(conn)
            vectors = load_vectors(conn, found)
            real_ads = without_placeholders(found, vectors)
            print(f"{len(real_ads)} ads, {len(found) - len(real_ads)} placeholders left out")
            questions = draw_real_questions(real_ads, vectors, args.image_dir)
            save_questions(questions, args.questions)
            args.page.write_text(build_page(questions, real_ads, args.image_dir), "utf-8")
            for mix, count in sorted(
                Counter((q.split, q.kind, q.repeats is not None) for q in questions).items()
            ):
                print(*mix[:2], "repeat" if mix[2] else "new", count)
        elif args.command == "judge-page":
            args.output.write_text(build_judge_page(args.folder), "utf-8")
        elif args.command == "score-judge":
            answers = json.loads(args.answers.read_text("utf-8"))
            for name, counts in score_answers(args.folder, answers).items():
                print(name, counts)

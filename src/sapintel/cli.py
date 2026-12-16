"""Command line interface: ``python -m sapintel <command>``."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import anomaly
from .config import DetectConfig, GenConfig
from .generate import generate
from .pipeline import run_all


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sapintel", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p):
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--days", type=int, default=730)
        p.add_argument("--materials", type=int, default=30)
        p.add_argument("--out", default="outputs")

    run = sub.add_parser("run", help="generate data, detect anomalies, forecast and write the report")
    add_common(run)
    run.add_argument("--test-days", type=int, default=90)

    gen = sub.add_parser("generate", help="only generate the synthetic documents")
    add_common(gen)

    det = sub.add_parser("detect", help="run anomaly detection on a documents CSV")
    det.add_argument("documents", help="CSV with the columns written by `generate`")
    det.add_argument("--out", default="outputs/flagged_documents.csv")

    args = parser.parse_args(argv)
    if args.command == "run":
        cfg = GenConfig(seed=args.seed, days=args.days, n_materials=args.materials)
        run_all(cfg, DetectConfig(seed=args.seed), args.out, args.test_days)
    elif args.command == "generate":
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        docs, master, truth = generate(GenConfig(seed=args.seed, days=args.days, n_materials=args.materials))
        docs.to_csv(out / "material_documents.csv", index=False)
        master.to_csv(out / "master_data.csv", index=False)
        truth.to_csv(out / "ground_truth.csv", index=False)
        print(f"wrote {len(docs):,} documents to {out}")
    else:
        docs = pd.read_csv(args.documents, parse_dates=["posting_datetime"],
                           dtype={"doc_id": str, "reference_doc": str, "po_number": str, "material": str})
        result = anomaly.detect(docs, DetectConfig())
        result[result["flagged"]].to_csv(args.out, index=False)
        print(f"flagged {int(result['flagged'].sum()):,} of {len(docs):,} documents -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

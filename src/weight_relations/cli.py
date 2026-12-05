"""Command line entry point."""
import argparse
import json
from .pipeline import ingest, materialize_rows
from .bridge import export_evidence
from .storage import connect_database, export_parquet
from .roundtrip import import_checkpoint, export_checkpoint


def main(argv=None):
    parser = argparse.ArgumentParser(prog="weight-relations")
    sub = parser.add_subparsers(dest="command", required=True)
    ing = sub.add_parser("ingest", help="scan a local Qwen2 or Qwen3 safetensors checkpoint")
    ing.add_argument("checkpoint", help="folder containing config.json and safetensors")
    ing.add_argument("--db", required=True, help=".sqlite or .duckdb output path")
    ing.add_argument("--model-id", required=True)
    ing.add_argument("--max-layers", type=int)
    ing.add_argument("--skip-neurons", action="store_true")
    ing.add_argument("--skip-shard-hash", action="store_true", help="faster but weakens model provenance")
    ing.add_argument("--normalization", choices=("folded", "unfolded"), default="folded",
                     help="fold RMSNorm weights into reading matrices (default: folded)")
    mat = sub.add_parser("materialize", help="selectively store raw weight rows as queryable JSON")
    mat.add_argument("checkpoint")
    mat.add_argument("--db", required=True)
    mat.add_argument("--model-id", required=True)
    mat.add_argument("--tensor", required=True, help="exact tensor name")
    mat.add_argument("--max-rows", type=int, default=32)
    checkpoint_in = sub.add_parser("checkpoint-import", help="store every scalar bit of a safetensors checkpoint in SQL")
    checkpoint_in.add_argument("checkpoint", help="local safetensors checkpoint directory")
    checkpoint_in.add_argument("--db", required=True, help=".sqlite or .duckdb output path")
    checkpoint_in.add_argument("--model-id", required=True)
    checkpoint_in.add_argument("--batch-size", type=int, default=4096)
    checkpoint_out = sub.add_parser("checkpoint-export", help="verify and restore a checkpoint using SQL alone")
    checkpoint_out.add_argument("--db", required=True)
    checkpoint_out.add_argument("--model-id", required=True)
    checkpoint_out.add_argument("--out", required=True, help="new checkpoint directory; must not already exist")
    checkpoint_out.add_argument("--batch-size", type=int, default=4096)
    evidence = sub.add_parser("evidence", help="JSONL read-only formalization adapter")
    evidence.add_argument("--db", required=True)
    evidence.add_argument("--model-id", required=True)
    evidence.add_argument("--out", required=True)
    exp = sub.add_parser("parquet", help="export DuckDB tables to Parquet")
    exp.add_argument("--db", required=True)
    exp.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "ingest":
        result = ingest(args.checkpoint, args.db, args.model_id, args.max_layers,
                        not args.skip_neurons, not args.skip_shard_hash,
                        normalization=args.normalization)
    elif args.command == "materialize":
        result = {"stored_rows": materialize_rows(args.checkpoint, args.db, args.model_id, args.tensor, args.max_rows)}
    elif args.command == "checkpoint-import":
        result = import_checkpoint(args.checkpoint, args.db, args.model_id, batch_size=args.batch_size)
    elif args.command == "checkpoint-export":
        result = export_checkpoint(args.db, args.model_id, args.out, batch_size=args.batch_size)
    elif args.command == "evidence":
        result = {"evidence_records": export_evidence(args.db, args.out, args.model_id)}
    else:
        con = connect_database(args.db)
        try:
            export_parquet(con, args.out)
        finally:
            con.close()
        result = {"parquet_directory": args.out}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

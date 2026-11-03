#!/usr/bin/env python3
"""CLI tool to reconcile historical session database from persisted analysis results on disk.

Scans data/results/*/result.json and idempotently inserts any missing sessions into
the SQLite historical tracking database without fabricating missing values.
"""

import argparse
import sys
from pathlib import Path

# Ensure repo root is on sys.path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from backend.app.services.history_service import HistoryService


def main() -> int:
    parser = argparse.ArgumentParser(description="Rebuild CricLens historical database from disk results.")
    parser.add_argument(
        "--results-dir",
        default="data/results",
        help="Directory containing stored analysis results (default: data/results)",
    )
    parser.add_argument(
        "--db-path",
        default="data/criclens_history.db",
        help="Path to SQLite history database (default: data/criclens_history.db)",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    db_path = Path(args.db_path)

    print(f"Starting CricLens History Reconciliation...")
    print(f"  Results directory: {results_dir}")
    print(f"  History database:  {db_path}")

    service = HistoryService(db_path=db_path)
    summary = service.reconcile_from_results(results_dir=results_dir)

    print("\nReconciliation Summary:")
    print(f"  Scanned: {summary['scanned']}")
    print(f"  Added:   {summary['added']}")
    print(f"  Skipped: {summary['skipped']} (already present)")
    print(f"  Errors:  {summary['errors']}")

    if summary["errors"] > 0:
        print("\nReconciliation finished with errors.", file=sys.stderr)
        return 1

    print("\nReconciliation completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Schema generation and version integrity check for CricLens contracts."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, Type

from pydantic import BaseModel

from criclens_contracts.models import (
    AssessmentError,
    AssessmentResult,
    CanonicalSequence,
    CaptureMetadata,
    FeatureBundle,
    FeatureValue,
    FeedbackItem,
    FeedbackReport,
    Joint,
    PhaseInterval,
    PhaseSegmentation,
    PoseFrame,
    PoseSequence,
)
from criclens_contracts.version import CONTRACT_VERSION

EXPORTED_MODELS: Dict[str, Type[BaseModel]] = {
    "CaptureMetadata": CaptureMetadata,
    "Joint": Joint,
    "PoseFrame": PoseFrame,
    "PoseSequence": PoseSequence,
    "CanonicalSequence": CanonicalSequence,
    "PhaseInterval": PhaseInterval,
    "PhaseSegmentation": PhaseSegmentation,
    "FeatureValue": FeatureValue,
    "FeatureBundle": FeatureBundle,
    "AssessmentError": AssessmentError,
    "AssessmentResult": AssessmentResult,
    "FeedbackItem": FeedbackItem,
    "FeedbackReport": FeedbackReport,
}


def get_schemas_dir() -> Path:
    # Look for contracts/schemas relative to repo or package
    current_file = Path(__file__).resolve()
    # current_file is contracts/src/criclens_contracts/schema_check.py
    # repo root or contracts dir is current_file.parents[2] -> contracts/
    contracts_dir = current_file.parents[2]
    return contracts_dir / "schemas"


def generate_current_schemas() -> Dict[str, Dict[str, Any]]:
    return {name: model.model_json_schema() for name, model in EXPORTED_MODELS.items()}


def compute_schema_hash(schema_dict: Dict[str, Any]) -> str:
    schema_str = json.dumps(schema_dict, sort_keys=True)
    return hashlib.sha256(schema_str.encode("utf-8")).hexdigest()


def check_or_update(update: bool = False) -> int:
    schemas_dir = get_schemas_dir()
    manifest_path = schemas_dir / "schema_manifest.json"

    current_schemas = generate_current_schemas()
    current_hashes = {
        name: compute_schema_hash(schema) for name, schema in current_schemas.items()
    }

    if update:
        schemas_dir.mkdir(parents=True, exist_ok=True)
        for name, schema in current_schemas.items():
            schema_file = schemas_dir / f"{name}.json"
            schema_file.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")

        manifest = {
            "version": CONTRACT_VERSION,
            "models": current_hashes,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Successfully updated {len(current_schemas)} schemas at version {CONTRACT_VERSION}")
        return 0

    if not manifest_path.exists():
        print(
            "ERROR: schema_manifest.json does not exist. Run with --update to generate exported schemas."
        )
        return 1

    try:
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"ERROR reading schema manifest: {e}")
        return 1

    recorded_version = manifest_data.get("version", "")
    recorded_hashes = manifest_data.get("models", {})

    changed_models = []
    for name, current_hash in current_hashes.items():
        if recorded_hashes.get(name) != current_hash:
            changed_models.append(name)

    if changed_models:
        if recorded_version == CONTRACT_VERSION:
            print(
                f"ERROR: Schema changes detected in: {', '.join(changed_models)}!\n"
                f"Contract version is still '{CONTRACT_VERSION}'.\n"
                f"Any schema modification requires bumping CONTRACT_VERSION in "
                f"contracts/src/criclens_contracts/version.py and updating schemas with --update."
            )
            return 1
        else:
            print(
                f"WARNING: Schema changes detected in: {', '.join(changed_models)}, "
                f"and version was bumped from '{recorded_version}' to '{CONTRACT_VERSION}'.\n"
                f"Please run `python -m criclens_contracts.schema_check --update` to commit new schemas."
            )
            return 1

    print(f"Contracts schema integrity verified. Version {CONTRACT_VERSION} is valid.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify or update CricLens contract schemas")
    parser.add_argument(
        "--update", action="store_true", help="Update exported JSON schemas and manifest"
    )
    args = parser.parse_args()
    sys.exit(check_or_update(update=args.update))


if __name__ == "__main__":
    main()

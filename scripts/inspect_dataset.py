#!/usr/bin/env python3
"""
CricLens Dataset Inspection Tool (Pair A)
=========================================
Unbiased dataset analyzer that inspects any raw dataset directory or annotation file
without making prior assumptions about class counts, video availability, or directory layout.

Usage:
    python scripts/inspect_dataset.py --path data/raw/
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path


def inspect_dataset_directory(dir_path: Path) -> dict:
    if not dir_path.exists():
        return {
            "error": f"Path '{dir_path}' does not exist.",
            "status": "NOT_FOUND",
        }

    video_extensions = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    annotation_extensions = {".json", ".csv", ".xml", ".txt"}

    files_by_type = {
        "videos": [],
        "images": [],
        "annotations": [],
        "others": [],
    }
    dir_structure = []

    for root, dirs, files in os.walk(dir_path):
        rel_root = Path(root).relative_to(dir_path)
        for d in dirs:
            dir_structure.append(str(rel_root / d))
        for f in files:
            if f.startswith("."):
                continue
            ext = Path(f).suffix.lower()
            file_record = {"path": str(rel_root / f), "name": f, "ext": ext}
            if ext in video_extensions:
                files_by_type["videos"].append(file_record)
            elif ext in image_extensions:
                files_by_type["images"].append(file_record)
            elif ext in annotation_extensions:
                files_by_type["annotations"].append(file_record)
            else:
                files_by_type["others"].append(file_record)

    # Class distribution detection from subfolder names or video naming patterns
    detected_classes = Counter()
    for v in files_by_type["videos"]:
        parts = Path(v["path"]).parts
        if len(parts) > 1:
            detected_classes[parts[0]] += 1
        else:
            # Fallback to prefix before underscore
            prefix = v["name"].split("_")[0]
            detected_classes[prefix] += 1

    summary = {
        "dataset_path": str(dir_path.resolve()),
        "total_files": sum(len(v) for v in files_by_type.values()),
        "video_count": len(files_by_type["videos"]),
        "image_count": len(files_by_type["images"]),
        "annotation_count": len(files_by_type["annotations"]),
        "other_count": len(files_by_type["others"]),
        "detected_classes": dict(detected_classes),
        "directory_subfolders": dir_structure[:30],
        "video_samples": [v["path"] for v in files_by_type["videos"][:10]],
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description="Inspect a cricket dataset directory.")
    parser.add_argument(
        "--path",
        type=Path,
        default=Path("data/raw"),
        help="Path to the dataset directory to inspect.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write JSON inspection report.",
    )
    args = parser.parse_args()

    print(f"[*] Inspecting dataset at: {args.path}")
    result = inspect_dataset_directory(args.path)
    output_str = json.dumps(result, indent=2)
    print(output_str)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            f.write(output_str)
        print(f"[+] Report saved to: {args.output}")


if __name__ == "__main__":
    main()


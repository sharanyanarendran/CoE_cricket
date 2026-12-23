#!/usr/bin/env python3
"""
Split the grassroots cricket batting compilation video into clean, short-duration
H.264 MP4 clips organized by on-screen shot label.

Outputs:
  data/raw/grassroots_shots/<shot_label>/<shot_label>_01.mp4 ...
  data/raw/grassroots_shots/manifest.json
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

SOURCE_VIDEO = Path(
    "/Users/saiabhiram/Downloads/All Cricket Shots Ever In Cricket History Part Two  "
    "All Cricket Shots In Cricket  - Panchayat Express (1080p, h264).mp4"
)
OUT_ROOT = Path(__file__).resolve().parent.parent / "data" / "raw" / "grassroots_shots"

# Map grassroots label -> CricShot10 dataset label (for direct use with ai/shot_recognition/finetune.py)
CRICSHOT10_MAP = {
    "front_foot_defence": "defense",
    "backfoot_defence": "defense",
    "straight_drive": "straight",
    "cover_drive": "cover",
    "cover_drive_spinners": "cover",
    "hook_shot": "hook",
    "pull_shot": "pull",
    "sweep_shot": "sweep",
    "slog_sweep": "sweep",
    "flick_shot": "flick",
    "lofted_drive": "lofted",
    "square_cut": "square_cut",
    "late_cut": "late_cut",
}

# Frame-accurate segments (label, start_sec, end_sec, camera_note)
SEGMENTS: list[tuple[str, float, float, str]] = [
    ("front_foot_defence", 2.6, 12.6, "wide"),
    ("front_foot_defence", 12.6, 18.3, "close_side_on"),
    ("backfoot_defence", 18.3, 22.2, "wide"),
    ("backfoot_defence", 22.2, 26.4, "close_side_on"),
    ("straight_drive", 26.4, 29.2, "wide"),
    ("straight_drive", 29.2, 32.1, "close_side_on"),
    ("cover_drive", 32.1, 36.9, "wide"),
    ("cover_drive", 36.9, 41.0, "close_side_on"),
    ("cover_drive_spinners", 41.0, 45.9, "wide"),
    ("cover_drive_spinners", 45.9, 51.4, "close_side_on"),
    ("backfoot_punch", 51.4, 55.6, "wide"),
    ("backfoot_punch", 55.6, 60.4, "close_side_on"),
    ("hook_shot", 60.4, 64.6, "wide"),
    ("hook_shot", 64.6, 69.0, "close_side_on"),
    ("pull_shot", 69.0, 72.5, "wide"),
    ("pull_shot", 72.5, 75.9, "close_side_on"),
    ("sweep_shot", 75.9, 80.7, "wide"),
    ("sweep_shot", 80.7, 85.8, "close_side_on_1"),
    ("sweep_shot", 85.8, 91.0, "close_side_on_2"),
    ("slog_sweep", 91.0, 97.0, "close_side_on_1"),
    ("slog_sweep", 97.0, 101.8, "close_side_on_2"),
    ("slog_sweep", 101.8, 106.0, "wide"),
    ("flick_shot", 106.0, 109.2, "rep_1"),
    ("flick_shot", 109.2, 113.3, "rep_2"),
    ("flick_shot", 113.3, 117.1, "rep_3"),
    ("flick_shot", 117.1, 121.1, "rep_4"),
    ("flick_shot", 121.1, 125.0, "rep_5"),
    ("reverse_sweep", 125.0, 129.0, "rep_1"),
    ("reverse_sweep", 129.0, 132.9, "rep_2"),
    ("lofted_drive", 132.9, 137.8, "rep_1"),
    ("lofted_drive", 137.8, 143.0, "rep_2"),
    ("lofted_drive", 143.0, 147.0, "rep_3"),
    ("lofted_drive", 147.0, 152.5, "rep_4"),
    ("square_cut", 152.5, 156.0, "rep_1"),
    ("square_cut", 156.0, 160.5, "rep_2"),
    ("late_cut", 160.5, 164.0, "rep_1"),
    ("late_cut", 164.0, 168.3, "rep_2"),
    ("leg_glance", 168.3, 172.8, "rep_1"),
    # 172.8..175.0 skipped: "NOW UNORTHODOX CRICKET SHOTS" title card
    ("switch_hit", 175.0, 180.2, "rep_1"),
    ("switch_hit", 180.2, 185.2, "rep_2"),
    ("upper_cut", 185.2, 191.2, "rep_1"),
    ("scoop_shot", 191.2, 195.8, "rep_1"),
    ("scoop_shot", 195.8, 200.3, "rep_2"),
    ("helicopter_shot", 200.3, 204.9, "rep_1"),
    ("helicopter_shot", 204.9, 209.4, "rep_2"),
    ("helicopter_shot", 209.4, 213.3, "rep_3"),
    ("helicopter_shot", 213.3, 217.5, "rep_4"),
]


def main() -> None:
    if not SOURCE_VIDEO.exists():
        print(f"ERROR: Source video not found: {SOURCE_VIDEO}", file=sys.stderr)
        sys.exit(1)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    manifest_rows = []

    for label, start, end, note in SEGMENTS:
        counts[label] = counts.get(label, 0) + 1
        idx = counts[label]
        out_dir = OUT_ROOT / label
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"{label}_{idx:02d}.mp4"
        duration = round(end - start, 2)

        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel", "error",
            "-ss", f"{start:.2f}",
            "-i", str(SOURCE_VIDEO),
            "-t", f"{duration:.2f}",
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "22",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-an",
            str(out_file),
        ]
        subprocess.run(cmd, check=True)
        size_kb = round(out_file.stat().st_size / 1024, 1)
        manifest_rows.append({
            "label": label,
            "cricshot10_label": CRICSHOT10_MAP.get(label),
            "clip_path": str(out_file.relative_to(OUT_ROOT.parent.parent.parent)),
            "start_sec": start,
            "end_sec": end,
            "duration_sec": duration,
            "note": note,
            "size_kb": size_kb,
        })
        print(f"[{len(manifest_rows):02d}/{len(SEGMENTS)}] {label:22s} {start:6.1f}s–{end:6.1f}s ({duration:4.1f}s) -> {out_file.name} ({size_kb} KB)")

    manifest_path = OUT_ROOT / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "source_video": SOURCE_VIDEO.name,
                "total_clips": len(manifest_rows),
                "unique_shot_labels": len(counts),
                "counts_per_label": counts,
                "clips": manifest_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nDone! Split {len(manifest_rows)} clips across {len(counts)} shot types into {OUT_ROOT}")


if __name__ == "__main__":
    main()

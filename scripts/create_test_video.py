#!/usr/bin/env python3
"""
Generate a real, valid H.264 MP4 video file using OpenCV AVFoundation backend.
Produces an actual playable MP4 video of a cricket batting stroke (120 frames at 60 fps = 2.0s).
"""

import cv2
import numpy as np
from pathlib import Path

OUTPUT_DIR = Path("tests/fixtures").resolve()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
VIDEO_PATH = OUTPUT_DIR / "sample_cricket_clip.mp4"

width, height = 640, 480
fps = 60
num_frames = 120  # 2.0 seconds

fourcc = cv2.VideoWriter_fourcc(*"avc1")
writer = cv2.VideoWriter(str(VIDEO_PATH), fourcc, fps, (width, height))

if not writer.isOpened():
    raise RuntimeError(f"Could not open VideoWriter for {VIDEO_PATH}")

for i in range(num_frames):
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:] = (45, 110, 35)  # Pitch grass green

    # Crease
    cv2.line(frame, (80, 400), (560, 400), (255, 255, 255), 3)

    t = i / num_frames
    head_x = 320 + int(20 * np.sin(t * np.pi))
    head_y = 150
    cv2.circle(frame, (head_x, head_y), 25, (220, 220, 220), -1)
    cv2.line(frame, (head_x, head_y + 25), (head_x, 280), (200, 200, 200), 12)

    # Bat angle swing
    bat_angle = -50 + t * 100
    rad = np.radians(bat_angle)
    wrist_x = head_x + int(40 * np.cos(rad))
    wrist_y = 240 + int(40 * np.sin(rad))
    cv2.line(frame, (head_x, 190), (wrist_x, wrist_y), (180, 180, 180), 8)
    bat_end_x = wrist_x + int(70 * np.cos(rad))
    bat_end_y = wrist_y + int(70 * np.sin(rad))
    cv2.line(frame, (wrist_x, wrist_y), (bat_end_x, bat_end_y), (40, 100, 180), 10)

    # Legs
    cv2.line(frame, (head_x, 280), (head_x - 30, 400), (190, 190, 190), 10)
    cv2.line(frame, (head_x, 280), (head_x + 40, 400), (190, 190, 190), 10)

    cv2.putText(frame, f"CricLens Test Clip - Frame {i+1}/{num_frames} (60fps)", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    writer.write(frame)

writer.release()

if VIDEO_PATH.exists():
    print(f"[+] Real MP4 video created successfully at: {VIDEO_PATH}")
    print(f"    Size: {VIDEO_PATH.stat().st_size:,} bytes | Duration: {num_frames/fps:.2f}s | Resolution: {width}x{height} | FPS: {fps}")
else:
    raise FileNotFoundError(f"Expected video file was not created at {VIDEO_PATH}")

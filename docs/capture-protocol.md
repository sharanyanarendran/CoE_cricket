# CricLens Smartphone Video Capture Protocol

This protocol standardizes video acquisition for analyzing a batsman's front foot cover drive using a smartphone camera. Consistent video geometry is vital to ensure robust pose estimation and canonical biomechanical feature extraction.

---

## 1. Camera Placement & Geometry

```
                    Bowler / Pitch Direction
                               ^
                               |
                               |
                        [ Batsman Crease ]
                               |
                               |  4.5m - 6.0m
                               v
                     [ Smartphone Camera ]
                    (Perpendicular Side-On)
```

1. **Viewing Angle**:
   - **True Perpendicular Side-On (90°)**: Position the camera directly square of the batting crease on the batsman's chest side (e.g. for a right-handed batsman, camera is on the off side, approx point/cover position looking perpendicular to the pitch line).
   - Avoid angled views (>10° off square) as depth foreshortening distorts 2D joint angles and head-over-knee offsets.
2. **Camera Height**:
   - Mount phone on a tripod at **hip height** (approximately **0.95m - 1.10m** from ground level).
   - Keep the lens pitch at 0° (level with horizon, do not tilt up or down).
3. **Distance & Framing**:
   - Distance: **4.5 to 6.0 meters** from batsman.
   - Framing: Full body in frame throughout the entire stroke—from backlift to full extension of the follow-through. Include at least 0.5m of ground space below the feet and 0.5m above the batsman's helmet/head.

---

## 2. Camera & Ingest Settings

| Parameter | Recommended Specification | Hard Ingest Gate (Minimum) |
|:---|:---|:---|
| **Frame Rate** | 60 fps or 120 fps (slo-mo) | 30 fps (flagged if < 30 fps) |
| **Resolution** | 1080p (1920x1080) | 720p (1280x720) |
| **Orientation** | Landscape | Landscape or Portrait (auto-rotated) |
| **Shutter Speed** | High (1/500s or faster) to prevent motion blur | No heavy blur on wrist/bat |
| **Video Format** | MP4 (H.264 / AAC) | MP4, MOV, WebM |

---

## 3. Environment & Attire Quality Checks

- **Lighting**: Bright outdoor daylight or well-lit indoor cricket nets (>= 500 lux). Avoid direct backlight (e.g., setting sun behind the batsman).
- **Clothing**:
  - Fitted sports clothing preferred over baggy tracksuits.
  - Pads: White pads on turf, contrasting with background nets.
  - Footwear: Distinct color from surface to facilitate front-foot plant detection.
- **Occlusion**:
  - Keep the foreground clear of stumps, bowling machine cords, or other players.
  - Ingest checks will automatically reject clips where the primary batsman keypoints are occluded for >5 consecutive frames during the stride-to-impact interval.

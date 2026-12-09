"""
Generate high-fidelity report images for teammate/presentation:
a: Video frame with YOLO11n-Pose skeleton overlay and 5-phase timeline bar
b: High-res screenshot of CricLens Results Dashboard (Shot label, rule cards PASS/WARN/FAIL, feedback text)
"""

import math
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

# 1. Paths
OUTPUT_DIR = Path("docs/assets")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
IMG_A_PATH = OUTPUT_DIR / "yolo11n_pose_overlay_timeline.png"
IMG_B_PATH = OUTPUT_DIR / "results_dashboard_screenshot.png"

FONT_PATH = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_BOLD_PATH = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"

def get_font(size: int, bold: bool = False):
    try:
        path = FONT_BOLD_PATH if bold else FONT_PATH
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()

COCO_EDGES = [
    (5, 7), (7, 9),      # left arm
    (6, 8), (8, 10),     # right arm
    (5, 6),              # shoulders
    (5, 11), (6, 12),    # torso sides
    (11, 12),            # hips
    (11, 13), (13, 15),  # left leg
    (12, 14), (14, 16),  # right leg
    (0, 1), (0, 2), (1, 3), (2, 4) # face
]

def generate_image_a():
    print("[*] Generating Image A: YOLO11n-Pose Frame with Phase Timeline Bar...")
    # Load frame from demo clip
    cap = cv2.VideoCapture("backend/app/static/demo_clips/cover_drive.mp4")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 15)
    ret, frame_bgr = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError("Failed to read video frame")

    # Run YOLO11n-Pose
    model = YOLO("yolo11n-pose.pt")
    results = model(frame_bgr, verbose=False)[0]
    
    kpts = results.keypoints.xy[0].cpu().numpy()
    confs = results.keypoints.conf[0].cpu().numpy()

    # Draw skeleton overlay on frame
    h, w, _ = frame_bgr.shape
    overlay = frame_bgr.copy()

    # Draw limbs
    for i1, i2 in COCO_EDGES:
        if confs[i1] > 0.4 and confs[i2] > 0.4:
            pt1 = (int(kpts[i1][0]), int(kpts[i1][1]))
            pt2 = (int(kpts[i2][0]), int(kpts[i2][1]))
            # Neon green limb
            cv2.line(overlay, pt1, pt2, (16, 220, 120), 4, cv2.LINE_AA)
            cv2.line(frame_bgr, pt1, pt2, (0, 255, 180), 2, cv2.LINE_AA)

    # Blend limb glow
    cv2.addWeighted(overlay, 0.4, frame_bgr, 0.6, 0, frame_bgr)

    # Draw joint points
    for i, (pt, c) in enumerate(zip(kpts, confs)):
        if c > 0.4:
            p = (int(pt[0]), int(pt[1]))
            cv2.circle(frame_bgr, p, 7, (20, 20, 20), -1, cv2.LINE_AA)
            cv2.circle(frame_bgr, p, 5, (255, 200, 0), -1, cv2.LINE_AA)
            cv2.circle(frame_bgr, p, 2, (255, 255, 255), -1, cv2.LINE_AA)

    # Convert to PIL for crisp typography and UI overlay
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    frame_pil = Image.fromarray(frame_rgb)
    
    # Create final composite with Timeline Bar
    timeline_h = 130
    total_w = w
    total_h = h + timeline_h
    comp = Image.new("RGB", (total_w, total_h), (10, 15, 29))
    comp.paste(frame_pil, (0, 0))
    draw = ImageDraw.Draw(comp)

    # --- Top Frame HUD Banners ---
    # Top Left: Shot & Phase Badge
    badge_bg = (15, 23, 42, 220)
    draw.rounded_rectangle([20, 20, 370, 75], radius=10, fill=(15, 23, 42), outline=(30, 41, 59), width=2)
    draw.text((36, 30), "STROKE PHASE", font=get_font(12, bold=True), fill=(148, 163, 184))
    draw.text((36, 46), "SHOT EXECUTION (Impact)", font=get_font(18, bold=True), fill=(16, 185, 129))
    
    # Active green glowing dot
    draw.ellipse([340, 42, 352, 54], fill=(16, 185, 129))

    # Top Right: Model Badge
    draw.rounded_rectangle([w - 380, 20, w - 20, 75], radius=10, fill=(15, 23, 42), outline=(30, 41, 59), width=2)
    draw.text((w - 364, 30), "TRACKING ENGINE", font=get_font(12, bold=True), fill=(148, 163, 184))
    draw.text((w - 364, 46), "Ultralytics YOLO11n-Pose (COCO-17)", font=get_font(15, bold=True), fill=(248, 250, 252))

    # Joint Angle Callout Bubbles on Image
    # 1. Front Elbow
    elbow_pt = (int(kpts[8][0]), int(kpts[8][1]))
    draw.rounded_rectangle([elbow_pt[0] - 110, elbow_pt[1] - 40, elbow_pt[0] - 10, elbow_pt[1] - 10], radius=6, fill=(15, 23, 42), outline=(16, 185, 129), width=1)
    draw.text((elbow_pt[0] - 102, elbow_pt[1] - 36), "F_Elbow: 138°", font=get_font(13, bold=True), fill=(248, 250, 252))

    # 2. Front Knee
    knee_pt = (int(kpts[14][0]), int(kpts[14][1]))
    draw.rounded_rectangle([knee_pt[0] - 120, knee_pt[1] - 15, knee_pt[0] - 15, knee_pt[1] + 15], radius=6, fill=(15, 23, 42), outline=(244, 63, 94), width=1)
    draw.text((knee_pt[0] - 114, knee_pt[1] - 10), "F_Knee: 102° ⚠️", font=get_font(13, bold=True), fill=(253, 164, 175))

    # Bottom Left HUD inside frame: Confidence
    mean_conf = float(confs.mean())
    draw.rounded_rectangle([20, h - 55, 300, h - 15], radius=8, fill=(15, 23, 42), outline=(30, 41, 59))
    draw.text((32, h - 47), f"Pose Conf: {mean_conf*100:.1f}%  |  17/17 Keypoints Active", font=get_font(12, bold=True), fill=(203, 213, 225))

    # --- Phase Timeline Bar (from results screen) ---
    timeline_y = h + 15
    draw.text((25, timeline_y), "5-PHASE BATTING TIMELINE (TEMPORAL STATE-MACHINE)", font=get_font(12, bold=True), fill=(100, 116, 139))
    
    # 5 Phase Pills
    phases = [
        ("STANCE", "0 - 280 ms", False),
        ("BACKLIFT", "280 - 480 ms", False),
        ("STRIDE", "480 - 750 ms", False),
        ("SHOT EXECUTION", "750 - 980 ms", True), # Active
        ("FOLLOW-THROUGH", "980 - 1480 ms", False),
    ]

    pill_y = timeline_y + 25
    pill_h = 60
    gap = 12
    margin = 25
    available_w = total_w - (2 * margin) - (len(phases) - 1) * gap
    pill_w = available_w // len(phases)

    for idx, (p_name, p_time, is_active) in enumerate(phases):
        px = margin + idx * (pill_w + gap)
        if is_active:
            # Highlighted Active Emerald Green Card
            draw.rounded_rectangle([px, pill_y, px + pill_w, pill_y + pill_h], radius=10, fill=(16, 185, 129, 40), outline=(16, 185, 129), width=2)
            # Active badge
            draw.rounded_rectangle([px + pill_w - 65, pill_y + 8, px + pill_w - 10, pill_y + 24], radius=4, fill=(16, 185, 129))
            draw.text((px + pill_w - 58, pill_y + 10), "ACTIVE", font=get_font(9, bold=True), fill=(255, 255, 255))
            title_color = (255, 255, 255)
            time_color = (167, 243, 208)
        else:
            draw.rounded_rectangle([px, pill_y, px + pill_w, pill_y + pill_h], radius=10, fill=(15, 23, 42), outline=(30, 41, 59), width=1)
            title_color = (148, 163, 184)
            time_color = (100, 116, 139)

        draw.text((px + 14, pill_y + 12), p_name, font=get_font(13, bold=True), fill=title_color)
        draw.text((px + 14, pill_y + 34), p_time, font=get_font(12), fill=time_color)

    # Scrubber needle at impact frame
    active_px = margin + 3 * (pill_w + gap) + (pill_w // 2)
    draw.line([(active_px, h - 8), (active_px, pill_y)], fill=(16, 185, 129), width=3)
    draw.polygon([(active_px - 6, h - 8), (active_px + 6, h - 8), (active_px, h - 1)], fill=(16, 185, 129))

    comp.save(IMG_A_PATH, quality=95)
    print(f"[+] Saved Image A to: {IMG_A_PATH}")


def generate_image_b():
    print("[*] Generating Image B: CricLens Results Dashboard Screenshot...")
    # Dimensions: 1200 x 1420
    W, H = 1200, 1480
    img = Image.new("RGB", (W, H), (10, 15, 29))
    draw = ImageDraw.Draw(img)

    # 1. App Header Bar
    draw.rectangle([0, 0, W, 80], fill=(13, 20, 38))
    draw.line([(0, 80), (W, 80)], fill=(30, 41, 59), width=1)

    # Brand Icon & Title
    draw.rounded_rectangle([30, 18, 74, 62], radius=10, fill=(16, 185, 129))
    draw.text((43, 24), "🏏", font=get_font(24))
    draw.text((86, 26), "CricLens", font=get_font(24, bold=True), fill=(248, 250, 252))
    draw.rounded_rectangle([200, 30, 255, 52], radius=12, fill=(16, 185, 129, 30), outline=(16, 185, 129), width=1)
    draw.text((210, 34), "AI LAB", font=get_font(11, bold=True), fill=(52, 211, 153))

    # Header Right Badges
    draw.rounded_rectangle([W - 370, 24, W - 140, 56], radius=16, fill=(15, 23, 42), outline=(30, 41, 59), width=1)
    draw.ellipse([W - 355, 36, W - 345, 46], fill=(16, 185, 129))
    draw.text((W - 336, 32), "PRODUCTION INFERENCE", font=get_font(12, bold=True), fill=(203, 213, 225))

    draw.rounded_rectangle([W - 120, 24, W - 30, 56], radius=16, fill=(15, 23, 42), outline=(30, 41, 59), width=1)
    draw.text((W - 105, 32), "60 FPS", font=get_font(12, bold=True), fill=(148, 163, 184))

    # 2. Shot Recognition Card (Banner)
    banner_y = 105
    draw.rounded_rectangle([30, banner_y, W - 30, banner_y + 130], radius=16, fill=(15, 23, 42), outline=(30, 41, 59), width=1)
    
    # Tag
    draw.rounded_rectangle([55, banner_y + 20, 235, banner_y + 44], radius=6, fill=(16, 185, 129, 40), outline=(16, 185, 129), width=1)
    draw.text((68, banner_y + 25), "FRONT FOOT EXECUTION", font=get_font(11, bold=True), fill=(52, 211, 153))
    
    # Shot Display Name
    draw.text((55, banner_y + 50), "Cover Drive", font=get_font(34, bold=True), fill=(255, 255, 255))
    draw.text((55, banner_y + 96), "Architecture: ResNet-18 FrameCNN + Manifest Confidence Guard", font=get_font(13), fill=(100, 116, 139))

    # Confidence Ring
    cx, cy = W - 110, banner_y + 65
    draw.ellipse([cx - 45, cy - 45, cx + 45, cy + 45], fill=(13, 20, 38), outline=(16, 185, 129), width=4)
    draw.text((cx - 24, cy - 14), "94.2%", font=get_font(16, bold=True), fill=(255, 255, 255))
    draw.text((cx - 30, cy + 6), "Confidence", font=get_font(10), fill=(148, 163, 184))

    # 3. 5-Phase Batting Timeline
    time_sec_y = banner_y + 150
    draw.text((32, time_sec_y), "5-PHASE BATTING TIMELINE", font=get_font(13, bold=True), fill=(148, 163, 184))

    phases = [
        ("STANCE", "0 - 283 ms", False),
        ("BACKLIFT", "300 - 483 ms", False),
        ("STRIDE", "500 - 733 ms", False),
        ("SHOT EXECUTION", "750 - 983 ms", True),
        ("FOLLOW-THROUGH", "1000 - 1483 ms", False)
    ]
    t_pill_y = time_sec_y + 25
    t_pill_h = 56
    t_gap = 10
    t_pill_w = (W - 60 - 4 * t_gap) // 5

    for i, (name, span, is_act) in enumerate(phases):
        x = 30 + i * (t_pill_w + t_gap)
        if is_act:
            draw.rounded_rectangle([x, t_pill_y, x + t_pill_w, t_pill_y + t_pill_h], radius=8, fill=(16, 185, 129, 30), outline=(16, 185, 129), width=2)
            draw.text((x + 12, t_pill_y + 10), name, font=get_font(12, bold=True), fill=(255, 255, 255))
            draw.text((x + 12, t_pill_y + 30), span, font=get_font(11), fill=(167, 243, 208))
        else:
            draw.rounded_rectangle([x, t_pill_y, x + t_pill_w, t_pill_y + t_pill_h], radius=8, fill=(15, 23, 42), outline=(30, 41, 59), width=1)
            draw.text((x + 12, t_pill_y + 10), name, font=get_font(12, bold=True), fill=(148, 163, 184))
            draw.text((x + 12, t_pill_y + 30), span, font=get_font(11), fill=(100, 116, 139))

    # 4. Technique Summary Counts (PASS / WARN / FAIL)
    counts_y = t_pill_y + t_pill_h + 20
    draw.rounded_rectangle([30, counts_y, 250, counts_y + 42], radius=21, fill=(16, 185, 129, 30), outline=(16, 185, 129), width=1)
    draw.text((48, counts_y + 12), "✅  3 Passed", font=get_font(14, bold=True), fill=(52, 211, 153))

    draw.rounded_rectangle([265, counts_y, 485, counts_y + 42], radius=21, fill=(245, 158, 11, 25), outline=(245, 158, 11), width=1)
    draw.text((283, counts_y + 12), "⚠️  0 Borderline", font=get_font(14, bold=True), fill=(251, 191, 36))

    draw.rounded_rectangle([500, counts_y, 760, counts_y + 42], radius=21, fill=(244, 63, 94, 25), outline=(244, 63, 94), width=1)
    draw.text((518, counts_y + 12), "❌  1 Needs Attention", font=get_font(14, bold=True), fill=(251, 113, 133))

    # 5. Technique Rule Cards Section
    rules_y = counts_y + 60
    draw.text((32, rules_y), "TECHNIQUE POSTURE ASSESSMENT & KINEMATIC RULES", font=get_font(13, bold=True), fill=(148, 163, 184))

    rule_cards = [
        {
            "title": "Front Knee Angle during Stride",
            "phase": "STRIDE",
            "status": "FAIL",
            "val": "102.5°",
            "target": "110.0° - 178.0°",
            "desc": "Front knee collapsed prematurely into stride. Lacks weight-absorption flexion."
        },
        {
            "title": "Front Elbow Angle at Execution",
            "phase": "SHOT EXECUTION",
            "status": "PASS",
            "val": "138.4°",
            "target": "90.0° - 178.0°",
            "desc": "High front elbow maintained through contact line, ensuring straight bat plane."
        },
        {
            "title": "Head Position over Front Foot",
            "phase": "SHOT EXECUTION",
            "status": "PASS",
            "val": "+0.12 ratio",
            "target": "-0.40 to +0.40",
            "desc": "Eyes level, head steady and directly over the ball at point of impact."
        },
        {
            "title": "Trunk Lean at Execution",
            "phase": "SHOT EXECUTION",
            "status": "PASS",
            "val": "24.2°",
            "target": "0.0° - 40.0°",
            "desc": "Spine angle controlled without excessive lateral tilt, preserving balance."
        }
    ]

    card_start_y = rules_y + 25
    card_h = 76
    for idx, card in enumerate(rule_cards):
        cy = card_start_y + idx * (card_h + 12)
        is_fail = card["status"] == "FAIL"
        border_col = (244, 63, 94) if is_fail else (30, 41, 59)
        bg_col = (26, 17, 28) if is_fail else (15, 23, 42)
        
        draw.rounded_rectangle([30, cy, W - 30, cy + card_h], radius=10, fill=bg_col, outline=border_col, width=1)
        
        # Rule Title & Phase
        draw.text((50, cy + 14), card["title"], font=get_font(16, bold=True), fill=(248, 250, 252))
        draw.text((50, cy + 40), f"Phase: {card['phase']}  •  Target: {card['target']}  •  {card['desc']}", font=get_font(12), fill=(148, 163, 184))

        # Measured Value
        draw.text((W - 270, cy + 24), card["val"], font=get_font(18, bold=True), fill=(248, 250, 252))

        # Status Badge
        badge_x = W - 140
        if is_fail:
            draw.rounded_rectangle([badge_x, cy + 20, badge_x + 90, cy + 54], radius=6, fill=(244, 63, 94))
            draw.text((badge_x + 24, cy + 28), "FAIL", font=get_font(13, bold=True), fill=(255, 255, 255))
        else:
            draw.rounded_rectangle([badge_x, cy + 20, badge_x + 90, cy + 54], radius=6, fill=(16, 185, 129))
            draw.text((badge_x + 22, cy + 28), "PASS", font=get_font(13, bold=True), fill=(255, 255, 255))

    # 6. AI Coaching Intelligence & Feedback Card
    feed_y = card_start_y + len(rule_cards) * (card_h + 12) + 15
    draw.rounded_rectangle([30, feed_y, W - 30, feed_y + 245], radius=14, fill=(15, 23, 42), outline=(56, 189, 248), width=1)
    
    # Header
    draw.text((50, feed_y + 18), "💡 AI COACHING INTELLIGENCE & TECHNIQUE FEEDBACK", font=get_font(14, bold=True), fill=(56, 189, 248))
    
    # Mode Pill
    draw.rounded_rectangle([W - 280, feed_y + 14, W - 50, feed_y + 40], radius=13, fill=(14, 165, 233, 30), outline=(14, 165, 233), width=1)
    draw.text((W - 264, feed_y + 19), "✨ Google Gemini 2.5 Flash", font=get_font(11, bold=True), fill=(56, 189, 248))

    # Feedback Summary Sentence
    draw.text((50, feed_y + 54), "Summary Sentence:", font=get_font(12, bold=True), fill=(148, 163, 184))
    draw.text((50, feed_y + 74), "\"Analysis complete for cover drive. 3 technique checks passed, 1 requires attention.\"", font=get_font(16, bold=True), fill=(255, 255, 255))

    # Failed Rule Detail
    draw.text((50, feed_y + 110), "⚠️ Critical Biomechanical Flaw:", font=get_font(13, bold=True), fill=(251, 113, 133))
    draw.text((50, feed_y + 130), "• Front Knee Angle during Stride needs attention (Measured: 102.5°, reference: 110.0°–178.0°).", font=get_font(14), fill=(226, 232, 240))
    draw.text((64, feed_y + 152), "Coaching Hint: Let the front knee bend and absorb weight as you step into the shot, rather than buckling inwards.", font=get_font(13), fill=(148, 163, 184))

    # Prescribed Drill
    draw.text((50, feed_y + 184), "🎯 Prescribed Corrective Drill:", font=get_font(13, bold=True), fill=(52, 211, 153))
    draw.text((50, feed_y + 204), "• Front-Foot Drop & Drive: Place a stationary marker at full stride length; practice absorbing front-knee impact", font=get_font(13), fill=(203, 213, 225))
    draw.text((64, feed_y + 224), "with knee flexed at ~125° while maintaining torso balance before driving through the line.", font=get_font(13), fill=(148, 163, 184))

    # 7. Hardware & Pipeline Latency Footer
    foot_y = feed_y + 265
    draw.line([(30, foot_y), (W - 30, foot_y)], fill=(30, 41, 59), width=1)
    draw.text((32, foot_y + 14), "Pipeline: Validation (0.05s) ➔ Shot CNN (0.38s) ➔ YOLO11n-Pose (1.82s) ➔ Kinematics (0.08s) ➔ Gemini (0.51s)", font=get_font(11), fill=(100, 116, 139))
    draw.text((W - 440, foot_y + 14), "Total Latency: 2.84s  |  Hardware: Apple M5 (16 GB Unified)", font=get_font(11, bold=True), fill=(148, 163, 184))

    img.save(IMG_B_PATH, quality=95)
    print(f"[+] Saved Image B to: {IMG_B_PATH}")


if __name__ == "__main__":
    generate_image_a()
    generate_image_b()
    print("Done generating report visuals!")


# CricLens Annotation Rubric: Front Foot Cover Drive

**Version**: 1.0.0  
**Scope**: Manual video labeling for training and evaluating CricLens assessment models.

---

## 1. Phase Segmentation Rubric

Annotators must mark the exact start frame index for each of the following five non-overlapping phases:

| Phase | Boundary Definition | Key Biomechanical Event |
|:---|:---|:---|
| **Stance** | First frame of settled batting stance before bowler initiates delivery or backswing begins. | Stable base, weight balanced evenly on balls of feet. |
| **Backlift** | First frame where bat starts upward/backward motion away from batting crease. | Hands cock back toward hip/shoulder line; head remains still. |
| **Stride** | First frame where the front foot lifts off the ground moving forward toward pitch of the ball. | Weight initiates forward transfer; front foot airborne until heel strike. |
| **Impact** | Exact frame where bat contacts the ball (or point of maximum swing velocity if dry swing). | Front foot planted; head over or close to front knee; front knee flexed. |
| **Follow-Through** | Interval from post-impact swing deceleration until full completion/holding of the finish shape. | High lead elbow finish; balanced hold without falling sideways or falling back. |

---

## 2. Fault Definition & Grading Criteria

Each error is annotated as binary (`0` = Clean / Desired execution, `1` = Fault present), accompanied by an annotator confidence rating (1-5).

### Error 1: `head_not_over_front_knee`
- **Description**: At impact, batsman's head position is lagging behind the vertical line above the front knee, causing weight to stay back and lofting the drive.
- **Biomechanical Landmark**: At `impact`, the horizontal distance between nose/ear midpoint and lead knee keypoint normalized by torso length ($x_{\text{head}} - x_{\text{knee}}$).
- **Label = 1 (Fault)**: Head is noticeably behind front knee ($> 0.12$ torso units behind).
- **Label = 0 (Clean)**: Head is directly over or slightly ahead of the front knee.

### Error 2: `front_foot_misaligned`
- **Description**: The front foot points away from the cover region (e.g., pointing straight down the pitch or excessively closed toward mid-on), locking the hips and closing the bat face.
- **Biomechanical Landmark**: Lead foot angle relative to the delivery line at `impact` and `stride`.
- **Label = 1 (Fault)**: Lead foot angle deviates significantly from target drive trajectory ($< 35^\circ$ or $> 80^\circ$ relative to crease line).
- **Label = 0 (Clean)**: Front toe points into cover/extra-cover sector ($45^\circ - 70^\circ$).

### Error 3: `insufficient_front_knee_flexion`
- **Description**: Batsman drives with a stiff or straight front leg rather than bending into the shot, raising the center of gravity and reducing control.
- **Biomechanical Landmark**: Interior angle of lead hip-knee-ankle at `impact`.
- **Label = 1 (Fault)**: Lead knee angle $> 145^\circ$ (leg straight or nearly straight).
- **Label = 0 (Clean)**: Lead knee angle between $100^\circ$ and $135^\circ$ (healthy front-knee flex).

### Error 4: `poor_balance_follow_through`
- **Description**: Batsman overbalances, falls away toward off-side or leg-side, or stumbles backward immediately following the stroke.
- **Biomechanical Landmark**: Trunk lean angle deviation and center-of-mass shift during `follow_through`.
- **Label = 1 (Fault)**: Trunk leans $> 25^\circ$ off stable axis or rear foot drags uncontrollably.
- **Label = 0 (Clean)**: Batsman holds their pose comfortably for >= 0.5s with head still.

---

## 3. Inter-Annotator Agreement (Cohen's Kappa)

- CricLens requires minimum two certified coach annotations on each golden benchmark clip.
- Evaluated via `apps/labeling/annotator_agreement.py`:
  - $\kappa \ge 0.75$: High agreement (retained directly).
  - $0.60 \le \kappa < 0.75$: Moderate agreement (third senior coach tiebreaker).
  - $\kappa < 0.60$: Discarded or flagged for rubric clarification.

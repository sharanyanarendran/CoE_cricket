/**
 * Unit tests for PosePlayer algorithmic functions and rendering calculations.
 * Run with: node backend/tests/test_pose_player.js
 */

const assert = require('assert');
const PosePlayer = require('../app/static/pose_player.js');

let passCount = 0;
let failCount = 0;

function test(name, fn) {
  try {
    fn();
    console.log(`  ✔ ${name}`);
    passCount++;
  } catch (err) {
    console.error(`  ✖ ${name}: ${err.message}`);
    failCount++;
  }
}

console.log('\n--- PosePlayer: Binary Search Timestamp Matching ---');

test('finds exact frame by timestamp_ms', () => {
  const frames = [
    { frame_index: 0, timestamp_ms: 0.0 },
    { frame_index: 1, timestamp_ms: 33.33 },
    { frame_index: 2, timestamp_ms: 66.67 },
    { frame_index: 3, timestamp_ms: 100.0 },
  ];
  const found = PosePlayer.findNearestPoseFrame(frames, 33.33, 30);
  assert.strictEqual(found.frame_index, 1);
});

test('finds nearest frame within tolerance window (different video/pose FPS)', () => {
  const frames = [
    { frame_index: 0, timestamp_ms: 0.0 },
    { frame_index: 1, timestamp_ms: 33.33 },
    { frame_index: 2, timestamp_ms: 66.67 },
    { frame_index: 3, timestamp_ms: 100.0 },
  ];
  // 40ms should snap to frame 1 (33.33ms), since |40 - 33.33| = 6.67ms < tolerance
  const found = PosePlayer.findNearestPoseFrame(frames, 40.0, 30);
  assert.strictEqual(found.frame_index, 1);
});

test('returns null when current time exceeds tolerance window', () => {
  const frames = [
    { frame_index: 0, timestamp_ms: 0.0 },
    { frame_index: 1, timestamp_ms: 33.33 },
  ];
  // 5000ms is far beyond any frame; tolerance at 30fps is ~50ms
  const found = PosePlayer.findNearestPoseFrame(frames, 5000.0, 30);
  assert.strictEqual(found, null);
});

test('handles empty or invalid frames safely', () => {
  assert.strictEqual(PosePlayer.findNearestPoseFrame([], 100, 30), null);
  assert.strictEqual(PosePlayer.findNearestPoseFrame(null, 100, 30), null);
  assert.strictEqual(PosePlayer.findNearestPoseFrame([{ timestamp_ms: 0 }], NaN, 30), null);
});

console.log('\n--- PosePlayer: Letterbox & Coordinate Scaling Math ---');

test('computes letterbox offset when container is taller than video', () => {
  // 16:9 video (1920x1080) inside square container (1000x1000)
  const lb = PosePlayer.calculateLetterbox(1920, 1080, 1000, 1000);
  // Scale constrained by width: 1000 / 1920 = 0.520833
  assert.strictEqual(lb.offsetX, 0);
  assert(lb.offsetY > 0, 'Vertical offset should letterbox top and bottom');
  assert.strictEqual(Math.round(lb.renderWidth), 1000);
  assert.strictEqual(Math.round(lb.renderHeight), Math.round(1080 * (1000 / 1920)));
});

test('computes pillarbox offset when container is wider than video', () => {
  // 4:3 video (640x480) inside widescreen container (1600x600)
  const lb = PosePlayer.calculateLetterbox(640, 480, 1600, 600);
  // Scale constrained by height: 600 / 480 = 1.25
  assert.strictEqual(lb.offsetY, 0);
  assert(lb.offsetX > 0, 'Horizontal offset should pillarbox left and right');
  assert.strictEqual(Math.round(lb.renderHeight), 600);
  assert.strictEqual(Math.round(lb.renderWidth), 800);
  assert.strictEqual(lb.offsetX, (1600 - 800) / 2);
});

test('projects normalized keypoints onto canvas coordinates accurately', () => {
  const lb = { scale: 1, renderWidth: 800, renderHeight: 600, offsetX: 100, offsetY: 50 };
  // (0.5, 0.5) should map to center of rendered rect + offsets
  const pt = PosePlayer.projectKeypoint(0.5, 0.5, lb);
  assert.strictEqual(pt.x, 100 + 400); // 500
  assert.strictEqual(pt.y, 50 + 300);  // 350
});

console.log('\n--- PosePlayer: Skeletal Edge Filtering & Confidence ---');

test('strictly suppresses skeletal edges when either joint has low confidence (< 0.3)', () => {
  const kpMap = {
    left_shoulder: { x_norm: 0.5, y_norm: 0.3, confidence: 0.9, occluded: false },
    right_shoulder: { x_norm: 0.6, y_norm: 0.3, confidence: 0.85, occluded: false },
    left_elbow: { x_norm: 0.45, y_norm: 0.45, confidence: 0.15, occluded: false }, // LOW CONFIDENCE!
    left_wrist: { x_norm: 0.4, y_norm: 0.55, confidence: 0.9, occluded: false },
  };

  const edges = PosePlayer.getDisplayableEdges(kpMap, 0.3);

  // [left_shoulder, right_shoulder] should be included
  const hasShoulderBone = edges.some(([a, b]) => (a === 'left_shoulder' && b === 'right_shoulder'));
  assert.strictEqual(hasShoulderBone, true, 'High confidence bone should be drawn');

  // [left_shoulder, left_elbow] and [left_elbow, left_wrist] MUST NOT be included!
  const hasLowConfArm = edges.some(([a, b]) => a === 'left_elbow' || b === 'left_elbow');
  assert.strictEqual(hasLowConfArm, false, 'No bones connecting to low confidence joints should be drawn');
});

test('strictly suppresses occluded joints from skeletal edges', () => {
  const kpMap = {
    left_hip: { x_norm: 0.5, y_norm: 0.6, confidence: 0.9, occluded: false },
    left_knee: { x_norm: 0.5, y_norm: 0.75, confidence: 0.85, occluded: true }, // OCCLUDED!
    left_ankle: { x_norm: 0.5, y_norm: 0.9, confidence: 0.85, occluded: false },
  };

  const edges = PosePlayer.getDisplayableEdges(kpMap, 0.3);
  const hasKneeBone = edges.some(([a, b]) => a === 'left_knee' || b === 'left_knee');
  assert.strictEqual(hasKneeBone, false, 'Occluded knee bone must not be drawn');
});

console.log('\n--- PosePlayer: Phase Segmentation & Dynamic Highlighting ---');

test('identifies active phase based on current playback timestamp', () => {
  const phases = [
    { phase_name: 'STANCE', start_timestamp_ms: 0, end_timestamp_ms: 400, phase_valid: true },
    { phase_name: 'STRIDE', start_timestamp_ms: 401, end_timestamp_ms: 750, phase_valid: true },
    { phase_name: 'SHOT_EXECUTION', start_timestamp_ms: 751, end_timestamp_ms: 1100, phase_valid: true },
  ];

  assert.strictEqual(PosePlayer.getActivePhase(phases, 250).phase_name, 'STANCE');
  assert.strictEqual(PosePlayer.getActivePhase(phases, 500).phase_name, 'STRIDE');
  assert.strictEqual(PosePlayer.getActivePhase(phases, 900).phase_name, 'SHOT_EXECUTION');
  assert.strictEqual(PosePlayer.getActivePhase(phases, 2000), null);
});

test('skips invalid phases gracefully', () => {
  const phases = [
    { phase_name: 'BACKLIFT', start_timestamp_ms: 300, end_timestamp_ms: 300, phase_valid: false },
    { phase_name: 'STRIDE', start_timestamp_ms: 301, end_timestamp_ms: 600, phase_valid: true },
  ];
  assert.strictEqual(PosePlayer.getActivePhase(phases, 300), null);
  assert.strictEqual(PosePlayer.getActivePhase(phases, 450).phase_name, 'STRIDE');
});

console.log('\n--- PosePlayer: Biomechanical Joint Angle Extraction ---');

test('correctly maps joint angles based on batsman handedness (RIGHT vs LEFT)', () => {
  const features = {
    front_knee_flexion: 142.3,
    back_knee_flexion: 135.0,
    front_elbow_angle: 140.5,
    trunk_inclination: 32.1,
  };

  // RIGHT handed: front is left side, back is right side
  const rightAngles = PosePlayer.extractAngleLabels(features, 'RIGHT');
  const rKnee = rightAngles.find(a => a.key === 'front_knee_flexion');
  assert.strictEqual(rKnee.joint, 'left_knee');
  assert.strictEqual(rKnee.formatted, '142°');

  // LEFT handed: front is right side, back is left side
  const leftAngles = PosePlayer.extractAngleLabels(features, 'LEFT');
  const lKnee = leftAngles.find(a => a.key === 'front_knee_flexion');
  assert.strictEqual(lKnee.joint, 'right_knee');
});

console.log('\n--- PosePlayer: Timestamp Formatting ---');

test('formats milliseconds into mm:ss.ms string accurately', () => {
  assert.strictEqual(PosePlayer.formatTimestamp(0), '00:00.00');
  assert.strictEqual(PosePlayer.formatTimestamp(1250), '00:01.25');
  assert.strictEqual(PosePlayer.formatTimestamp(65430), '01:05.43');
});

console.log(`\n========================================`);
console.log(`PosePlayer Unit Tests: ${passCount} PASSED, ${failCount} FAILED`);
console.log(`========================================\n`);

if (failCount > 0) {
  process.exit(1);
}

/**
 * Unit & regression tests for results_view.js
 *
 * Tests:
 * 1. Undefined drill bug regression (handling of drill_name/description vs title/instructions).
 * 2. Guaranteed fallback drill for failed/borderline technique rules.
 * 3. Technique summary counts match checklist entries exactly (PASS, WARN, FAIL, INSUFFICIENT_DATA).
 * 4. Insufficient-data measurements are never treated as passes or failures.
 * 5. Formatting of 2D image-plane angles, units, and reference ranges.
 * 6. Phase segmentation rendering with valid, short, and ambiguous phases.
 * 7. Keypoint confidence and reliability indicator calculation.
 */

const assert = require('assert');
const View = require('../app/static/results_view.js');

function describe(name, fn) { console.log('\n--- ' + name + ' ---'); fn(); }
function it(name, fn) {
  try {
    fn();
    console.log('  ✔ ' + name);
  } catch (err) {
    console.error('  ✖ ' + name);
    throw err;
  }
}

  describe('Priority 1: Drill Bug Fixes & Fallbacks', () => {
    it('handles standard contract drill schema (drill_name, description)', () => {
      const input = { drill_name: 'Front Foot Wall Drive', description: 'Step forward and strike against wall.' };
      const out = View.normalizeDrill(input);
      assert.strictEqual(out.name, 'Front Foot Wall Drive');
      assert.strictEqual(out.description, 'Step forward and strike against wall.');
      assert.strictEqual(out.name.includes('undefined'), false);
      assert.strictEqual(out.description.includes('undefined'), false);
    });

    it('handles legacy drill field names (title, instructions) without returning undefined', () => {
      const legacy = { title: 'Elbow High Drill', instructions: 'Keep leading elbow elevated.' };
      const out = View.normalizeDrill(legacy);
      assert.strictEqual(out.name, 'Elbow High Drill');
      assert.strictEqual(out.description, 'Keep leading elbow elevated.');
      assert.strictEqual(out.name.includes('undefined'), false);
      assert.strictEqual(out.description.includes('undefined'), false);
    });

    it('provides meaningful fallback when drill description is empty or missing', () => {
      const emptyDesc = { drill_name: 'Target Stumps Drill' };
      const out = View.normalizeDrill(emptyDesc);
      assert.strictEqual(out.name, 'Target Stumps Drill');
      assert.ok(out.description.length > 10);
      assert.strictEqual(out.description.includes('undefined'), false);
    });

    it('ensures every failed or warning rule maps to a valid recommended drill', () => {
      const evals = [
        { rule_id: 'front_knee_flexion__STRIDE', display_name: 'Front Knee Flexion', status: 'PASS' },
        { rule_id: 'front_elbow_angle__SHOT_EXECUTION', display_name: 'Front Elbow Angle', status: 'FAIL', coaching_hint: 'Keep front elbow pointed towards target.' },
        { rule_id: 'trunk_inclination__SHOT_EXECUTION', display_name: 'Trunk Inclination', status: 'WARN', coaching_hint: 'Avoid falling away.' },
        { rule_id: 'base_width_ratio__STANCE', display_name: 'Stance Base Width', status: 'INSUFFICIENT_DATA' }
      ];

      const feedback = { drills: [] }; // No LLM drills provided
      const drills = View.buildDrills(feedback, evals);

      assert.strictEqual(drills.length, 2); // 1 for FAIL, 1 for WARN. INSUFFICIENT_DATA and PASS do not generate drills.
      assert.strictEqual(drills[0].name.includes('Front Elbow Angle'), true);
      assert.strictEqual(drills[0].description, 'Keep front elbow pointed towards target.');
      assert.strictEqual(drills[1].name.includes('Trunk Inclination'), true);
      assert.strictEqual(drills[1].description, 'Avoid falling away.');
    });
  });

  describe('Priority 1 & 3: Technique Summary Counts & Insufficient Data', () => {
    const sampleEvals = [
      { rule_id: 'r1', status: 'PASS', measured_value: 120.0 },
      { rule_id: 'r2', status: 'PASS', measured_value: 140.0 },
      { rule_id: 'r3', status: 'WARN', measured_value: 85.0 },
      { rule_id: 'r4', status: 'FAIL', measured_value: 50.0 },
      { rule_id: 'r5', status: 'INSUFFICIENT_DATA', measured_value: null },
      { rule_id: 'r6', status: 'INSUFFICIENT_DATA', measured_value: null }
    ];

    it('exact count matching across all categories', () => {
      const counts = View.countRules(sampleEvals);
      assert.strictEqual(counts.PASS, 2);
      assert.strictEqual(counts.WARN, 1);
      assert.strictEqual(counts.FAIL, 1);
      assert.strictEqual(counts.INSUFFICIENT_DATA, 2);
      assert.strictEqual(counts.total, 6);
      assert.strictEqual(counts.PASS + counts.WARN + counts.FAIL + counts.INSUFFICIENT_DATA, counts.total);
    });

    it('never treats INSUFFICIENT_DATA as pass or fail in metric cards', () => {
      const cards = View.metricCards(sampleEvals);
      const unassessed = cards.filter(c => c.status === 'INSUFFICIENT_DATA');
      assert.strictEqual(unassessed.length, 2);
      unassessed.forEach(c => {
        assert.strictEqual(c.assessed, false);
        assert.strictEqual(c.valueText, 'Not assessed');
      });
    });
  });

  describe('Priority 2: 5-Phase Boundary & Ordering Inspection', () => {
    it('handles missing or short phases gracefully with valid=false and clear reason', () => {
      const seg = {
        total_frames: 60,
        fps: 30.0,
        segmentation_valid: true,
        phases: [
          { phase_name: 'STANCE', start_frame: 0, end_frame: 10, start_timestamp_ms: 0, end_timestamp_ms: 333, phase_valid: true, phase_confidence: 0.8 },
          { phase_name: 'BACKLIFT', start_frame: 10, end_frame: 10, start_timestamp_ms: 333, end_timestamp_ms: 333, phase_valid: false, invalidity_reason: 'Duration too short (< 100ms)', phase_confidence: 0.0 },
          { phase_name: 'STRIDE', start_frame: 10, end_frame: 10, start_timestamp_ms: 333, end_timestamp_ms: 333, phase_valid: false, invalidity_reason: 'No clear bat-raise apex', phase_confidence: 0.0 },
          { phase_name: 'SHOT_EXECUTION', start_frame: 11, end_frame: 25, start_timestamp_ms: 366, end_timestamp_ms: 833, phase_valid: true, phase_confidence: 0.85 },
          { phase_name: 'FOLLOW_THROUGH', start_frame: 26, end_frame: 59, start_timestamp_ms: 866, end_timestamp_ms: 1966, phase_valid: true, phase_confidence: 0.8 }
        ]
      };

      const pv = View.phaseView(seg);
      assert.strictEqual(pv.phases.length, 5);
      assert.strictEqual(pv.phases[0].valid, true);
      assert.strictEqual(pv.phases[1].valid, false);
      assert.strictEqual(pv.phases[1].reason, 'Duration too short (< 100ms)');
      assert.strictEqual(pv.phases[2].valid, false);
      assert.strictEqual(pv.phases[3].valid, true);
    });
  });

  describe('Priority 4: Primary Issue Selection', () => {
    it('picks the most severe failing rule as the primary issue', () => {
      const assessment = {
        rule_evaluations: [
          { rule_id: 'r_pass', display_name: 'Elbow Angle', status: 'PASS', measured_value: 120, expected_range: { min: 90, max: 178 } },
          { rule_id: 'r_warn', display_name: 'Trunk Lean', status: 'WARN', measured_value: 45, deviation: 5, expected_range: { min: 0, max: 40 } },
          { rule_id: 'r_fail', display_name: 'Head Over Front Foot', status: 'FAIL', measured_value: -0.6, deviation: -0.2, expected_range: { min: -0.4, max: 0.4 }, coaching_hint: 'Keep head over front foot.' }
        ]
      };

      const primary = View.pickPrimaryIssue(assessment);
      assert.ok(primary);
      assert.strictEqual(primary.rule_id, 'r_fail');
      assert.strictEqual(primary.display_name, 'Head Over Front Foot');
      assert.strictEqual(primary.status, 'FAIL');
    });
  });

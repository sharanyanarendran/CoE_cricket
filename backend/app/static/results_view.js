/*
 * CricLens results view-model helpers.
 *
 * Pure functions (no DOM) so the dashboard logic is unit-testable under Node
 * (see backend/tests/frontend/results_view.test.js) and reused by index.html.
 *
 * Every number shown to the user is derived from the API payload; counts are recomputed from the
 * checklist itself so the summary can never disagree with the individual entries.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.CricLensView = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const STATUS = {
    PASS: { label: 'Pass', cls: 'pass', color: '#10b981' },
    WARN: { label: 'Borderline', cls: 'warn', color: '#f59e0b' },
    FAIL: { label: 'Outside range', cls: 'fail', color: '#f43f5e' },
    INSUFFICIENT_DATA: { label: 'Not assessed', cls: 'na', color: '#6b7280' },
    SKIPPED: { label: 'Skipped', cls: 'na', color: '#6b7280' },
  };
  const UNKNOWN_STATUS = { label: 'Unknown', cls: 'na', color: '#6b7280' };

  const WARNING_TEXT = {
    TRACKING_DISCONTINUITY: 'The tracked person jumped between frames (the detector probably switched to another person). Frames before the jump were excluded from phase timing.',
    AMBIGUOUS_BACKLIFT_STRIDE: 'No clear bat-raise apex was found, so backlift and stride could not be separated.',
    LOW_POSE_CONFIDENCE: 'Pose confidence was low in many frames.',
    MISSING_IMPORTANT_JOINTS: 'Key joints (shoulders, hips, knees or ankles) were often not visible.',
    SEVERE_MOTION_BLUR_OR_LOW_DETAIL: 'The video is blurry or low-detail, which reduces keypoint accuracy.',
    POOR_LIGHTING: 'Lighting is very dark or very bright, which reduces keypoint accuracy.',
    MULTIPLE_AMBIGUOUS_BATSMEN: 'More than one person was detected and the batter could not be identified reliably.',
    LOW_RESOLUTION: 'The video resolution is low.',
    VIDEO_TOO_SHORT: 'The video is too short for reliable analysis.',
  };

  function statusMeta(status) {
    return STATUS[status] || UNKNOWN_STATUS;
  }

  /** Counts straight from the checklist. sum(statuses) === total always holds. */
  function countRules(evals) {
    const list = Array.isArray(evals) ? evals : [];
    const c = { PASS: 0, WARN: 0, FAIL: 0, INSUFFICIENT_DATA: 0, SKIPPED: 0, UNKNOWN: 0, total: list.length };
    list.forEach(function (e) {
      const s = e && Object.prototype.hasOwnProperty.call(STATUS, e.status) ? e.status : 'UNKNOWN';
      c[s] += 1;
    });
    return c;
  }

  function isNum(v) {
    return typeof v === 'number' && isFinite(v);
  }

  function unitSuffix(unit) {
    if (unit === 'degrees') return '\u00b0';
    if (unit === 'ratio') return ' ratio';
    return unit ? ' ' + unit : '';
  }

  function formatValue(value, unit) {
    if (!isNum(value)) return '\u2014';
    return (unit === 'degrees' ? value.toFixed(1) : value.toFixed(2)) + unitSuffix(unit);
  }

  function formatRange(range, unit) {
    const lo = range && isNum(range.min) ? range.min : null;
    const hi = range && isNum(range.max) ? range.max : null;
    if (lo === null && hi === null) return 'no reference range';
    const suf = unitSuffix(unit);
    if (lo !== null && hi !== null) return lo + '\u2013' + hi + suf;
    return lo !== null ? '\u2265 ' + lo + suf : '\u2264 ' + hi + suf;
  }

  function reliabilityOf(e) {
    const conf = isNum(e.confidence) ? e.confidence : null;
    let label = e.reliability;
    if (!label) {
      if (!isNum(e.measured_value)) label = 'UNAVAILABLE';
      else if (conf === null) label = 'UNKNOWN';
      else label = conf >= 0.8 ? 'HIGH' : (conf >= (isNum(e.min_confidence_required) ? e.min_confidence_required : 0.5) ? 'MEDIUM' : 'LOW');
    }
    return { label: label, confidencePct: conf === null ? null : Math.round(conf * 100) };
  }

  /** One card per checklist entry. Unassessed entries never display a number as a result. */
  function metricCards(evals) {
    return (Array.isArray(evals) ? evals : []).map(function (e) {
      const assessed = e.status === 'PASS' || e.status === 'WARN' || e.status === 'FAIL';
      const meta = statusMeta(e.status);
      return {
        id: e.rule_id,
        title: e.display_name || e.rule_id || 'Check',
        phase: e.phase ? String(e.phase).replace(/_/g, ' ') : null,
        assessed: assessed,
        status: e.status,
        statusLabel: meta.label,
        statusCls: meta.cls,
        color: meta.color,
        valueText: assessed ? formatValue(e.measured_value, e.unit) : 'Not assessed',
        rangeText: formatRange(e.expected_range, e.unit),
        reliability: reliabilityOf(e),
        note: assessed ? null : (e.reason || 'Required joints were not sufficiently visible.'),
        observedText: !assessed && isNum(e.observed_value) ? 'Low-confidence reading ' + formatValue(e.observed_value, e.unit) + ' (not used)' : null,
        hint: e.coaching_hint || null,
      };
    });
  }

  function firstText() {
    for (let i = 0; i < arguments.length; i++) {
      const v = arguments[i];
      if (typeof v === 'string' && v.trim()) return v.trim();
    }
    return null;
  }

  /** Accepts the contract shape (drill_name/description) and legacy shapes; never yields undefined text. */
  function normalizeDrill(d) {
    if (!d || typeof d !== 'object') return null;
    const name = firstText(d.drill_name, d.name, d.title);
    const desc = firstText(d.description, d.instructions, d.details);
    if (!name && !desc) return null;
    return {
      name: name || 'Practice drill',
      description: desc || 'No further instructions were provided for this drill; consult a qualified coach.',
      ruleId: d.rule_id || null,
      phase: d.phase || null,
      source: d.source || null,
      forStatus: d.addresses_status || null,
    };
  }

  /** Normalised drills; guarantees each FAIL/WARN check has a drill (meaningful fallback if the API omitted one). */
  function buildDrills(feedback, evals) {
    const out = [];
    ((feedback && feedback.drills) || []).forEach(function (d) {
      const n = normalizeDrill(d);
      if (n) out.push(n);
    });
    (Array.isArray(evals) ? evals : []).forEach(function (e) {
      if (e.status !== 'FAIL' && e.status !== 'WARN') return;
      const label = e.display_name || e.rule_id || 'this check';
      if (out.some(function (d) { return d.ruleId && d.ruleId === e.rule_id; })) return;
      if (out.some(function (d) { return d.name.toLowerCase().indexOf(label.toLowerCase()) !== -1; })) return;
      out.push({
        name: 'Focus Drill: ' + label,
        description: e.coaching_hint || ('Practise this shot with a deliberate focus on ' + label.toLowerCase() + '. Consult a qualified coach for personalised guidance.'),
        ruleId: e.rule_id || null,
        phase: e.phase || null,
        source: 'UI_FALLBACK',
        forStatus: e.status,
      });
    });
    // Drills for failed checks first, then borderline, then everything else.
    const rank = function (d) { return d.forStatus === 'FAIL' ? 0 : (d.forStatus === 'WARN' ? 1 : 2); };
    return out.map(function (d, i) { return [d, i]; })
      .sort(function (a, b) { return rank(a[0]) - rank(b[0]) || a[1] - b[1]; })
      .map(function (x) { return x[0]; });
  }

  function relDeviation(e) {
    const r = e.expected_range || {};
    const lo = isNum(r.min) ? r.min : null;
    const hi = isNum(r.max) ? r.max : null;
    const width = lo !== null && hi !== null ? hi - lo : Math.abs(hi !== null ? hi : (lo || 1));
    return Math.abs(isNum(e.deviation) ? e.deviation : 0) / (width || 1);
  }

  /** Server-provided primary_issue, else derived (legacy results). Unassessed checks are never candidates. */
  function pickPrimaryIssue(assessment) {
    if (assessment && assessment.primary_issue) return assessment.primary_issue;
    const evals = (assessment && assessment.rule_evaluations) || [];
    const order = ['FAIL', 'WARN'];
    for (let i = 0; i < order.length; i++) {
      const c = evals.filter(function (e) { return e.status === order[i] && isNum(e.measured_value); });
      if (c.length) {
        const e = c.reduce(function (a, b) { return relDeviation(b) > relDeviation(a) ? b : a; });
        return {
          rule_id: e.rule_id, display_name: e.display_name, status: e.status, phase: e.phase,
          measured_value: e.measured_value, unit: e.unit, deviation: e.deviation,
          expected_range: e.expected_range, confidence: e.confidence, coaching_hint: e.coaching_hint,
        };
      }
    }
    return null;
  }

  function phaseView(seg) {
    if (!seg || !Array.isArray(seg.phases)) {
      return { phases: [], segmentationValid: false, warnings: [], reason: 'Phase segmentation was not returned.' };
    }
    const phases = seg.phases.map(function (p) {
      const valid = p.phase_valid === true;
      const s = isNum(p.start_timestamp_ms) ? p.start_timestamp_ms : (isNum(p.start_ms) ? p.start_ms : null);
      const e = isNum(p.end_timestamp_ms) ? p.end_timestamp_ms : (isNum(p.end_ms) ? p.end_ms : null);
      let dur = null;
      if (valid) dur = isNum(p.duration_ms) ? p.duration_ms : (s !== null && e !== null ? Math.max(0, e - s) : null);
      return {
        name: String(p.phase_name || '').replace(/_/g, ' '),
        valid: valid,
        startMs: s, endMs: e, durationMs: dur,
        confidence: isNum(p.phase_confidence) ? p.phase_confidence : null,
        startFrame: p.start_frame, endFrame: p.end_frame,
        reason: valid ? null : (p.invalidity_reason || 'Not enough evidence in the video to place this phase.'),
      };
    });
    return {
      phases: phases,
      segmentationValid: seg.segmentation_valid === true,
      warnings: Array.isArray(seg.warnings) ? seg.warnings : [],
      reason: seg.invalidity_reason || null,
      analysedRange: seg.analysed_frame_range || null,
      excludedRanges: seg.excluded_frame_ranges || [],
    };
  }

  function describeWarning(w) {
    const code = typeof w === 'string' ? w : (w && w.code) || '';
    if (code.indexOf('SHOT_ABSTAINED') === 0) return 'The shot could not be recognised with enough confidence.';
    return WARNING_TEXT[code] || (w && w.message) || code;
  }

  /** ABSTAINED | INSUFFICIENT_DATA | PARTIAL | COMPLETE */
  function resultState(result) {
    const shot = (result && result.shot_result) || {};
    const a = (result && result.assessment) || {};
    if (shot.status === 'ABSTAIN' || a.overall_status === 'ABSTAINED') return 'ABSTAINED';
    const c = countRules(a.rule_evaluations);
    const assessed = c.PASS + c.WARN + c.FAIL;
    if (c.total === 0 || assessed === 0) return 'INSUFFICIENT_DATA';
    return assessed < c.total ? 'PARTIAL' : 'COMPLETE';
  }

  const STATE_MESSAGE = {
    ABSTAINED: 'The shot was not recognised with enough confidence, so no technique assessment is shown.',
    INSUFFICIENT_DATA: 'Not enough clear pose data to assess technique. Try a side-on clip with the whole body in frame, good light and a steady camera.',
    PARTIAL: 'Some checks could not be assessed (joints hidden or the required phase was not detected). Only assessed checks count towards pass/fail.',
    COMPLETE: null,
  };

  return {
    statusMeta: statusMeta, countRules: countRules, formatValue: formatValue, formatRange: formatRange,
    metricCards: metricCards, normalizeDrill: normalizeDrill, buildDrills: buildDrills,
    pickPrimaryIssue: pickPrimaryIssue, phaseView: phaseView, describeWarning: describeWarning,
    resultState: resultState, STATE_MESSAGE: STATE_MESSAGE, reliabilityOf: reliabilityOf,
  };
});

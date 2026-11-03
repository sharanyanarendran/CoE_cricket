/**
 * Unit tests for CricLensHistoryView helpers and Chart.js configuration generators.
 * Run with: node backend/tests/test_history_view.js
 */

const assert = require('assert');
const HistoryView = require('../app/static/history_view.js');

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

console.log('\n--- HistoryView: Formatting & Deltas ---');

test('formats positive, negative, and zero deltas with degree unit', () => {
  assert.strictEqual(HistoryView.formatDelta(4.2, 'deg'), '+4.2°');
  assert.strictEqual(HistoryView.formatDelta(-1.8, 'deg'), '-1.8°');
  assert.strictEqual(HistoryView.formatDelta(0.0, 'deg'), '0.0°');
});

test('returns neutral dash for null or undefined deltas (insufficient data)', () => {
  assert.strictEqual(HistoryView.formatDelta(null, 'deg'), '—');
  assert.strictEqual(HistoryView.formatDelta(undefined, 'deg'), '—');
  assert.strictEqual(HistoryView.formatDelta(NaN, 'deg'), '—');
});

test('provides valid badge metadata for all comparison statuses', () => {
  const comp = HistoryView.comparabilityBadge('COMPARABLE');
  assert.strictEqual(comp.label, 'COMPARABLE');
  assert.strictEqual(comp.color, '#10b981');

  const incomp = HistoryView.comparabilityBadge('INCOMPARABLE');
  assert.strictEqual(incomp.label, 'INCOMPARABLE');
  assert.strictEqual(incomp.color, '#f59e0b');

  const unavail = HistoryView.comparabilityBadge('UNAVAILABLE');
  assert.strictEqual(unavail.label, 'UNAVAILABLE');
  assert.strictEqual(unavail.color, '#94a3b8');
});

console.log('\n--- HistoryView: Chart.js Configuration Builders ---');

test('builds trend chart config with target boundaries and data points', () => {
  const trendData = {
    rule_id: 'front_knee_flexion__STRIDE',
    display_name: 'Front Knee Flexion',
    unit: 'deg',
    expected_range: [110.0, 178.0],
    data_points: [
      { analysed_at: '2026-11-01T10:00:00Z', measured_value: 138.5, shot_display: 'Cover Drive' },
      { analysed_at: '2026-11-02T10:00:00Z', measured_value: 142.0, shot_display: 'Cover Drive' },
    ],
  };

  const config = HistoryView.buildTrendChartConfig(trendData);
  assert.strictEqual(config.isEmpty, undefined);
  assert.strictEqual(config.type, 'line');
  assert.strictEqual(config.data.labels.length, 2);
  // Main data dataset + Target Min + Target Max = 3 datasets
  assert.strictEqual(config.data.datasets.length, 3);
  assert.deepStrictEqual(config.data.datasets[0].data, [138.5, 142.0]);
  // Verifies concise dates and session numbers retaining chronological sequence
  assert.strictEqual(config.data.labels[0], '#1 • Nov 1');
  assert.strictEqual(config.data.labels[1], '#2 • Nov 2');
});

test('handles empty trend data points safely with isEmpty descriptor', () => {
  const resNull = HistoryView.buildTrendChartConfig(null);
  assert.strictEqual(resNull.isEmpty, true);

  const resEmpty = HistoryView.buildTrendChartConfig({ data_points: [] });
  assert.strictEqual(resEmpty.isEmpty, true);
});

test('detects metrics with no valid measurements and returns clean empty state', () => {
  const emptyTrendData = {
    rule_id: 'balance_offset__SHOT_EXECUTION',
    display_name: 'Balance Offset',
    unit: 'cm',
    expected_range: [-5.0, 5.0],
    data_points: [
      { analysed_at: '2026-11-01T10:00:00Z', measured_value: null, shot_display: 'Cover Drive' },
      { analysed_at: '2026-11-02T10:00:00Z', measured_value: null, shot_display: 'Pull Shot' },
    ],
  };

  const config = HistoryView.buildTrendChartConfig(emptyTrendData);
  // Must return isEmpty: true descriptor instead of drawing target boundary lines alone
  assert.strictEqual(config.isEmpty, true);
  assert.strictEqual(config.display_name, 'Balance Offset');
  assert.ok(config.message.includes('No valid historical measurements'));
  assert.strictEqual(config.datasets, undefined);
});

test('formats short dates concisely', () => {
  assert.strictEqual(HistoryView.formatShortDate('2026-11-03T14:00:00Z'), 'Nov 3');
  assert.strictEqual(HistoryView.formatShortDate('2026-01-15T09:30:00Z'), 'Jan 15');
  assert.strictEqual(HistoryView.formatShortDate(''), '');
  assert.strictEqual(HistoryView.formatShortDate(null), '');
});

test('builds shot distribution doughnut configuration', () => {
  const dist = { 'Cover Drive': 5, 'Pull Shot': 3, 'Straight Drive': 2 };
  const config = HistoryView.buildShotDistributionConfig(dist);
  assert.strictEqual(config.type, 'doughnut');
  assert.strictEqual(config.data.labels.length, 3);
  assert.deepStrictEqual(config.data.datasets[0].data, [5, 3, 2]);
});

console.log(`\n========================================`);
console.log(`HistoryView Unit Tests: ${passCount} PASSED, ${failCount} FAILED`);
console.log(`========================================\n`);

if (failCount > 0) {
  process.exit(1);
}

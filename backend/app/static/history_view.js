/**
 * CricLens — History View & Charting Model Helpers
 * 
 * Provides pure formatting, comparability classification, and Chart.js configuration
 * builders for historical performance tracking and session comparison.
 */

(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.CricLensHistoryView = factory();
  }
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const MANDATORY_COACHING_DISCLAIMER =
    "Measurements are 2D image-plane estimates from one camera. Reference ranges " +
    "are unvalidated placeholders and carry no formal coaching endorsement. " +
    "Delta values represent geometric differences, not validated technique improvement.";

  /**
   * Formats ISO timestamp to readable date/time string.
   */
  function formatSessionDate(isoStr) {
    if (!isoStr) return '—';
    try {
      const d = new Date(isoStr);
      if (isNaN(d.getTime())) return isoStr;
      return d.toLocaleDateString(undefined, {
        month: 'short',
        day: 'numeric',
        year: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
      });
    } catch (e) {
      return isoStr;
    }
  }

  /**
   * Returns metadata for comparison status badges.
   */
  function comparabilityBadge(status) {
    switch (status) {
      case 'COMPARABLE':
        return {
          label: 'COMPARABLE',
          color: '#10b981',
          bg: 'rgba(16, 185, 129, 0.15)',
          border: 'rgba(16, 185, 129, 0.3)',
        };
      case 'INCOMPARABLE':
        return {
          label: 'INCOMPARABLE',
          color: '#f59e0b',
          bg: 'rgba(245, 158, 11, 0.15)',
          border: 'rgba(245, 158, 11, 0.3)',
        };
      case 'UNAVAILABLE':
      default:
        return {
          label: 'UNAVAILABLE',
          color: '#94a3b8',
          bg: 'rgba(148, 163, 184, 0.12)',
          border: 'rgba(148, 163, 184, 0.25)',
        };
    }
  }

  /**
   * Formats raw numerical delta with directional sign and unit.
   * If delta is null or status is not comparable, returns a neutral dash "—".
   */
  function formatDelta(delta, unit) {
    if (delta === null || delta === undefined || isNaN(delta)) {
      return '—';
    }
    const u = (unit && unit.toLowerCase() === 'deg') ? '°' : (unit ? ` ${unit}` : '');
    const num = Number(delta);
    if (num > 0) return `+${num.toFixed(1)}${u}`;
    if (num < 0) return `${num.toFixed(1)}${u}`;
    return `0.0${u}`;
  }

  /**
   * Formats short date (e.g. "Nov 3") for clean chart labels.
   */
  function formatShortDate(isoStr) {
    if (!isoStr) return '';
    try {
      const d = new Date(isoStr);
      if (isNaN(d.getTime())) return '';
      const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
      return `${months[d.getMonth()]} ${d.getDate()}`;
    } catch (e) {
      return '';
    }
  }

  /**
   * Builds an offline Chart.js line-chart configuration for a specific technique rule.
   * If no valid historical measurements exist, returns an empty-state descriptor instead of
   * drawing empty target lines. Never fabricates or substitutes measurements.
   */
  function buildTrendChartConfig(trendsData) {
    if (!trendsData || !trendsData.data_points || trendsData.data_points.length === 0) {
      return {
        isEmpty: true,
        rule_id: trendsData ? trendsData.rule_id : null,
        display_name: trendsData ? trendsData.display_name : 'Selected Metric',
        message: 'No historical sessions recorded for this metric.',
      };
    }

    // Check if any valid numerical measurement exists across all sessions
    const hasValidMeasurement = trendsData.data_points.some(
      dp => dp.measured_value !== null && dp.measured_value !== undefined && !isNaN(dp.measured_value)
    );

    if (!hasValidMeasurement) {
      return {
        isEmpty: true,
        rule_id: trendsData.rule_id,
        display_name: trendsData.display_name || trendsData.rule_id,
        message: `No valid historical measurements recorded for ${trendsData.display_name || trendsData.rule_id}.`,
      };
    }

    // Improve repeated date labels using concise dates and session numbers in chronological order
    const labels = trendsData.data_points.map((dp, idx) => {
      const dtStr = formatShortDate(dp.analysed_at);
      const sessionNum = `#${idx + 1}`;
      return dtStr ? `${sessionNum} • ${dtStr}` : sessionNum;
    });

    const values = trendsData.data_points.map(dp => dp.measured_value);
    const u = (trendsData.unit && trendsData.unit.toLowerCase() === 'deg') ? '°' : (trendsData.unit ? ` ${trendsData.unit}` : '');

    const datasets = [
      {
        label: `${trendsData.display_name} (${u || 'Units'})`,
        data: values,
        borderColor: '#10b981',
        backgroundColor: 'rgba(16, 185, 129, 0.12)',
        pointBackgroundColor: '#10b981',
        pointBorderColor: '#ffffff',
        pointHoverRadius: 6,
        borderWidth: 2.5,
        fill: true,
        tension: 0.25,
        spanGaps: true,
      },
    ];

    // If expected target range is available, draw target boundaries
    if (trendsData.expected_range && trendsData.expected_range.length === 2) {
      const [minVal, maxVal] = trendsData.expected_range;
      if (minVal !== null && minVal !== undefined) {
        datasets.push({
          label: `Target Min (${minVal}${u})`,
          data: labels.map(() => minVal),
          borderColor: 'rgba(56, 189, 248, 0.45)',
          borderDash: [5, 5],
          pointRadius: 0,
          borderWidth: 1.5,
          fill: false,
        });
      }
      if (maxVal !== null && maxVal !== undefined) {
        datasets.push({
          label: `Target Max (${maxVal}${u})`,
          data: labels.map(() => maxVal),
          borderColor: 'rgba(56, 189, 248, 0.45)',
          borderDash: [5, 5],
          pointRadius: 0,
          borderWidth: 1.5,
          fill: false,
        });
      }
    }

    return {
      type: 'line',
      data: { labels, datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: {
          intersect: false,
          mode: 'index',
        },
        plugins: {
          legend: {
            display: true,
            labels: {
              color: '#94a3b8',
              font: { size: 11, family: 'Inter, sans-serif' },
              boxWidth: 12,
            },
          },
          tooltip: {
            backgroundColor: 'rgba(15, 23, 42, 0.9)',
            titleColor: '#f8fafc',
            bodyColor: '#cbd5e1',
            borderColor: 'rgba(255, 255, 255, 0.1)',
            borderWidth: 1,
            callbacks: {
              title: function (items) {
                if (!items || items.length === 0) return '';
                const idx = items[0].dataIndex;
                const dp = trendsData.data_points[idx];
                if (!dp) return items[0].label;
                const fullDate = formatSessionDate(dp.analysed_at);
                const shot = dp.shot_display || 'Shot';
                return `Session #${idx + 1} (${shot}) — ${fullDate}`;
              },
              label: function (context) {
                const val = context.parsed.y;
                return val !== null && val !== undefined
                  ? `${context.dataset.label}: ${val.toFixed(1)}${u}`
                  : 'Insufficient Data';
              },
            },
          },
        },
        scales: {
          x: {
            grid: { color: 'rgba(255, 255, 255, 0.05)' },
            ticks: { color: '#64748b', font: { size: 10 } },
          },
          y: {
            grid: { color: 'rgba(255, 255, 255, 0.05)' },
            ticks: { color: '#64748b', font: { size: 10 } },
          },
        },
      },
    };
  }

  /**
   * Builds an offline Chart.js doughnut chart configuration for shot distribution.
   */
  function buildShotDistributionConfig(shotDistMap) {
    if (!shotDistMap || Object.keys(shotDistMap).length === 0) {
      return null;
    }

    const labels = Object.keys(shotDistMap);
    const data = labels.map(k => shotDistMap[k]);

    const palette = [
      '#10b981', // Emerald
      '#38bdf8', // Sky Blue
      '#f59e0b', // Amber
      '#a855f7', // Purple
      '#ec4899', // Pink
      '#06b6d4', // Cyan
      '#64748b', // Slate
    ];

    return {
      type: 'doughnut',
      data: {
        labels,
        datasets: [
          {
            data,
            backgroundColor: palette.slice(0, labels.length),
            borderColor: '#0f172a',
            borderWidth: 2,
            hoverOffset: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            position: 'right',
            labels: {
              color: '#94a3b8',
              font: { size: 11, family: 'Inter, sans-serif' },
              boxWidth: 12,
            },
          },
        },
        cutout: '65%',
      },
    };
  }

  return {
    MANDATORY_COACHING_DISCLAIMER,
    formatSessionDate,
    formatShortDate,
    comparabilityBadge,
    formatDelta,
    buildTrendChartConfig,
    buildShotDistributionConfig,
  };
});

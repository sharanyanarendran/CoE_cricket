/**
 * CricLens — Interactive Video Player with Live Pose & Kinematic Canvas Overlay
 * 
 * Supports:
 * - Direct HTTP byte-range video streaming (primary source: source.mp4)
 * - Real-time canvas overlay rendering driven by requestAnimationFrame
 * - Letterbox-aware coordinate projection (object-fit: contain)
 * - Binary search timestamp matching for FPS-independent sync
 * - Strict keypoint & bone filtering (conf >= 0.3, strictly no phantom bones)
 * - 5-phase dynamic highlighting & timeline scrub visualization
 * - Floating joint angle badges (Knee flexion, Elbow angle, Trunk lean)
 * - Full controls: Play/Pause, Frame stepping (±33ms), Scrubber, Toggles, Fallback MP4 toggle
 * - CommonJS / Browser UMD export for headless Node testing & browser mounting
 */

(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.PosePlayer = factory();
  }
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  // COCO-17 Skeletal Connections (same 16 edges as backend visualisation.py)
  const EDGES = [
    ['left_shoulder', 'right_shoulder'],
    ['left_shoulder', 'left_elbow'],
    ['left_elbow', 'left_wrist'],
    ['right_shoulder', 'right_elbow'],
    ['right_elbow', 'right_wrist'],
    ['left_shoulder', 'left_hip'],
    ['right_shoulder', 'right_hip'],
    ['left_hip', 'right_hip'],
    ['left_hip', 'left_knee'],
    ['left_knee', 'left_ankle'],
    ['right_hip', 'right_knee'],
    ['right_knee', 'right_ankle'],
    ['nose', 'left_eye'],
    ['nose', 'right_eye'],
    ['left_eye', 'left_ear'],
    ['right_eye', 'right_ear'],
  ];

  // Dynamic batting phase colors matching pipeline
  const PHASE_COLORS = {
    STANCE: '#c8c8c8',
    BACKLIFT: '#ffc850',
    STRIDE: '#50dcff',
    SHOT_EXECUTION: '#50ff78',
    FOLLOW_THROUGH: '#ff78dc',
  };

  const CONF_MIN = 0.3;

  // =========================================================================
  // GHOST OVERLAY — Deviation colour scale (deviation in degrees)
  // GREEN  : within ±8°   of the benchmark ideal  (good)
  // AMBER  : 8–20°        deviation                (borderline)
  // CRIMSON: >20°         deviation                (needs attention)
  // =========================================================================
  const GHOST_DEVIATION_THRESHOLDS = { good: 8, warn: 20 };
  const GHOST_COLOURS = {
    good:    'rgba(16,  185, 129, 0.55)',   // emerald
    warn:    'rgba(245, 158,  11, 0.55)',   // amber
    bad:     'rgba(244,  63,  94, 0.55)',   // crimson
    ghost:   'rgba(255, 255, 255, 0.18)',   // faint white ghost skeleton
    ghostKp: 'rgba(255, 255, 255, 0.30)',
  };

  // Map from COCO-17 joint names to benchmark profile joint keys
  // (best 2D proxy for each biomechanical angle)
  const GHOST_JOINT_DEVIATION_MAP = {
    left_knee:    'front_knee',   // right-handed batter
    right_knee:   'back_knee',
    left_elbow:   'front_elbow',
    left_shoulder:'trunk_lean',
    right_wrist:  'wrist_angle',
  };

  // =========================================================================
  // 1. PURE ALGORITHMIC FUNCTIONS (Isolated, Deterministic, Headless Testable)
  // =========================================================================

  // =========================================================================
  // 1b. GHOST OVERLAY — DTW & Interpolation Utilities
  // =========================================================================

  /**
   * Returns the ghost deviation colour for a given angle deviation (degrees).
   * @param {number|null} deviationDeg
   * @returns {string} CSS colour
   */
  function ghostDeviationColor(deviationDeg) {
    if (deviationDeg === null || isNaN(deviationDeg)) return GHOST_COLOURS.ghost;
    const abs = Math.abs(deviationDeg);
    if (abs <= GHOST_DEVIATION_THRESHOLDS.good) return GHOST_COLOURS.good;
    if (abs <= GHOST_DEVIATION_THRESHOLDS.warn) return GHOST_COLOURS.warn;
    return GHOST_COLOURS.bad;
  }

  /**
   * Returns the benchmark angle for a joint in the current phase, with linear
   * interpolation across phase progress.
   *
   * @param {string} jointKey - e.g. 'front_knee'
   * @param {string} phaseName - e.g. 'STRIDE'
   * @param {string} nextPhaseName - e.g. 'SHOT_EXECUTION' (or null)
   * @param {number} phaseProgress - 0..1 progress through current phase
   * @param {Object} shotProfile - the profile entry from canonical_kinematic_profiles.json
   * @returns {number|null}
   */
  function getBenchmarkAngle(jointKey, phaseName, nextPhaseName, phaseProgress, shotProfile) {
    if (!shotProfile || !shotProfile.phases) return null;
    const cur = (shotProfile.phases[phaseName] || {})[jointKey];
    if (cur === undefined || cur === null) return null;
    if (!nextPhaseName || phaseProgress <= 0) return cur;
    const nxt = (shotProfile.phases[nextPhaseName] || {})[jointKey];
    if (nxt === undefined || nxt === null) return cur;
    return cur + (nxt - cur) * phaseProgress;
  }

  /**
   * Computes phase progress (0..1) for the current timestamp within the active phase.
   * @param {Object} phase - { start_timestamp_ms, end_timestamp_ms }
   * @param {number} currentMs
   * @returns {number} 0..1
   */
  function phaseProgress(phase, currentMs) {
    if (!phase) return 0;
    const dur = phase.end_timestamp_ms - phase.start_timestamp_ms;
    if (dur <= 0) return 0;
    return Math.min(1, Math.max(0, (currentMs - phase.start_timestamp_ms) / dur));
  }

  /**
   * Given the current biomechanical frame features and a shot benchmark profile,
   * compute per-joint deviations (degrees) from the canonical benchmark.
   *
   * @param {Object} feats - per-frame biomechanical features from pffMap
   * @param {string} phaseName
   * @param {string|null} nextPhaseName
   * @param {number} progress
   * @param {Object} shotProfile
   * @param {string} handedness - 'RIGHT' | 'LEFT'
   * @returns {Object} { jointName: deviationDeg|null, ... } for displayable joints
   */
  function computeGhostDeviations(feats, phaseName, nextPhaseName, progress, shotProfile, handedness) {
    if (!feats || !shotProfile) return {};
    const result = {};
    // Map feature keys to benchmark keys (right-handed defaults, mirrored for left)
    const front = handedness === 'LEFT' ? 'right' : 'left';
    const back  = handedness === 'LEFT' ? 'left'  : 'right';
    const mapping = [
      { feat: `${front}_knee_flexion`, benchKey: 'front_knee', joint: `${front}_knee` },
      { feat: `${back}_knee_flexion`,  benchKey: 'back_knee',  joint: `${back}_knee` },
      { feat: `${front}_elbow_angle`,  benchKey: 'front_elbow', joint: `${front}_elbow` },
      { feat: 'trunk_inclination',     benchKey: 'trunk_lean',  joint: `${front}_shoulder` },
    ];
    mapping.forEach(function(m) {
      const measured = feats[m.feat];
      const ideal = getBenchmarkAngle(m.benchKey, phaseName, nextPhaseName, progress, shotProfile);
      if (measured !== undefined && measured !== null && ideal !== null) {
        result[m.joint] = measured - ideal;   // positive = more than ideal, negative = less
      } else {
        result[m.joint] = null;
      }
    });
    return result;
  }

  /**
   * Binary search to find the nearest pose frame to the video's current time.
   * Handles arbitrary frame rates between video and pose estimation.
   *
   * @param {Array<Object>} frames - Array of pose frames sorted by timestamp_ms
   * @param {number} currentMs - Current video playback position in milliseconds
   * @param {number} [fps=30] - Effective pose FPS
   * @returns {Object|null} Nearest pose frame within tolerance window, or null
   */
  function findNearestPoseFrame(frames, currentMs, fps) {
    if (!frames || frames.length === 0 || typeof currentMs !== 'number' || isNaN(currentMs)) {
      return null;
    }
    const poseFps = (typeof fps === 'number' && fps > 0) ? fps : 30;
    const toleranceMs = 1.5 * (1000 / poseFps);

    let low = 0;
    let high = frames.length - 1;

    while (low <= high) {
      const mid = (low + high) >> 1;
      const t = frames[mid].timestamp_ms;
      if (t === currentMs) {
        return frames[mid];
      }
      if (t < currentMs) {
        low = mid + 1;
      } else {
        high = mid - 1;
      }
    }

    // Inspect candidate neighbors: high and low
    let best = null;
    let bestDiff = Infinity;

    if (high >= 0 && high < frames.length) {
      const diff = Math.abs(frames[high].timestamp_ms - currentMs);
      if (diff < bestDiff) {
        bestDiff = diff;
        best = frames[high];
      }
    }

    if (low >= 0 && low < frames.length) {
      const diff = Math.abs(frames[low].timestamp_ms - currentMs);
      if (diff < bestDiff) {
        bestDiff = diff;
        best = frames[low];
      }
    }

    if (best && bestDiff <= toleranceMs) {
      return best;
    }
    return null;
  }

  /**
   * Computes letterbox / pillarbox scaling parameters for `object-fit: contain`.
   * Maps intrinsic video pixels into CSS canvas display space.
   */
  function calculateLetterbox(videoWidth, videoHeight, displayWidth, displayHeight) {
    if (!videoWidth || !videoHeight || !displayWidth || !displayHeight) {
      return { scale: 1, renderWidth: displayWidth || 0, renderHeight: displayHeight || 0, offsetX: 0, offsetY: 0 };
    }
    const scale = Math.min(displayWidth / videoWidth, displayHeight / videoHeight);
    const renderWidth = videoWidth * scale;
    const renderHeight = videoHeight * scale;
    let offsetX = (displayWidth - renderWidth) / 2;
    let offsetY = (displayHeight - renderHeight) / 2;
    if (Math.abs(offsetX) < 1e-5) offsetX = 0;
    if (Math.abs(offsetY) < 1e-5) offsetY = 0;
    return { scale, renderWidth, renderHeight, offsetX, offsetY };
  }

  /**
   * Projects a normalized [0, 1] keypoint coordinate onto the letterboxed canvas display coordinates.
   */
  function projectKeypoint(xNorm, yNorm, letterbox) {
    if (!letterbox) return { x: 0, y: 0 };
    return {
      x: letterbox.offsetX + (xNorm * letterbox.renderWidth),
      y: letterbox.offsetY + (yNorm * letterbox.renderHeight),
    };
  }

  /**
   * Finds the currently active batting phase at the given playback timestamp.
   */
  function getActivePhase(phases, currentMs) {
    if (!phases || !Array.isArray(phases)) return null;
    for (let i = 0; i < phases.length; i++) {
      const p = phases[i];
      if (p.phase_valid !== false) {
        if (currentMs >= p.start_timestamp_ms && currentMs <= p.end_timestamp_ms) {
          return p;
        }
      }
    }
    return null;
  }

  /**
   * Filters skeletal edges to strictly include only those where BOTH joints
   * meet the confidence threshold and are not occluded.
   *
   * @param {Object} keypointMap - Map of keypoint_name -> { x_norm, y_norm, confidence, occluded }
   * @param {number} [minConf=0.3] - Minimum confidence required for both endpoints
   * @returns {Array<Array<string>>} List of valid [jointA, jointB] pairs
   */
  function getDisplayableEdges(keypointMap, minConf = CONF_MIN) {
    if (!keypointMap) return [];
    const valid = [];
    for (let i = 0; i < EDGES.length; i++) {
      const [a, b] = EDGES[i];
      const kpA = keypointMap[a];
      const kpB = keypointMap[b];
      if (kpA && kpB) {
        const confA = kpA.confidence !== undefined ? kpA.confidence : 1.0;
        const confB = kpB.confidence !== undefined ? kpB.confidence : 1.0;
        const occA = !!kpA.occluded;
        const occB = !!kpB.occluded;

        if (confA >= minConf && confB >= minConf && !occA && !occB) {
          valid.push([a, b]);
        }
      }
    }
    return valid;
  }

  /**
   * Extracts displayable joint angle labels from biomechanics per-frame features.
   */
  function extractAngleLabels(features, handedness = 'RIGHT') {
    if (!features) return [];
    const handed = handedness === 'LEFT' ? 'LEFT' : 'RIGHT';
    const front = handed === 'LEFT' ? 'right' : 'left';
    const back = handed === 'LEFT' ? 'left' : 'right';

    const labels = [];
    const angleDefs = [
      { key: 'front_knee_flexion', joint: `${front}_knee`, label: 'Front Knee' },
      { key: 'back_knee_flexion', joint: `${back}_knee`, label: 'Back Knee' },
      { key: 'front_elbow_angle', joint: `${front}_elbow`, label: 'Front Elbow' },
      { key: 'back_elbow_angle', joint: `${back}_elbow`, label: 'Back Elbow' },
    ];

    for (let i = 0; i < angleDefs.length; i++) {
      const def = angleDefs[i];
      const val = features[def.key];
      if (typeof val === 'number' && !isNaN(val)) {
        labels.push({
          key: def.key,
          joint: def.joint,
          name: def.label,
          value: val,
          formatted: `${Math.round(val)}°`,
        });
      }
    }

    if (typeof features.trunk_inclination === 'number' && !isNaN(features.trunk_inclination)) {
      labels.push({
        key: 'trunk_inclination',
        joint: `${front}_shoulder`,
        name: 'Trunk Lean',
        value: features.trunk_inclination,
        formatted: `${Math.round(features.trunk_inclination)}°`,
      });
    }

    return labels;
  }

  /**
   * Formats milliseconds into mm:ss.ms string.
   */
  function formatTimestamp(ms) {
    if (typeof ms !== 'number' || isNaN(ms) || ms < 0) return '00:00.00';
    const totalSeconds = ms / 1000;
    const mins = Math.floor(totalSeconds / 60);
    const secs = Math.floor(totalSeconds % 60);
    const hundredths = Math.floor((totalSeconds % 1) * 100);
    const mStr = String(mins).padStart(2, '0');
    const sStr = String(secs).padStart(2, '0');
    const hStr = String(hundredths).padStart(2, '0');
    return `${mStr}:${sStr}.${hStr}`;
  }

  // =========================================================================
  // 2. INTERACTIVE POSE PLAYER COMPONENT (DOM & HTML5 Canvas)
  // =========================================================================

  class PosePlayer {
    /**
     * @param {Object} options
     * @param {HTMLElement} options.container - Container DOM element
     * @param {string} options.videoUrl - Primary video streaming endpoint (GET /api/v1/analysis/{id}/video)
     * @param {string} [options.overlayUrl] - Fallback pre-rendered overlay (GET /api/v1/analysis/{id}/overlay)
     * @param {Object} options.poseResult - Pose result with frames and fps
     * @param {Array<Object>} [options.phases] - 5-phase segmentation list
     * @param {Object} [options.biomechanics] - Biomechanical metrics and per_frame_features
     * @param {Object} [options.assessment] - Rule evaluations
     * @param {string} [options.jobId] - Analysis Job ID
     */
    constructor(options) {
      if (!options || !options.container) {
        throw new Error('PosePlayer requires a container DOM element.');
      }
      this.options = options || {};
      this.container = options.container;
      this.videoUrl = options.videoUrl || '';
      this.overlayUrl = options.overlayUrl || '';
      this.poseResult = options.poseResult || { frames: [] };
      this.phases = options.phases || [];
      this.biomechanics = options.biomechanics || {};
      this.assessment = options.assessment || {};
      this.shotResult = options.shotResult || {};
      this.jobId = options.jobId || '';

      // Playback state
      this.isPlaying = false;
      this.isScrubbing = false;
      this.useOverlayFallback = false;
      this.showSkeleton = true;
      this.showAngles = true;
      this.showPhases = true;
      this.fps = this.poseResult.fps || 30;

      // ── Ghost Overlay state ──────────────────────────────────────────────
      this.showGhost = false;           // toggled by user
      this.ghostProfiles = null;        // loaded lazily from /api/v1/benchmarks/kinematic-profiles
      this.ghostShotId = null;          // resolved from assessment/shot_result at mount time

      // Map biomechanics per_frame_features by frame_index and timestamp
      this.pffMap = {};
      const pff = (this.biomechanics && this.biomechanics.per_frame_features) || [];
      for (let i = 0; i < pff.length; i++) {
        const item = pff[i];
        if (item.frame_index !== undefined) {
          this.pffMap[item.frame_index] = item.features;
        }
      }

      this.handedness = (this.biomechanics && this.biomechanics.batsman_handedness) || 'RIGHT';

      this.animId = null;
      this.buildDOM();
      this.bindEvents();
      this.startRenderLoop();
    }

    buildDOM() {
      this.container.innerHTML = `
        <div class="pose-player-card">
          <!-- Top Phase & Status Header -->
          <div class="pose-player-header">
            <div class="pose-phase-badge" id="playerPhaseBadge">
              <span class="phase-indicator-dot" id="playerPhaseDot"></span>
              <span id="playerPhaseText">WAITING FOR PLAYBACK</span>
            </div>
            <div class="pose-player-tags">
              <span class="source-badge" id="playerSourceBadge">● LIVE CANVAS OVERLAY</span>
              <span class="fps-badge">${Math.round(this.fps)} FPS</span>
            </div>
          </div>

          <!-- Video Viewport + Overlaid Canvas -->
          <div class="pose-player-viewport" id="playerViewport">
            <video id="playerVideo" playsinline preload="auto" crossorigin="anonymous">
              <source src="${this.videoUrl}" type="video/mp4">
              Your browser does not support HTML5 video.
            </video>
            <canvas id="playerCanvas" class="pose-player-canvas"></canvas>

            <!-- Big Play Overlay Button (on click / initial) -->
            <button class="viewport-play-btn" id="viewportPlayBtn" aria-label="Play Video">
              <svg width="36" height="36" viewBox="0 0 24 24" fill="currentColor">
                <path d="M8 5v14l11-7z"/>
              </svg>
            </button>
          </div>

          <!-- Multi-Phase Timeline Scrubber -->
          <div class="timeline-container">
            <div class="timeline-phases-track" id="timelinePhasesTrack"></div>
            <input type="range" class="timeline-scrubber" id="playerScrubber" min="0" max="100" value="0" step="0.01" />
          </div>

          <!-- Player Controls Bar -->
          <div class="pose-controls-bar">
            <!-- Left Controls: Play/Pause, Step Back, Step Forward, Time -->
            <div class="controls-left">
              <button class="ctrl-btn main-play-btn" id="btnPlayPause" title="Play / Pause (Space)">
                <span id="playIcon">▶</span>
              </button>
              <button class="ctrl-btn" id="btnStepBack" title="Step Back 1 Frame (Left Arrow)">
                <span>⏮ -1F</span>
              </button>
              <button class="ctrl-btn" id="btnStepForward" title="Step Forward 1 Frame (Right Arrow)">
                <span>+1F ⏭</span>
              </button>
              <span class="time-readout" id="timeReadout">00:00.00 / 00:00.00</span>
            </div>

            <!-- Right Controls: Overlay Toggles & Mode Switch -->
            <div class="controls-right">
              <label class="toggle-pill" title="Toggle Skeleton Lines & Keypoints">
                <input type="checkbox" id="chkSkeleton" checked>
                <span>Skeleton</span>
              </label>
              <label class="toggle-pill" title="Toggle Biomechanical Joint Angles">
                <input type="checkbox" id="chkAngles" checked>
                <span>Angles</span>
              </label>
              <label class="toggle-pill" title="Toggle Active Phase Banner">
                <input type="checkbox" id="chkPhases" checked>
                <span>Phase</span>
              </label>
              <label class="toggle-pill ghost-toggle-pill" title="Ghost Overlay: colour-coded deviation from the ideal benchmark skeleton for this shot type">
                <input type="checkbox" id="chkGhost">
                <span>👻 Ghost</span>
              </label>

              <!-- Fallback to Server MP4 Toggle -->
              <button class="ctrl-btn fallback-btn" id="btnToggleMode" title="Toggle between interactive Canvas overlay and pre-rendered MP4">
                <span id="modeBtnText">Use Overlay MP4</span>
              </button>

              <!-- Download Button -->
              <a class="ctrl-btn download-btn" id="btnDownloadOverlay" href="${this.overlayUrl}" download="criclens_overlay.mp4" title="Download Exported Video">
                <span>⬇ Export</span>
              </a>
            </div>
          </div>
        </div>
      `;

      // Cache DOM references
      this.video = this.container.querySelector('#playerVideo');
      this.canvas = this.container.querySelector('#playerCanvas');
      this.ctx = this.canvas.getContext('2d');
      this.viewport = this.container.querySelector('#playerViewport');
      this.btnPlayPause = this.container.querySelector('#btnPlayPause');
      this.playIcon = this.container.querySelector('#playIcon');
      this.viewportPlayBtn = this.container.querySelector('#viewportPlayBtn');
      this.btnStepBack = this.container.querySelector('#btnStepBack');
      this.btnStepForward = this.container.querySelector('#btnStepForward');
      this.scrubber = this.container.querySelector('#playerScrubber');
      this.timeReadout = this.container.querySelector('#timeReadout');
      this.phaseBadge = this.container.querySelector('#playerPhaseBadge');
      this.phaseText = this.container.querySelector('#playerPhaseText');
      this.phaseDot = this.container.querySelector('#playerPhaseDot');
      this.sourceBadge = this.container.querySelector('#playerSourceBadge');
      this.timelinePhasesTrack = this.container.querySelector('#timelinePhasesTrack');
      this.chkSkeleton = this.container.querySelector('#chkSkeleton');
      this.chkAngles = this.container.querySelector('#chkAngles');
      this.chkPhases = this.container.querySelector('#chkPhases');
      this.chkGhost = this.container.querySelector('#chkGhost');
      this.btnToggleMode = this.container.querySelector('#btnToggleMode');
      this.modeBtnText = this.container.querySelector('#modeBtnText');

      // Resolve ghost shot id from assessment or options
      const shotResult = this.shotResult || (this.options && this.options.shotResult) || {};
      this.ghostShotId = shotResult.shot_id || (this.assessment && this.assessment.shot_id) || null;

      this.injectStyles();
      this.renderTimelinePhases();
    }

    injectStyles() {
      if (document.getElementById('posePlayerStyles')) return;
      const style = document.createElement('style');
      style.id = 'posePlayerStyles';
      style.textContent = `
        .pose-player-card {
          box-sizing: border-box;
          width: 100%;
          max-width: 100%;
          background: rgba(15, 23, 42, 0.75);
          backdrop-filter: blur(16px);
          border: 1px solid rgba(255, 255, 255, 0.1);
          border-radius: 16px;
          padding: 16px;
          margin-bottom: 24px;
          box-shadow: 0 12px 36px rgba(0, 0, 0, 0.45);
          position: relative;
          overflow: hidden;
        }
        .pose-player-header {
          display: flex;
          justify-content: space-between;
          align-items: center;
          margin-bottom: 12px;
          flex-wrap: wrap;
          gap: 8px;
        }
        .pose-phase-badge {
          display: inline-flex;
          align-items: center;
          gap: 8px;
          padding: 5px 12px;
          border-radius: 20px;
          background: rgba(255, 255, 255, 0.05);
          border: 1px solid rgba(255, 255, 255, 0.15);
          font-family: var(--font-mono, monospace);
          font-size: 12px;
          font-weight: 700;
          letter-spacing: 0.5px;
          color: #e2e8f0;
          transition: all 0.25s ease;
          max-width: 100%;
          overflow: hidden;
          text-overflow: ellipsis;
        }
        .phase-indicator-dot {
          width: 8px;
          height: 8px;
          border-radius: 50%;
          background: #94a3b8;
          flex-shrink: 0;
          transition: background 0.25s ease;
        }
        .pose-player-tags {
          display: flex;
          align-items: center;
          gap: 6px;
          flex-wrap: wrap;
        }
        .source-badge {
          font-size: 11px;
          font-weight: 700;
          padding: 3px 8px;
          border-radius: 4px;
          background: rgba(16, 185, 129, 0.15);
          color: #10b981;
          border: 1px solid rgba(16, 185, 129, 0.3);
          white-space: nowrap;
        }
        .fps-badge {
          font-size: 11px;
          font-family: var(--font-mono, monospace);
          padding: 3px 8px;
          border-radius: 4px;
          background: rgba(255, 255, 255, 0.06);
          color: #94a3b8;
          border: 1px solid rgba(255, 255, 255, 0.1);
          white-space: nowrap;
        }
        .pose-player-viewport {
          position: relative;
          width: 100%;
          max-width: 100%;
          background: #000;
          border-radius: 12px;
          overflow: hidden;
          aspect-ratio: 16 / 9;
          max-height: min(65vh, 520px);
          display: flex;
          align-items: center;
          justify-content: center;
          box-shadow: inset 0 0 20px rgba(0, 0, 0, 0.8);
          margin: 0 auto;
        }
        #playerVideo {
          width: 100%;
          height: 100%;
          max-width: 100%;
          max-height: 100%;
          object-fit: contain;
          display: block;
        }
        .pose-player-canvas {
          position: absolute;
          top: 0;
          left: 0;
          width: 100%;
          height: 100%;
          pointer-events: none;
        }
        .viewport-play-btn {
          position: absolute;
          width: 58px;
          height: 58px;
          border-radius: 50%;
          background: rgba(16, 185, 129, 0.85);
          color: #ffffff;
          border: none;
          cursor: pointer;
          display: flex;
          align-items: center;
          justify-content: center;
          backdrop-filter: blur(8px);
          transition: all 0.2s ease;
          box-shadow: 0 0 24px rgba(16, 185, 129, 0.5);
          z-index: 10;
        }
        .viewport-play-btn:hover {
          transform: scale(1.08);
          background: #10b981;
        }
        .viewport-play-btn.hidden {
          display: none;
        }
        .timeline-container {
          position: relative;
          margin-top: 14px;
          margin-bottom: 12px;
          height: 24px;
          width: 100%;
          box-sizing: border-box;
        }
        .timeline-phases-track {
          position: absolute;
          top: 8px;
          left: 0;
          width: 100%;
          height: 8px;
          border-radius: 4px;
          background: rgba(255, 255, 255, 0.08);
          overflow: hidden;
          pointer-events: none;
        }
        .phase-track-segment {
          position: absolute;
          top: 0;
          height: 100%;
          opacity: 0.75;
          transition: opacity 0.2s ease;
        }
        .timeline-scrubber {
          position: absolute;
          top: 0;
          left: 0;
          width: 100%;
          height: 24px;
          -webkit-appearance: none;
          background: transparent;
          cursor: pointer;
          margin: 0;
          z-index: 5;
        }
        .timeline-scrubber:focus {
          outline: none;
        }
        .timeline-scrubber::-webkit-slider-thumb {
          -webkit-appearance: none;
          width: 16px;
          height: 16px;
          border-radius: 50%;
          background: #ffffff;
          border: 2px solid #10b981;
          box-shadow: 0 0 8px rgba(16, 185, 129, 0.6);
          cursor: pointer;
          margin-top: -4px;
          transition: transform 0.15s ease;
        }
        .timeline-scrubber::-webkit-slider-thumb:hover {
          transform: scale(1.2);
        }
        .timeline-scrubber::-moz-range-thumb {
          width: 16px;
          height: 16px;
          border-radius: 50%;
          background: #ffffff;
          border: 2px solid #10b981;
          box-shadow: 0 0 8px rgba(16, 185, 129, 0.6);
          cursor: pointer;
        }
        .pose-controls-bar {
          display: flex;
          justify-content: space-between;
          align-items: center;
          gap: 10px;
          flex-wrap: wrap;
          padding-top: 6px;
          width: 100%;
          box-sizing: border-box;
        }
        .controls-left, .controls-right {
          display: flex;
          align-items: center;
          gap: 6px;
          flex-wrap: wrap;
        }
        .ctrl-btn {
          background: rgba(255, 255, 255, 0.06);
          border: 1px solid rgba(255, 255, 255, 0.15);
          color: #e2e8f0;
          padding: 6px 10px;
          border-radius: 8px;
          font-size: 11px;
          font-weight: 600;
          cursor: pointer;
          display: inline-flex;
          align-items: center;
          gap: 5px;
          transition: all 0.2s ease;
          text-decoration: none;
          white-space: nowrap;
          box-sizing: border-box;
        }
        .ctrl-btn:hover {
          background: rgba(255, 255, 255, 0.12);
          border-color: rgba(255, 255, 255, 0.3);
          color: #ffffff;
        }
        .main-play-btn {
          background: #10b981;
          border-color: #10b981;
          color: #ffffff;
          width: 34px;
          height: 30px;
          justify-content: center;
          padding: 0;
          font-size: 13px;
        }
        .main-play-btn:hover {
          background: #059669;
          border-color: #059669;
        }
        .time-readout {
          font-family: var(--font-mono, monospace);
          font-size: 11px;
          color: #94a3b8;
          padding: 0 4px;
          white-space: nowrap;
        }
        .toggle-pill {
          display: inline-flex;
          align-items: center;
          gap: 5px;
          font-size: 11px;
          font-weight: 600;
          color: #cbd5e1;
          background: rgba(255, 255, 255, 0.04);
          border: 1px solid rgba(255, 255, 255, 0.1);
          padding: 5px 8px;
          border-radius: 6px;
          cursor: pointer;
          user-select: none;
          white-space: nowrap;
          box-sizing: border-box;
        }
        .toggle-pill input[type="checkbox"] {
          accent-color: #10b981;
          cursor: pointer;
          margin: 0;
        }
        .fallback-btn {
          font-size: 11px;
          border-color: rgba(56, 189, 248, 0.3);
          color: #38bdf8;
          background: rgba(56, 189, 248, 0.08);
        }
        .download-btn {
          font-size: 11px;
          border-color: rgba(16, 185, 129, 0.3);
          color: #34d399;
          background: rgba(16, 185, 129, 0.08);
        }

        /* Mobile Responsive Breakpoints */
        @media (max-width: 640px) {
          .pose-player-card {
            padding: 12px;
            border-radius: 12px;
            margin-bottom: 16px;
          }
          .pose-player-viewport {
            max-height: 48vh;
            border-radius: 8px;
          }
          .pose-player-header {
            flex-direction: column;
            align-items: flex-start;
            gap: 6px;
          }
          .pose-phase-badge {
            font-size: 11px;
            padding: 4px 10px;
          }
          .pose-controls-bar {
            flex-direction: column;
            align-items: stretch;
            gap: 8px;
          }
          .controls-left {
            justify-content: space-between;
            width: 100%;
          }
          .controls-right {
            display: flex;
            flex-wrap: wrap;
            gap: 5px;
            width: 100%;
          }
          .toggle-pill {
            font-size: 10px;
            padding: 4px 7px;
            flex: 1 1 auto;
            justify-content: center;
          }
          .fallback-btn, .download-btn {
            font-size: 10px;
            padding: 4px 7px;
            flex: 1 1 auto;
            justify-content: center;
          }
          .time-readout {
            font-size: 10px;
          }
          .viewport-play-btn {
            width: 48px;
            height: 48px;
          }
        }
      `;
      document.head.appendChild(style);
    }

    renderTimelinePhases() {
      if (!this.timelinePhasesTrack || !this.phases || this.phases.length === 0) return;
      this.timelinePhasesTrack.innerHTML = '';

      // Find overall video start and end
      let maxTime = 0;
      for (let i = 0; i < this.phases.length; i++) {
        if (this.phases[i].end_timestamp_ms > maxTime) {
          maxTime = this.phases[i].end_timestamp_ms;
        }
      }
      if (maxTime <= 0) return;

      for (let i = 0; i < this.phases.length; i++) {
        const p = this.phases[i];
        if (!p.phase_valid) continue;
        const leftPct = (p.start_timestamp_ms / maxTime) * 100;
        const widthPct = ((p.end_timestamp_ms - p.start_timestamp_ms) / maxTime) * 100;
        const col = PHASE_COLORS[p.phase_name] || '#94a3b8';

        const seg = document.createElement('div');
        seg.className = 'phase-track-segment';
        seg.style.left = `${leftPct.toFixed(2)}%`;
        seg.style.width = `${Math.max(widthPct, 1).toFixed(2)}%`;
        seg.style.backgroundColor = col;
        seg.title = `${p.phase_name}: ${Math.round(p.start_timestamp_ms)}ms - ${Math.round(p.end_timestamp_ms)}ms`;
        this.timelinePhasesTrack.appendChild(seg);
      }
    }

    bindEvents() {
      // Toggle play on video or big play button
      const togglePlay = () => {
        if (this.video.paused || this.video.ended) {
          this.video.play().catch(e => console.warn('Autoplay prevented:', e));
        } else {
          this.video.pause();
        }
      };

      this.viewportPlayBtn.addEventListener('click', togglePlay);
      this.btnPlayPause.addEventListener('click', togglePlay);
      this.video.addEventListener('click', togglePlay);

      // Video state updates
      this.video.addEventListener('play', () => {
        this.isPlaying = true;
        this.playIcon.textContent = '⏸';
        this.viewportPlayBtn.classList.add('hidden');
      });

      this.video.addEventListener('pause', () => {
        this.isPlaying = false;
        this.playIcon.textContent = '▶';
        this.viewportPlayBtn.classList.remove('hidden');
        this.renderCanvasFrame();
      });

      this.video.addEventListener('timeupdate', () => {
        if (!this.isScrubbing && this.video.duration) {
          const pct = (this.video.currentTime / this.video.duration) * 100;
          this.scrubber.value = pct;
        }
        this.updateTimeDisplay();
        this.renderCanvasFrame();
      });

      const updateViewportAspect = () => {
        if (this.video && this.video.videoWidth && this.video.videoHeight) {
          this.viewport.style.aspectRatio = `${this.video.videoWidth} / ${this.video.videoHeight}`;
          this.syncCanvasDimensions();
          this.renderCanvasFrame();
        }
      };

      this.video.addEventListener('loadedmetadata', () => {
        updateViewportAspect();
        this.updateTimeDisplay();
        this.syncCanvasDimensions();
        this.renderCanvasFrame();
      });

      if (this.video.readyState >= 1) {
        updateViewportAspect();
      }

      window.addEventListener('resize', () => {
        this.syncCanvasDimensions();
        this.renderCanvasFrame();
      });

      // Frame stepping (±33ms ~ 1 frame at 30fps)
      const stepTime = (deltaSec) => {
        this.video.pause();
        this.video.currentTime = Math.max(0, Math.min(this.video.duration || 10, this.video.currentTime + deltaSec));
        this.renderCanvasFrame();
      };

      this.btnStepBack.addEventListener('click', () => stepTime(-0.033));
      this.btnStepForward.addEventListener('click', () => stepTime(0.033));

      // Scrubber interaction
      this.scrubber.addEventListener('input', () => {
        this.isScrubbing = true;
        if (this.video.duration) {
          const targetSec = (this.scrubber.value / 100) * this.video.duration;
          this.video.currentTime = targetSec;
          this.renderCanvasFrame();
        }
      });

      this.scrubber.addEventListener('change', () => {
        this.isScrubbing = false;
      });

      // Toggles
      this.chkSkeleton.addEventListener('change', (e) => {
        this.showSkeleton = e.target.checked;
        this.renderCanvasFrame();
      });

      this.chkAngles.addEventListener('change', (e) => {
        this.showAngles = e.target.checked;
        this.renderCanvasFrame();
      });

      this.chkPhases.addEventListener('change', (e) => {
        this.showPhases = e.target.checked;
        this.renderCanvasFrame();
      });

      // Ghost Overlay toggle — lazy-loads benchmark profiles on first enable
      if (this.chkGhost) {
        this.chkGhost.addEventListener('change', (e) => {
          this.showGhost = e.target.checked;
          if (this.showGhost && !this.ghostProfiles) {
            // Lazy load benchmark profiles
            fetch('/api/v1/benchmarks/kinematic-profiles')
              .then(r => r.json())
              .then(data => {
                this.ghostProfiles = data.shot_profiles || {};
                this.renderCanvasFrame();
              })
              .catch(err => {
                console.warn('[CricLens Ghost] Could not load benchmark profiles:', err);
                this.showGhost = false;
                if (this.chkGhost) this.chkGhost.checked = false;
              });
          } else {
            this.renderCanvasFrame();
          }
        });
      }

      // Fallback switch between primary video and pre-rendered overlay
      this.btnToggleMode.addEventListener('click', () => {
        this.useOverlayFallback = !this.useOverlayFallback;
        const curTime = this.video.currentTime;
        const wasPlaying = !this.video.paused;

        if (this.useOverlayFallback && this.overlayUrl) {
          this.video.src = this.overlayUrl;
          this.sourceBadge.textContent = '● PRE-RENDERED MP4';
          this.sourceBadge.style.color = '#38bdf8';
          this.sourceBadge.style.background = 'rgba(56, 189, 248, 0.15)';
          this.sourceBadge.style.borderColor = 'rgba(56, 189, 248, 0.3)';
          this.modeBtnText.textContent = 'Use Live Overlay';
        } else {
          this.video.src = this.videoUrl;
          this.sourceBadge.textContent = '● LIVE CANVAS OVERLAY';
          this.sourceBadge.style.color = '#10b981';
          this.sourceBadge.style.background = 'rgba(16, 185, 129, 0.15)';
          this.sourceBadge.style.borderColor = 'rgba(16, 185, 129, 0.3)';
          this.modeBtnText.textContent = 'Use Overlay MP4';
        }

        this.video.load();
        this.video.addEventListener('loadeddata', () => {
          this.video.currentTime = curTime;
          if (wasPlaying) this.video.play().catch(() => {});
        }, { once: true });
      });

      // Resize observer to keep canvas dimensions matching viewport
      if (typeof ResizeObserver !== 'undefined') {
        const ro = new ResizeObserver(() => {
          this.syncCanvasDimensions();
          this.renderCanvasFrame();
        });
        ro.observe(this.viewport);
      }
    }

    syncCanvasDimensions() {
      const rect = this.viewport.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const w = Math.floor(rect.width);
      const h = Math.floor(rect.height);

      if (this.canvas.width !== w * dpr || this.canvas.height !== h * dpr) {
        this.canvas.width = w * dpr;
        this.canvas.height = h * dpr;
      }
      this.canvas.style.width = `${w}px`;
      this.canvas.style.height = `${h}px`;
    }

    updateTimeDisplay() {
      const cur = (this.video && this.video.currentTime) ? this.video.currentTime * 1000 : 0;
      const dur = (this.video && this.video.duration) ? this.video.duration * 1000 : 0;
      this.timeReadout.textContent = `${formatTimestamp(cur)} / ${formatTimestamp(dur)}`;
    }

    startRenderLoop() {
      const render = () => {
        if (this.isPlaying) {
          this.renderCanvasFrame();
        }
        this.animId = requestAnimationFrame(render);
      };
      this.animId = requestAnimationFrame(render);
    }

    destroy() {
      if (this.animId) cancelAnimationFrame(this.animId);
      if (this.video) {
        this.video.pause();
        this.video.src = '';
      }
    }

    renderCanvasFrame() {
      const ctx = this.ctx;
      const dpr = window.devicePixelRatio || 1;
      const rect = this.viewport.getBoundingClientRect();
      const displayW = rect.width;
      const displayH = rect.height;

      // Clear canvas
      ctx.save();
      ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
      ctx.scale(dpr, dpr);

      // If user toggled to pre-rendered overlay MP4, the video already contains skeleton!
      if (this.useOverlayFallback) {
        ctx.restore();
        return;
      }

      const videoW = this.video.videoWidth || displayW;
      const videoH = this.video.videoHeight || displayH;
      const letterbox = calculateLetterbox(videoW, videoH, displayW, displayH);
      const currentMs = (this.video.currentTime || 0) * 1000;

      // 1. Determine active phase & update header badge
      const activePhase = getActivePhase(this.phases, currentMs);
      if (activePhase) {
        const col = PHASE_COLORS[activePhase.phase_name] || '#10b981';
        this.phaseText.textContent = `${activePhase.phase_name.replace(/_/g, ' ')} (${Math.round(activePhase.start_timestamp_ms)} - ${Math.round(activePhase.end_timestamp_ms)} ms)`;
        this.phaseDot.style.backgroundColor = col;
        this.phaseBadge.style.borderColor = col;
        this.phaseBadge.style.color = col;
      } else {
        this.phaseText.textContent = 'NO ACTIVE PHASE';
        this.phaseDot.style.backgroundColor = '#94a3b8';
        this.phaseBadge.style.borderColor = 'rgba(255, 255, 255, 0.15)';
        this.phaseBadge.style.color = '#e2e8f0';
      }

      // If phase banner on canvas requested:
      if (this.showPhases && activePhase) {
        const col = PHASE_COLORS[activePhase.phase_name] || '#10b981';
        ctx.save();
        ctx.fillStyle = 'rgba(15, 23, 42, 0.85)';
        ctx.fillRect(letterbox.offsetX, letterbox.offsetY, letterbox.renderWidth, 30);
        ctx.fillStyle = col;
        ctx.font = 'bold 12px "Inter", -apple-system, sans-serif';
        ctx.fillText(`PHASE: ${activePhase.phase_name.replace(/_/g, ' ')}`, letterbox.offsetX + 14, letterbox.offsetY + 20);
        ctx.restore();
      }

      // 2. Locate nearest pose frame
      const frame = findNearestPoseFrame(this.poseResult.frames, currentMs, this.fps);
      if (!frame || !frame.keypoints) {
        ctx.restore();
        return;
      }

      // Build keypoint name map
      const kpMap = {};
      for (let i = 0; i < frame.keypoints.length; i++) {
        const kp = frame.keypoints[i];
        kpMap[kp.name] = kp;
      }

      // 3. Render Skeleton Lines (COCO-17 connections)
      if (this.showSkeleton) {
        const validEdges = getDisplayableEdges(kpMap, CONF_MIN);
        ctx.save();
        ctx.lineWidth = 3;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';

        // ── Ghost Overlay: compute per-joint deviations if enabled ──────────
        let ghostDeviations = {};
        if (this.showGhost && this.ghostProfiles && this.ghostShotId) {
          const shotProfile = this.ghostProfiles[this.ghostShotId];
          if (shotProfile && activePhase) {
            const pNames = ['STANCE', 'BACKLIFT', 'STRIDE', 'SHOT_EXECUTION', 'FOLLOW_THROUGH'];
            const pIdx = pNames.indexOf(activePhase.phase_name);
            const nextName = pIdx >= 0 && pIdx < pNames.length - 1 ? pNames[pIdx + 1] : null;
            const prog = phaseProgress(activePhase, currentMs);
            const feats = frame.frame_index !== undefined ? this.pffMap[frame.frame_index] : null;
            if (feats) {
              ghostDeviations = computeGhostDeviations(
                feats, activePhase.phase_name, nextName, prog, shotProfile, this.handedness
              );
            }
          }
        }
        // ───────────────────────────────────────────────────────────────────

        for (let i = 0; i < validEdges.length; i++) {
          const [a, b] = validEdges[i];
          const ptA = projectKeypoint(kpMap[a].x_norm, kpMap[a].y_norm, letterbox);
          const ptB = projectKeypoint(kpMap[b].x_norm, kpMap[b].y_norm, letterbox);

          // Ghost overlay: colour the bone by worst deviation at either endpoint
          let boneColor = '#10b981';
          let shadowColor = 'rgba(16, 185, 129, 0.6)';
          if (this.showGhost && Object.keys(ghostDeviations).length > 0) {
            const devA = ghostDeviations[a] !== undefined ? ghostDeviations[a] : null;
            const devB = ghostDeviations[b] !== undefined ? ghostDeviations[b] : null;
            const worst = (devA !== null && devB !== null)
              ? (Math.abs(devA) >= Math.abs(devB) ? devA : devB)
              : (devA !== null ? devA : devB);
            boneColor = ghostDeviationColor(worst);
            const abs = worst !== null ? Math.abs(worst) : 0;
            shadowColor = abs <= GHOST_DEVIATION_THRESHOLDS.good
              ? 'rgba(16, 185, 129, 0.5)'
              : abs <= GHOST_DEVIATION_THRESHOLDS.warn
                ? 'rgba(245, 158, 11, 0.5)'
                : 'rgba(244, 63, 94, 0.5)';
          }

          ctx.strokeStyle = boneColor;
          ctx.shadowColor = shadowColor;
          ctx.shadowBlur = 6;
          ctx.beginPath();
          ctx.moveTo(ptA.x, ptA.y);
          ctx.lineTo(ptB.x, ptB.y);
          ctx.stroke();
        }
        ctx.restore();

        // 4. Render Keypoint Nodes
        for (let i = 0; i < frame.keypoints.length; i++) {
          const kp = frame.keypoints[i];
          const pt = projectKeypoint(kp.x_norm, kp.y_norm, letterbox);
          const conf = kp.confidence !== undefined ? kp.confidence : 1.0;
          const isOccluded = !!kp.occluded;

          ctx.save();
          if (conf >= CONF_MIN && !isOccluded) {
            // High confidence node: solid glowing circle
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, 4.5, 0, Math.PI * 2);
            ctx.fillStyle = '#38bdf8'; // Cyan
            ctx.shadowColor = 'rgba(56, 189, 248, 0.8)';
            ctx.shadowBlur = 6;
            ctx.fill();

            // White center dot
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, 1.5, 0, Math.PI * 2);
            ctx.fillStyle = '#ffffff';
            ctx.fill();
          } else {
            // Low confidence or occluded: faint open ring (safe representation)
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, 3.5, 0, Math.PI * 2);
            ctx.strokeStyle = 'rgba(255, 255, 255, 0.2)';
            ctx.lineWidth = 1;
            ctx.stroke();
          }
          ctx.restore();
        }
      }

      // 5. Render Biomechanical Joint Angle Callouts
      if (this.showAngles && frame.frame_index !== undefined) {
        const feats = this.pffMap[frame.frame_index];
        if (feats) {
          const angleLabels = extractAngleLabels(feats, this.handedness);
          for (let i = 0; i < angleLabels.length; i++) {
            const item = angleLabels[i];
            const kp = kpMap[item.joint];
            if (kp && kp.confidence >= CONF_MIN && !kp.occluded) {
              const pt = projectKeypoint(kp.x_norm, kp.y_norm, letterbox);
              this.drawAngleBadge(ctx, pt.x + 8, pt.y - 8, item.name, item.formatted);
            }
          }
        }
      }

      ctx.restore();
    }

    /**
     * Renders a floating joint angle badge with high legibility.
     */
    drawAngleBadge(ctx, x, y, label, valStr) {
      ctx.save();
      const text = `${label}: ${valStr}`;
      ctx.font = 'bold 10px "Inter", -apple-system, sans-serif';
      const textWidth = ctx.measureText(text).width;
      const boxW = textWidth + 12;
      const boxH = 18;

      // Background pill
      ctx.fillStyle = 'rgba(15, 23, 42, 0.85)';
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.4)';
      ctx.lineWidth = 1;

      ctx.beginPath();
      ctx.roundRect(x, y - boxH + 4, boxW, boxH, 4);
      ctx.fill();
      ctx.stroke();

      // Text label
      ctx.fillStyle = '#f8fafc';
      ctx.fillText(text, x + 6, y - 4);
      ctx.restore();
    }
  }

  // Export static functions for unit testing and modular use
  PosePlayer.findNearestPoseFrame = findNearestPoseFrame;
  PosePlayer.calculateLetterbox = calculateLetterbox;
  PosePlayer.projectKeypoint = projectKeypoint;
  PosePlayer.getActivePhase = getActivePhase;
  PosePlayer.getDisplayableEdges = getDisplayableEdges;
  PosePlayer.extractAngleLabels = extractAngleLabels;
  PosePlayer.formatTimestamp = formatTimestamp;
  PosePlayer.EDGES = EDGES;
  PosePlayer.PHASE_COLORS = PHASE_COLORS;
  PosePlayer.CONF_MIN = CONF_MIN;

  // Ghost Overlay DTW exports
  PosePlayer.ghostDeviationColor = ghostDeviationColor;
  PosePlayer.getBenchmarkAngle = getBenchmarkAngle;
  PosePlayer.phaseProgress = phaseProgress;
  PosePlayer.computeGhostDeviations = computeGhostDeviations;
  PosePlayer.GHOST_COLOURS = GHOST_COLOURS;
  PosePlayer.GHOST_DEVIATION_THRESHOLDS = GHOST_DEVIATION_THRESHOLDS;

  return PosePlayer;
});

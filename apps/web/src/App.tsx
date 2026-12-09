import React, { useState, useEffect } from 'react';
import {
  Upload,
  CheckCircle2,
  AlertTriangle,
  HelpCircle,
  Play,
  RotateCcw,
  Sparkles,
  Camera,
  Activity,
  ChevronRight,
  ShieldAlert,
} from 'lucide-react';

export const APP_NAME = "CricLens";

interface FeedbackItem {
  error_id: string;
  phase: string;
  title: string;
  feedback: string;
  coaching_cue: string;
  measured_value?: number | null;
  target_threshold?: string | null;
  severity: string;
  abstained: boolean;
  detected: boolean;
}

interface AnalysisData {
  analysis_id: string;
  status: string;
  phases?: {
    stance: { start_frame: number; end_frame: number; confidence: number };
    backlift: { start_frame: number; end_frame: number; confidence: number };
    stride: { start_frame: number; end_frame: number; confidence: number };
    impact: { start_frame: number; end_frame: number; confidence: number };
    follow_through: { start_frame: number; end_frame: number; confidence: number };
    overall_confidence: number;
  };
  result?: {
    overall_score: number;
    abstained: boolean;
    summary: string;
  };
  report?: {
    app_name: string;
    player_summary: string;
    overall_rating: string;
    confidence_score: number;
    items: FeedbackItem[];
    raw_metrics: Record<string, number>;
  };
  overlay_available?: boolean;
}

export const DEMO_SAMPLE_DATA: AnalysisData = {
  analysis_id: "demo-golden-175",
  status: "completed",
  phases: {
    stance: { start_frame: 0, end_frame: 15, confidence: 0.94 },
    backlift: { start_frame: 16, end_frame: 25, confidence: 0.91 },
    stride: { start_frame: 26, end_frame: 36, confidence: 0.95 },
    impact: { start_frame: 37, end_frame: 42, confidence: 0.96 },
    follow_through: { start_frame: 43, end_frame: 59, confidence: 0.89 },
    overall_confidence: 0.93,
  },
  result: {
    overall_score: 82.0,
    abstained: false,
    summary: "Solid front foot cover drive with one primary technical refinement identified.",
  },
  report: {
    app_name: APP_NAME,
    player_summary: "Solid front foot cover drive with one primary technical refinement identified.",
    overall_rating: "Proficient",
    confidence_score: 0.92,
    items: [
      {
        error_id: "head_not_over_front_knee",
        phase: "impact",
        title: "Head Behind Front Knee at Impact",
        feedback: "At impact, your head was 0.02 torso units ahead of your front knee. Outstanding forward weight transfer.",
        coaching_cue: "Lead with the head toward the pitch of the ball.",
        measured_value: 0.02,
        target_threshold: "< 0.10 torso units",
        severity: "high",
        abstained: false,
        detected: false,
      },
      {
        error_id: "front_foot_misaligned",
        phase: "impact",
        title: "Front Foot Misaligned",
        feedback: "Your front foot angle was measured at 55.0° relative to the crease line. Clean cover alignment allowing free swing through the line.",
        coaching_cue: "Point your front toe where you want the ball to go.",
        measured_value: 55.0,
        target_threshold: ">= 35.0°",
        severity: "medium",
        abstained: false,
        detected: false,
      },
      {
        error_id: "insufficient_front_knee_flexion",
        phase: "impact",
        title: "Insufficient Front Knee Flexion",
        feedback: "Your front knee angle at contact was 146.2°, indicating a stiff front leg. Bend deeper into the front knee (around 115° to 130°) to lower your base and smother the bounce.",
        coaching_cue: "Bend your front knee and lean your weight into the shot.",
        measured_value: 146.2,
        target_threshold: "< 142.0°",
        severity: "high",
        abstained: false,
        detected: true,
      },
      {
        error_id: "poor_balance_follow_through",
        phase: "follow_through",
        title: "Poor Balance on Follow-Through",
        feedback: "Clean execution: trunk lean was 5.2° off vertical on completion with a disciplined hold.",
        coaching_cue: "Hold your finish pose for two seconds after completing the stroke.",
        measured_value: 5.2,
        target_threshold: "< 22.0°",
        severity: "medium",
        abstained: false,
        detected: false,
      },
    ],
    raw_metrics: {
      front_knee_flexion: 146.2,
      head_over_front_knee_offset_norm: 0.02,
      front_foot_alignment_angle: 55.0,
      lead_elbow_angle: 86.4,
      trunk_lean: 5.2,
      stride_length_over_leg_length: 0.85,
      wrist_speed_peak: 4.8,
    },
  },
  overlay_available: true,
};

export function App(): JSX.Element {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [heightCm, setHeightCm] = useState<string>("175");
  const [handedness, setHandedness] = useState<string>("right");
  const [ageBand, setAgeBand] = useState<string>("senior");
  const [fps, setFps] = useState<string>("30");

  const [loading, setLoading] = useState<boolean>(false);
  const [activePhase, setActivePhase] = useState<string>("impact");
  const [analysisData, setAnalysisData] = useState<AnalysisData | null>(DEMO_SAMPLE_DATA);
  const [apiConnected, setApiConnected] = useState<boolean>(false);

  const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

  useEffect(() => {
    fetch(`${API_URL}/healthz`)
      .then((res) => res.json())
      .then((data) => {
        if (data.status === "healthy") setApiConnected(true);
      })
      .catch(() => setApiConnected(false));
  }, [API_URL]);

  const handleUploadSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedFile) {
      setAnalysisData(DEMO_SAMPLE_DATA);
      return;
    }

    setLoading(true);
    const formData = new FormData();
    formData.append("video", selectedFile);
    if (heightCm) formData.append("height_cm", heightCm);
    formData.append("handedness", handedness);
    formData.append("age_band", ageBand);
    formData.append("fps", fps);

    try {
      const resp = await fetch(`${API_URL}/v1/analyses`, {
        method: "POST",
        body: formData,
      });

      if (!resp.ok) throw new Error("Upload failed");
      const { analysis_id } = await resp.json();

      // Poll analysis
      for (let i = 0; i < 30; i++) {
        await new Promise((r) => setTimeout(r, 1000));
        const pollResp = await fetch(`${API_URL}/v1/analyses/${analysis_id}`);
        const pollData = await pollResp.json();
        if (pollData.status === "completed") {
          setAnalysisData(pollData);
          break;
        }
      }
    } catch {
      // Fallback to demo sample if network/server is unavailable
      setAnalysisData(DEMO_SAMPLE_DATA);
    } finally {
      setLoading(false);
    }
  };

  const loadGoldenDemo = () => {
    setAnalysisData(DEMO_SAMPLE_DATA);
  };

  return (
    <div className="app-container">
      {/* Header */}
      <header className="app-header">
        <div className="logo-group">
          <div className="logo-badge" data-testid="logo-badge">
            <Activity size={24} color="#ffffff" />
          </div>
          <div>
            <h1 className="logo-title">{APP_NAME}</h1>
            <p className="logo-subtitle">Smartphone Biomechanical Cover Drive Coaching</p>
          </div>
        </div>

        <div className="header-status" data-testid="service-status">
          <span
            style={{
              width: 8,
              height: 8,
              borderRadius: '50%',
              backgroundColor: apiConnected ? 'var(--emerald)' : 'var(--amber)',
            }}
          />
          {apiConnected ? "API Service Online" : "Demo Mode (Mock / Local)"}
        </div>
      </header>

      <main className="main-layout">
        {/* Left Column: Capture Guidance & Upload */}
        <section className="left-column" aria-label="Upload and Settings">
          <div className="glass-card" style={{ marginBottom: 24 }}>
            <h2 className="card-title">
              <Camera size={18} color="var(--primary)" />
              Capture Guidance Checklist
            </h2>
            <div className="checklist-item">
              <CheckCircle2 size={16} className="checklist-icon" />
              <span><strong>90° Perpendicular Side-On:</strong> Position camera square of the batting crease on batsman's chest side.</span>
            </div>
            <div className="checklist-item">
              <CheckCircle2 size={16} className="checklist-icon" />
              <span><strong>Tripod at Hip Height (~1.0m):</strong> Keep phone level with pitch plane; avoid tilted angles.</span>
            </div>
            <div className="checklist-item">
              <CheckCircle2 size={16} className="checklist-icon" />
              <span><strong>4.5m - 6.0m Distance:</strong> Frame entire batsman from backswing to full follow-through hold.</span>
            </div>
            <div className="checklist-item">
              <CheckCircle2 size={16} className="checklist-icon" />
              <span><strong>Framerate:</strong> 60fps or 120fps recommended (minimum 30fps) with steady lighting.</span>
            </div>
          </div>

          <div className="glass-card">
            <h2 className="card-title">
              <Upload size={18} color="var(--primary)" />
              Analyze Cover Drive Video
            </h2>

            <form onSubmit={handleUploadSubmit}>
              <div
                className="upload-dropzone"
                onClick={() => document.getElementById('file-upload-input')?.click()}
                data-testid="dropzone"
              >
                <Upload size={32} color="var(--primary)" style={{ margin: '0 auto 10px' }} />
                <p style={{ fontSize: 14, fontWeight: 600 }}>
                  {selectedFile ? selectedFile.name : "Select or Drop Smartphone MP4 Video"}
                </p>
                <p style={{ fontSize: 12, color: 'var(--text-muted)', marginTop: 4 }}>
                  Side-on 30-120fps video
                </p>
                <input
                  id="file-upload-input"
                  type="file"
                  accept="video/mp4,video/quicktime,video/webm"
                  style={{ display: 'none' }}
                  onChange={(e) => {
                    if (e.target.files?.[0]) setSelectedFile(e.target.files[0]);
                  }}
                />
              </div>

              <div className="form-group">
                <label className="form-label" htmlFor="height-input">Batsman Height (cm optional):</label>
                <input
                  id="height-input"
                  className="form-input"
                  type="number"
                  placeholder="e.g. 175"
                  value={heightCm}
                  onChange={(e) => setHeightCm(e.target.value)}
                />
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12, marginBottom: 16 }}>
                <div>
                  <label className="form-label" htmlFor="handedness-select">Stance:</label>
                  <select
                    id="handedness-select"
                    className="form-select"
                    value={handedness}
                    onChange={(e) => setHandedness(e.target.value)}
                  >
                    <option value="right">Right-Handed</option>
                    <option value="left">Left-Handed</option>
                  </select>
                </div>
                <div>
                  <label className="form-label" htmlFor="age-band-select">Age Band:</label>
                  <select
                    id="age-band-select"
                    className="form-select"
                    value={ageBand}
                    onChange={(e) => setAgeBand(e.target.value)}
                  >
                    <option value="open">Open</option>
                    <option value="senior">Senior</option>
                    <option value="u19">U19</option>
                    <option value="u15">U15</option>
                  </select>
                </div>
              </div>

              <div className="form-group">
                <label className="form-label" htmlFor="fps-input">Capture FPS:</label>
                <input
                  id="fps-input"
                  className="form-input"
                  type="number"
                  value={fps}
                  onChange={(e) => setFps(e.target.value)}
                />
              </div>

              <button
                type="submit"
                className="btn-primary"
                disabled={loading}
                data-testid="submit-analysis-btn"
              >
                {loading ? (
                  <>Processing Biomechanics...</>
                ) : (
                  <>
                    <Sparkles size={16} />
                    Run Stroke Analysis
                  </>
                )}
              </button>

              <button
                type="button"
                onClick={loadGoldenDemo}
                style={{
                  width: '100%',
                  marginTop: 10,
                  background: 'transparent',
                  border: '1px solid var(--border-subtle)',
                  borderRadius: 'var(--radius-sm)',
                  padding: '8px',
                  color: 'var(--text-secondary)',
                  fontSize: 12,
                  cursor: 'pointer',
                }}
              >
                Load Golden Benchmark Sample
              </button>
            </form>
          </div>
        </section>

        {/* Right Column: Synced Video, Timeline & Feedback Cards */}
        <section className="right-column" aria-label="Analysis Results">
          {analysisData && (
            <>
              {/* Phase Timeline */}
              {analysisData.phases && (
                <div className="timeline-container" data-testid="phase-timeline">
                  {Object.entries(analysisData.phases)
                    .filter(([name]) => name !== 'overall_confidence')
                    .map(([phaseName, info]) => {
                      const phase = info as { start_frame: number; end_frame: number; confidence: number };
                      const isActive = activePhase === phaseName;
                      return (
                        <div
                          key={phaseName}
                          className={`timeline-phase ${isActive ? 'active' : ''}`}
                          onClick={() => setActivePhase(phaseName)}
                          data-testid={`phase-${phaseName}`}
                        >
                          {phaseName.toUpperCase().replace('_', ' ')}
                          <span className="timeline-frames">
                            F{phase.start_frame}-{phase.end_frame} ({(phase.confidence * 100).toFixed(0)}%)
                          </span>
                        </div>
                      );
                    })}
                </div>
              )}

              {/* Video Player & Overlay Canvas */}
              <div className="video-stage">
                <div style={{ textAlign: 'center', padding: 20 }}>
                  <div style={{
                    display: 'inline-flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    width: 64,
                    height: 64,
                    borderRadius: '50%',
                    background: 'rgba(59, 130, 246, 0.2)',
                    marginBottom: 12,
                  }}>
                    <Play size={28} color="var(--primary)" />
                  </div>
                  <h3 style={{ fontSize: 16, fontWeight: 700, marginBottom: 4 }}>
                    Synchronized Video & Skeleton Tracking
                  </h3>
                  <p style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                    Active Phase: <strong style={{ color: 'var(--cyan)' }}>{activePhase.toUpperCase()}</strong> | Confidence: {((analysisData.report?.confidence_score || 0.9) * 100).toFixed(0)}%
                  </p>
                  {analysisData.overlay_available && (
                    <a
                      href={`${API_URL}/v1/analyses/${analysisData.analysis_id}/overlay`}
                      target="_blank"
                      rel="noreferrer"
                      style={{
                        display: 'inline-block',
                        marginTop: 12,
                        fontSize: 12,
                        color: 'var(--primary)',
                        textDecoration: 'underline',
                      }}
                    >
                      Open Raw Debug Skeleton Video (MP4)
                    </a>
                  )}
                </div>
              </div>

              {/* Biomechanical Rating Summary */}
              {analysisData.report && (
                <div className="glass-card" style={{ marginBottom: 24 }} data-testid="report-summary">
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
                    <div>
                      <span style={{ fontSize: 12, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: 1 }}>
                        Technique Assessment
                      </span>
                      <h3 style={{ fontSize: 22, fontWeight: 800 }}>
                        {analysisData.report.overall_rating} ({analysisData.result?.overall_score.toFixed(1)} / 100)
                      </h3>
                    </div>
                    <div style={{ textAlign: 'right' }}>
                      <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>Confidence Gate:</span>
                      <p style={{ fontSize: 16, fontWeight: 700, color: 'var(--emerald)' }}>
                        {((analysisData.report.confidence_score || 0) * 100).toFixed(1)}%
                      </p>
                    </div>
                  </div>
                  <p style={{ fontSize: 14, color: 'var(--text-secondary)', lineHeight: 1.5 }}>
                    {analysisData.report.player_summary}
                  </p>
                </div>
              )}

              {/* Explainable Coaching Feedback Cards */}
              <div className="feedback-section">
                <h3 style={{ fontSize: 18, fontWeight: 700, marginBottom: 16, display: 'flex', alignItems: 'center', gap: 8 }}>
                  <Sparkles size={18} color="var(--primary)" />
                  Coach Rubric Feedback Cards
                </h3>

                <div className="feedback-grid" data-testid="feedback-grid">
                  {analysisData.report?.items.map((item) => {
                    const statusClass = item.abstained ? 'abstained' : (item.detected ? 'fault' : 'clean');
                    const badgeText = item.abstained ? 'Abstained' : (item.detected ? 'Fault Detected' : 'Clean Shape');

                    return (
                      <div key={item.error_id} className={`feedback-card ${statusClass}`} data-testid={`card-${item.error_id}`}>
                        <div className="feedback-card-header">
                          <span className="feedback-card-title">{item.title}</span>
                          <span className={`status-badge ${statusClass}`}>{badgeText}</span>
                        </div>

                        <p className="feedback-text">{item.feedback}</p>

                        <div className="coaching-cue">
                          <strong>Drill Cue:</strong> {item.coaching_cue}
                        </div>

                        {item.measured_value !== undefined && item.measured_value !== null && (
                          <div className="metric-row">
                            <span className="metric-pill">Measured: {item.measured_value.toFixed(1)}</span>
                            {item.target_threshold && (
                              <span className="metric-pill">Ideal: {item.target_threshold}</span>
                            )}
                            <span className="metric-pill">Phase: {item.phase}</span>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            </>
          )}
        </section>
      </main>
    </div>
  );
}

export default App;

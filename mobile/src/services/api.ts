/**
 * CricLens API Client.
 * Handles typed network communication with the FastAPI backend.
 *
 * RULES:
 * - NEVER call Gemini directly from mobile.
 * - All types are derived from contracts/ schemas.
 */

import axios, {AxiosInstance} from 'axios';
import {
  AnalysisResult,
  AnalysisSubmitResponse,
  BatsmanHandedness,
  CameraView,
  FPS,
  JobStatusResponse,
} from '../types/contracts';

const DEFAULT_BASE_URL = 'http://localhost:8000';
const POLLING_INTERVAL_MS = 1200;
const MAX_POLL_ATTEMPTS = 150;

export interface SubmitVideoOptions {
  videoUri: string;
  filename: string;
  mimeType: 'video/mp4' | 'video/quicktime';
  fps: FPS;
  cameraView: CameraView;
  batsmanHandedness: BatsmanHandedness;
  deviceModel?: string;
}

export class CricLensApiClient {
  private readonly http: AxiosInstance;

  constructor(baseUrl: string = DEFAULT_BASE_URL) {
    this.http = axios.create({
      baseURL: baseUrl,
      timeout: 30000,
      headers: {'Content-Type': 'application/json'},
    });
  }

  async checkHealth(): Promise<{
    status: string;
    inference_mode: string;
    gemini_configured: boolean;
    persistence_warning: string;
  }> {
    const response = await this.http.get('/api/v1/health');
    return response.data;
  }

  async getShotManifest(): Promise<{
    manifest_version: string;
    shots: Array<{
      shot_id: string;
      display_name: string;
      coverage: {
        coverage_status: string;
        sample_count: number;
        minimum_confidence_threshold: number;
      };
    }>;
  }> {
    const response = await this.http.get('/api/v1/shots/manifest');
    return response.data;
  }

  async submitVideo(options: SubmitVideoOptions): Promise<AnalysisSubmitResponse> {
    const formData = new FormData();

    // In React Native, FormData accepts an object with uri, name, and type
    formData.append('video', {
      uri: options.videoUri,
      name: options.filename,
      type: options.mimeType,
    } as any);

    formData.append('fps', String(options.fps));
    formData.append('camera_view', options.cameraView);
    formData.append('batsman_handedness', options.batsmanHandedness);
    if (options.deviceModel) {
      formData.append('device_model', options.deviceModel);
    }

    const response = await this.http.post<AnalysisSubmitResponse>('/api/v1/analyze', formData, {
      headers: {'Content-Type': 'multipart/form-data'},
      timeout: 60000,
    });
    return response.data;
  }

  async getJobStatus(jobId: string): Promise<JobStatusResponse> {
    const response = await this.http.get<JobStatusResponse>(`/api/v1/jobs/${jobId}`);
    return response.data;
  }

  async pollJobUntilComplete(
    jobId: string,
    onProgress?: (status: JobStatusResponse) => void,
  ): Promise<AnalysisResult> {
    const terminalStates = new Set(['COMPLETED', 'ABSTAINED', 'FAILED']);
    let attempts = 0;

    while (attempts < MAX_POLL_ATTEMPTS) {
      const status = await this.getJobStatus(jobId);
      onProgress?.(status);

      if (terminalStates.has(status.status)) {
        if (status.status === 'FAILED') {
          throw new Error(status.error_message || 'Analysis job failed on server.');
        }
        if (!status.result) {
          throw new Error('Analysis completed but results payload was empty.');
        }
        return status.result;
      }

      await new Promise(resolve => setTimeout(resolve, POLLING_INTERVAL_MS));
      attempts++;
    }

    throw new Error(`Analysis timed out after ${MAX_POLL_ATTEMPTS} polling attempts.`);
  }
}

export const apiClient = new CricLensApiClient();


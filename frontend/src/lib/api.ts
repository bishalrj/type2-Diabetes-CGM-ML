import axios, { AxiosError } from "axios";
import type {
  CGMHistoryResponse,
  CGMLatestResponse,
  CGMReadingsResponse,
  CGMStatusResponse,
  CGMSyncRequest,
  CGMSyncResponse,
  CGMUploadResponse,
  GlobalSHAPResponse,
  HealthResponse,
  LocalLIMEResponse,
  LocalSHAPResponse,
  ModelInfoResponse,
  ModelMetricsResponse,
  PatientDetailResponse,
  PatientRead,
  PredictionHistoryResponse,
  PredictionLatestResponse,
  PredictionRequest,
  PredictionResponse,
  SimulationConfigureRequest,
  SimulationReadingsResponse,
  SimulationStatusResponse,
  SourceType,
  UnifiedReadingsResponse,
  XAIComparisonResponse,
} from "@/types/api";

export const API_BASE_URL =
  (process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 45000,
  headers: {
    Accept: "application/json",
  },
});

export function extractApiError(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const axErr = error as AxiosError<{ detail?: unknown; error?: string }>;
    if (axErr.response?.data?.detail) {
      const detail = axErr.response.data.detail;
      if (typeof detail === "string") return detail;
      if (Array.isArray(detail)) {
        return detail.map((d) => (typeof d === "object" && d && "msg" in d ? String(d.msg) : JSON.stringify(d))).join("; ");
      }
      return JSON.stringify(detail);
    }
    if (axErr.code === "ECONNABORTED") {
      return "Request timed out while waiting for the backend server.";
    }
    if (!axErr.response) {
      return `Unable to reach backend API at ${API_BASE_URL}. Ensure FastAPI is running.`;
    }
    return `HTTP ${axErr.response.status}: ${axErr.message}`;
  }
  if (error instanceof Error) return error.message;
  return "An unexpected error occurred.";
}

export function resolveArtifactUrl(relativeOrBackslashPath: string | undefined): string | null {
  if (!relativeOrBackslashPath) return null;
  const normalized = relativeOrBackslashPath.replace(/\\/g, "/").replace(/^\/+/, "");
  const idx = normalized.indexOf("artifacts/");
  const clean = idx >= 0 ? normalized.slice(idx) : normalized;
  return `${API_BASE_URL}/${clean}`;
}

// Health & System
export async function fetchHealth(): Promise<HealthResponse> {
  const { data } = await apiClient.get<HealthResponse>("/health");
  return data;
}

// CGM Endpoints
export async function fetchCgmStatus(checkNightscout = false): Promise<CGMStatusResponse> {
  const { data } = await apiClient.get<CGMStatusResponse>("/api/cgm/status", {
    params: { check_nightscout: checkNightscout },
  });
  return data;
}

export async function fetchCgmReadings(params?: {
  patient_id?: string;
  data_source?: string;
  include_simulated?: boolean;
  limit?: number;
  offset?: number;
}): Promise<CGMReadingsResponse> {
  const { data } = await apiClient.get<CGMReadingsResponse>("/api/cgm/readings", { params });
  return data;
}

export async function fetchLatestCgm(params?: {
  patient_id?: string;
  limit?: number;
  include_simulated?: boolean;
}): Promise<CGMLatestResponse> {
  const { data } = await apiClient.get<CGMLatestResponse>("/api/cgm/latest", { params });
  return data;
}

export async function fetchCgmHistory(
  patientId: string,
  params?: { include_simulated?: boolean; limit?: number }
): Promise<CGMHistoryResponse> {
  const { data } = await apiClient.get<CGMHistoryResponse>("/api/cgm/history", {
    params: { patient_id: patientId, ...params },
  });
  return data;
}

export async function uploadCgmCsv(formData: FormData): Promise<CGMUploadResponse> {
  const { data } = await apiClient.post<CGMUploadResponse>("/api/cgm/upload", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  });
  return data;
}

export async function syncCgmData(payload: CGMSyncRequest): Promise<CGMSyncResponse> {
  const { data } = await apiClient.post<CGMSyncResponse>("/api/cgm/sync", payload);
  return data;
}

// Patients
export async function fetchPatients(limit = 100): Promise<PatientRead[]> {
  const { data } = await apiClient.get<PatientRead[]>("/api/patients", { params: { limit } });
  return data;
}

export async function fetchPatientDetail(patientId: string): Promise<PatientDetailResponse> {
  const { data } = await apiClient.get<PatientDetailResponse>(`/api/patients/${encodeURIComponent(patientId)}`);
  return data;
}

// Prediction & Models
export async function predictDiabetesRisk(payload: PredictionRequest): Promise<PredictionResponse> {
  const { data } = await apiClient.post<PredictionResponse>("/api/prediction/predict", payload);
  return data;
}

export async function fetchPredictionHistory(params?: {
  patient_id?: string;
  risk_tier?: string;
  limit?: number;
  offset?: number;
}): Promise<PredictionHistoryResponse> {
  const { data } = await apiClient.get<PredictionHistoryResponse>("/api/prediction/history", {
    params,
  });
  return data;
}

export async function fetchLatestPredictions(params?: {
  patient_id?: string;
  limit?: number;
}): Promise<PredictionLatestResponse> {
  const { data } = await apiClient.get<PredictionLatestResponse>("/api/prediction/latest", {
    params,
  });
  return data;
}

export async function fetchModelInfo(modelVersion?: string): Promise<ModelInfoResponse> {
  const { data } = await apiClient.get<ModelInfoResponse>("/api/model/info", {
    params: modelVersion ? { model_version: modelVersion } : undefined,
  });
  return data;
}

export async function fetchModelMetrics(modelVersion?: string): Promise<ModelMetricsResponse> {
  const { data } = await apiClient.get<ModelMetricsResponse>("/api/model/metrics", {
    params: modelVersion ? { model_version: modelVersion } : undefined,
  });
  return data;
}

// Explainable AI (SHAP & LIME)
export async function fetchGlobalXai(params?: {
  model_version?: string;
  model_key?: "logistic_regression" | "random_forest" | "xgboost";
  force_recompute?: boolean;
}): Promise<GlobalSHAPResponse> {
  const { data } = await apiClient.get<GlobalSHAPResponse>("/api/xai/global", { params });
  return data;
}

export async function fetchLocalShap(
  predictionId: number,
  options?: { top_n?: number; force_recompute?: boolean }
): Promise<LocalSHAPResponse> {
  const { data } = await apiClient.post<LocalSHAPResponse>(
    `/api/xai/shap/${predictionId}`,
    options || {}
  );
  return data;
}

export async function fetchLocalLime(
  predictionId: number,
  options?: { num_features?: number; num_samples?: number; force_recompute?: boolean }
): Promise<LocalLIMEResponse> {
  const { data } = await apiClient.post<LocalLIMEResponse>(
    `/api/xai/lime/${predictionId}`,
    options || {}
  );
  return data;
}

export async function fetchXaiComparison(
  predictionId: number,
  topK = 10
): Promise<XAIComparisonResponse> {
  const { data } = await apiClient.get<XAIComparisonResponse>(
    `/api/xai/comparison/${predictionId}`,
    { params: { top_k: topK } }
  );
  return data;
}

// Unified Multi-Source & Continuous Simulation Endpoints
export async function fetchUnifiedReadings(params?: {
  source_type?: SourceType;
  patient_id?: string;
  dataset_id?: string;
  limit?: number;
}): Promise<UnifiedReadingsResponse> {
  const { data } = await apiClient.get<UnifiedReadingsResponse>("/api/cgm/unified", { params });
  return data;
}

export async function startSimulation(
  payload?: SimulationConfigureRequest
): Promise<SimulationStatusResponse> {
  const { data } = await apiClient.post<SimulationStatusResponse>(
    "/api/simulation/start",
    payload ?? null
  );
  return data;
}

export async function stopSimulation(): Promise<SimulationStatusResponse> {
  const { data } = await apiClient.post<SimulationStatusResponse>("/api/simulation/stop");
  return data;
}

export async function configureSimulation(
  payload: SimulationConfigureRequest
): Promise<SimulationStatusResponse> {
  const { data } = await apiClient.post<SimulationStatusResponse>(
    "/api/simulation/configure",
    payload
  );
  return data;
}

export async function fetchSimulationStatus(): Promise<SimulationStatusResponse> {
  const { data } = await apiClient.get<SimulationStatusResponse>("/api/simulation/status");
  return data;
}

export async function fetchSimulationReadings(params?: {
  patient_id?: string;
  limit?: number;
}): Promise<SimulationReadingsResponse> {
  const { data } = await apiClient.get<SimulationReadingsResponse>("/api/simulation/readings", {
    params,
  });
  return data;
}

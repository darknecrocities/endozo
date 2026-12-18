import { z } from "zod";
import {
  AnalysisSchema,
  AppSettingsSchema,
  DatasetSchema,
  ExperimentSchema,
  HealthSchema,
  ModelSchema,
  ReportSchema,
  type AnalysisItem,
  type AppSettings,
  type DatasetItem,
  type ExperimentItem,
  type Health,
  type ModelItem,
  type ReportItem,
} from "../types/domain";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";

export class ApiError extends Error {
  status: number;
  title: string;
  constructor(status: number, title: string, detail: string) {
    super(detail);
    this.status = status;
    this.title = title;
  }
}

async function requestJson<T>(path: string, schema: z.ZodType<T>, init?: RequestInit): Promise<T> {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 30000);
  try {
    const res = await fetch(`${API_BASE}${path}`, { ...init, signal: controller.signal });
    if (!res.ok) {
      let title = `HTTP ${res.status}`;
      let detail = res.statusText;
      try {
        const body = await res.json();
        title = body.title || title;
        detail = body.detail || detail;
      } catch {
        // Keep statusText when error payload is non-JSON
      }
      throw new ApiError(res.status, title, detail);
    }
    const data = await res.json();
    return schema.parse(data);
  } finally {
    window.clearTimeout(timeout);
  }
}

export function assetUrl(relativePath: string): string {
  return `${API_BASE}${relativePath}`;
}

export const api = {
  getHealth: (): Promise<Health> => requestJson("/api/health", HealthSchema),
  listDatasets: (): Promise<DatasetItem[]> => requestJson("/api/datasets", z.array(DatasetSchema)),
  createDataset: (payload: Record<string, unknown>): Promise<DatasetItem> =>
    requestJson("/api/datasets", DatasetSchema, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  listModels: (): Promise<ModelItem[]> => requestJson("/api/models", z.array(ModelSchema)),
  activateModel: (id: string): Promise<ModelItem> =>
    requestJson(`/api/models/${encodeURIComponent(id)}/activate`, ModelSchema, { method: "POST" }),
  listExperiments: (): Promise<ExperimentItem[]> =>
    requestJson("/api/experiments", z.array(ExperimentSchema)),
  importColabReport: (payload: Record<string, unknown>): Promise<ExperimentItem> =>
    requestJson("/api/experiments/import-colab", ExperimentSchema, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  listAnalyses: (): Promise<AnalysisItem[]> => requestJson("/api/analyses", z.array(AnalysisSchema)),
  runAnalysis: (file: File, modelId?: string): Promise<AnalysisItem> => {
    const form = new FormData();
    form.append("file", file);
    if (modelId) form.append("model_id", modelId);
    return requestJson("/api/analyses", AnalysisSchema, { method: "POST", body: form });
  },
  saveNotes: (analysisId: string, notes: string): Promise<AnalysisItem> =>
    requestJson(`/api/analyses/${encodeURIComponent(analysisId)}/notes`, AnalysisSchema, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ notes }),
    }),
  listReports: (): Promise<ReportItem[]> => requestJson("/api/reports", z.array(ReportSchema)),
  createReport: (analysisId: string, format: "pdf" | "csv"): Promise<ReportItem> =>
    requestJson("/api/reports", ReportSchema, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ analysis_id: analysisId, format }),
    }),
  getSettings: (): Promise<AppSettings> => requestJson("/api/settings", AppSettingsSchema),
  updateSettings: (payload: Partial<Pick<AppSettings, "abstention_threshold" | "default_overlay_opacity">>): Promise<AppSettings> =>
    requestJson("/api/settings", AppSettingsSchema, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
};

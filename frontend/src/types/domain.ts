import { z } from "zod";

export const HealthSchema = z.object({
  status: z.enum(["ok", "degraded"]),
  environment: z.string(),
  app_version: z.string(),
  database_connected: z.boolean(),
  accelerator: z.string(),
  active_model_id: z.string().nullable(),
  active_model_status: z.enum(["ready", "checkpoint_missing", "load_error"]),
  saved_analyses_count: z.number(),
  registered_models_count: z.number(),
  experiments_count: z.number(),
  disclaimer: z.string(),
});

export const DatasetSchema = z.object({
  id: z.string(),
  name: z.string(),
  role: z.string(),
  version: z.string(),
  source_url: z.string(),
  license_name: z.string(),
  access_status: z.string(),
  pathology_labels_available: z.boolean(),
  sample_count: z.number(),
  split_strategy: z.string(),
  schema_notes: z.string(),
  audit: z.record(z.unknown()),
  updated_at: z.string(),
});

export const ModelSchema = z.object({
  id: z.string(),
  name: z.string(),
  version: z.string(),
  task: z.string(),
  architecture: z.string(),
  encoder: z.string(),
  dataset_id: z.string(),
  checkpoint_path: z.string(),
  checkpoint_sha256: z.string(),
  status: z.enum(["ready", "checkpoint_missing", "load_error"]),
  supported_outputs: z.array(z.string()),
  metrics: z.record(z.unknown()),
  is_active: z.boolean(),
  created_at: z.string(),
});

export const ExperimentSchema = z.object({
  id: z.string(),
  run_name: z.string(),
  model_id: z.string(),
  dataset_id: z.string(),
  modality: z.string(),
  split_strategy: z.string(),
  seed: z.number(),
  git_commit: z.string(),
  status: z.string(),
  config: z.record(z.unknown()),
  metrics: z.record(z.unknown()),
  history: z.array(z.record(z.unknown())),
  environment: z.record(z.unknown()),
  created_at: z.string(),
});

export const AnalysisSchema = z.object({
  id: z.string(),
  filename: z.string(),
  input_sha256: z.string(),
  width: z.number(),
  height: z.number(),
  model_id: z.string(),
  model_version: z.string(),
  task: z.string(),
  status: z.string(),
  processing_ms: z.number(),
  prediction: z.record(z.unknown()),
  uncertainty: z.record(z.unknown()),
  morphology: z.record(z.unknown()),
  artifacts: z.object({
    original_url: z.string(),
    mask_url: z.string(),
    overlay_url: z.string(),
    heatmap_url: z.string(),
  }),
  notes: z.string(),
  dataset_source: z.string(),
  disclaimer: z.string(),
  created_at: z.string(),
});

export const ReportSchema = z.object({
  id: z.string(),
  analysis_id: z.string(),
  format: z.string(),
  filename: z.string(),
  download_url: z.string(),
  created_at: z.string(),
});

export const AppSettingsSchema = z.object({
  abstention_threshold: z.number(),
  default_overlay_opacity: z.number(),
  artifacts_dir: z.string(),
  active_model_id: z.string().nullable(),
  environment: z.string(),
  app_version: z.string(),
});

export type Health = z.infer<typeof HealthSchema>;
export type DatasetItem = z.infer<typeof DatasetSchema>;
export type ModelItem = z.infer<typeof ModelSchema>;
export type ExperimentItem = z.infer<typeof ExperimentSchema>;
export type AnalysisItem = z.infer<typeof AnalysisSchema>;
export type ReportItem = z.infer<typeof ReportSchema>;
export type AppSettings = z.infer<typeof AppSettingsSchema>;

export type NavSection =
  | "overview"
  | "analyze"
  | "datasets"
  | "experiments"
  | "models"
  | "reports"
  | "settings";

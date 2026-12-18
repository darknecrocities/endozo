import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Download, FileSpreadsheet, Play, Save, Upload } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api, assetUrl, ApiError } from "../../lib/api";
import type { AnalysisItem, ModelItem } from "../../types/domain";
import { ImageCanvasViewer } from "./ImageCanvasViewer";
import { ResultsPanel } from "./ResultsPanel";

interface AnalyzePageProps {
  analyses: AnalysisItem[];
  models: ModelItem[];
  selectedAnalysisId: string | null;
  onSelectAnalysis: (id: string) => void;
  defaultOpacity: number;
}

export function AnalyzePage({
  analyses,
  models,
  selectedAnalysisId,
  onSelectAnalysis,
  defaultOpacity,
}: AnalyzePageProps) {
  const qc = useQueryClient();
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [pendingFile, setPendingFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [selectedModelId, setSelectedModelId] = useState<string>(
    models.find((m) => m.is_active)?.id ?? models[0]?.id ?? ""
  );
  const [notesDraft, setNotesDraft] = useState("");
  const [feedback, setFeedback] = useState<string | null>(null);

  const activeAnalysis = analyses.find((a) => a.id === selectedAnalysisId) ?? analyses[0] ?? null;

  useEffect(() => {
    setNotesDraft(activeAnalysis?.notes ?? "");
  }, [activeAnalysis?.id, activeAnalysis?.notes]);

  useEffect(() => {
    if (!selectedModelId && models.length > 0) {
      setSelectedModelId(models.find((m) => m.is_active)?.id ?? models[0].id);
    }
  }, [models, selectedModelId]);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const runMutation = useMutation({
    mutationFn: (file: File) => api.runAnalysis(file, selectedModelId || undefined),
    onSuccess: (created) => {
      setFeedback(`Analysis ${created.id} completed in ${created.processing_ms} ms.`);
      setPendingFile(null);
      qc.invalidateQueries({ queryKey: ["analyses"] });
      qc.invalidateQueries({ queryKey: ["health"] });
      onSelectAnalysis(created.id);
    },
    onError: (err) => {
      setFeedback(err instanceof ApiError ? `${err.title}: ${err.message}` : String(err));
    },
  });

  const notesMutation = useMutation({
    mutationFn: ({ id, notes }: { id: string; notes: string }) => api.saveNotes(id, notes),
    onSuccess: () => {
      setFeedback("Researcher notes saved to SQLite.");
      qc.invalidateQueries({ queryKey: ["analyses"] });
    },
  });

  const reportMutation = useMutation({
    mutationFn: ({ id, format }: { id: string; format: "pdf" | "csv" }) =>
      api.createReport(id, format),
    onSuccess: (report) => {
      qc.invalidateQueries({ queryKey: ["reports"] });
      setFeedback(`Generated ${report.format.toUpperCase()} report (${report.filename}).`);
      window.open(assetUrl(report.download_url), "_blank", "noopener,noreferrer");
    },
  });

  const handleFilePicked = (file: File | undefined) => {
    if (!file) return;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPendingFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setFeedback(`Staged "${file.name}" (${(file.size / 1024).toFixed(1)} KB). Click Run Analysis.`);
  };

  return (
    <div className="mx-auto flex max-w-[1440px] flex-col gap-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="eyebrow">Primary Workspace</div>
          <h1 className="heading-page">Colonoscopy Image Analysis</h1>
        </div>
        {feedback && (
          <div
            className="rounded-md border px-3 py-1.5 text-xs"
            style={{
              backgroundColor: "var(--surface-panel)",
              borderColor: "var(--border-subtle)",
              color: "var(--ink-primary)",
            }}
          >
            {feedback}
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <aside className="panel-surface flex flex-col gap-4 p-4 xl:col-span-3">
          <div>
            <div className="eyebrow mb-2">1. Input Image (De-Identified)</div>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/jpeg,image/png"
              className="hidden"
              onChange={(e) => handleFilePicked(e.target.files?.[0])}
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="tactile-btn flex w-full items-center justify-center gap-2 rounded-md border border-dashed px-3 py-3 text-xs font-medium"
              style={{
                borderColor: "var(--border-strong)",
                backgroundColor: "var(--surface-muted)",
                color: "var(--ink-primary)",
              }}
            >
              <Upload className="h-4 w-4" aria-hidden="true" />
              <span>{pendingFile ? pendingFile.name : "Upload JPG / PNG image"}</span>
            </button>
          </div>

          <div>
            <label htmlFor="model-select" className="eyebrow mb-1.5 block">
              2. Model Version
            </label>
            <select
              id="model-select"
              value={selectedModelId}
              onChange={(e) => setSelectedModelId(e.target.value)}
              className="w-full rounded-md border px-2.5 py-2 text-xs"
              style={{
                borderColor: "var(--border-subtle)",
                backgroundColor: "var(--surface-panel)",
                color: "var(--ink-primary)",
              }}
            >
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({m.status === "ready" ? "Ready" : "No checkpoint"})
                </option>
              ))}
            </select>
          </div>

          <button
            type="button"
            disabled={!pendingFile || runMutation.isPending}
            onClick={() => pendingFile && runMutation.mutate(pendingFile)}
            className="tactile-btn inline-flex w-full items-center justify-center gap-2 rounded-md px-3 text-sm font-medium text-white disabled:opacity-50"
            style={{ backgroundColor: "var(--accent-primary)" }}
          >
            <Play className="h-4 w-4" aria-hidden="true" />
            <span>{runMutation.isPending ? "Running inference..." : "Run Analysis"}</span>
          </button>

          <div className="border-t pt-3" style={{ borderColor: "var(--border-subtle)" }}>
            <div className="eyebrow mb-2">Recent Analyses ({analyses.length})</div>
            <div className="flex max-h-60 flex-col gap-1 overflow-y-auto">
              {analyses.length === 0 ? (
                <p className="text-xs" style={{ color: "var(--ink-muted)" }}>
                  No saved analyses yet.
                </p>
              ) : (
                analyses.map((a) => {
                  const selected = activeAnalysis?.id === a.id && !pendingFile;
                  return (
                    <button
                      key={a.id}
                      type="button"
                      onClick={() => {
                        setPendingFile(null);
                        onSelectAnalysis(a.id);
                      }}
                      className="flex flex-col rounded-md border px-2.5 py-2 text-left text-xs transition-colors"
                      style={{
                        borderColor: selected ? "var(--accent-primary)" : "var(--border-subtle)",
                        backgroundColor: selected ? "var(--accent-soft)" : "var(--surface-panel)",
                      }}
                    >
                      <span className="truncate font-medium" style={{ color: "var(--ink-primary)" }}>
                        {a.filename}
                      </span>
                      <span className="tnum font-mono text-[10.5px]" style={{ color: "var(--ink-secondary)" }}>
                        {a.id} · {a.processing_ms} ms
                      </span>
                    </button>
                  );
                })
              )}
            </div>
          </div>
        </aside>

        <div className="xl:col-span-6">
          <ImageCanvasViewer
            analysis={pendingFile ? null : activeAnalysis}
            previewUrl={previewUrl}
            defaultOpacity={defaultOpacity}
          />
        </div>

        <div className="xl:col-span-3">
          <ResultsPanel analysis={pendingFile ? null : activeAnalysis} />
        </div>
      </div>

      {activeAnalysis && !pendingFile && (
        <section className="panel-surface grid grid-cols-1 gap-4 p-4 lg:grid-cols-12">
          <div className="flex flex-col gap-1.5 text-xs lg:col-span-4">
            <div className="eyebrow">Evidence Strip</div>
            <div className="font-mono">ID: {activeAnalysis.id}</div>
            <div className="font-mono" style={{ color: "var(--ink-secondary)" }}>
              SHA-256: {activeAnalysis.input_sha256.slice(0, 20)}...
            </div>
            <div style={{ color: "var(--ink-secondary)" }}>
              Dimensions: {activeAnalysis.width} × {activeAnalysis.height} px · {activeAnalysis.processing_ms} ms
            </div>
          </div>

          <div className="flex flex-col gap-2 lg:col-span-5">
            <label htmlFor="researcher-notes" className="eyebrow">
              Researcher Notes
            </label>
            <div className="flex gap-2">
              <textarea
                id="researcher-notes"
                rows={2}
                value={notesDraft}
                onChange={(e) => setNotesDraft(e.target.value)}
                placeholder="Record qualitative observations, boundary artifacts, or dataset notes..."
                className="flex-1 rounded-md border px-2.5 py-1.5 text-xs"
                style={{ borderColor: "var(--border-subtle)", backgroundColor: "var(--surface-canvas)" }}
              />
              <button
                type="button"
                disabled={notesMutation.isPending}
                onClick={() => notesMutation.mutate({ id: activeAnalysis.id, notes: notesDraft })}
                className="tactile-btn inline-flex items-center gap-1.5 rounded-md border px-3 text-xs font-medium"
                style={{ borderColor: "var(--border-strong)", backgroundColor: "var(--surface-panel)" }}
              >
                <Save className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Save</span>
              </button>
            </div>
          </div>

          <div className="flex flex-wrap items-end justify-end gap-2 lg:col-span-3">
            <button
              type="button"
              disabled={reportMutation.isPending}
              onClick={() => reportMutation.mutate({ id: activeAnalysis.id, format: "pdf" })}
              className="tactile-btn inline-flex items-center gap-1.5 rounded-md px-3 text-xs font-medium text-white"
              style={{ backgroundColor: "var(--accent-primary)" }}
            >
              <Download className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Export PDF</span>
            </button>
            <button
              type="button"
              disabled={reportMutation.isPending}
              onClick={() => reportMutation.mutate({ id: activeAnalysis.id, format: "csv" })}
              className="tactile-btn inline-flex items-center gap-1.5 rounded-md border px-3 text-xs font-medium"
              style={{ borderColor: "var(--border-strong)", backgroundColor: "var(--surface-panel)" }}
            >
              <FileSpreadsheet className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Export CSV</span>
            </button>
          </div>
        </section>
      )}
    </div>
  );
}

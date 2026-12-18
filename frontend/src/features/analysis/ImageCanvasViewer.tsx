import { RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import { useState } from "react";
import { assetUrl } from "../../lib/api";
import type { AnalysisItem } from "../../types/domain";

type ViewMode = "original" | "segmentation" | "explainability";

interface ImageCanvasViewerProps {
  analysis: AnalysisItem | null;
  previewUrl: string | null;
  defaultOpacity: number;
}

export function ImageCanvasViewer({
  analysis,
  previewUrl,
  defaultOpacity,
}: ImageCanvasViewerProps) {
  const [mode, setMode] = useState<ViewMode>("segmentation");
  const [zoom, setZoom] = useState(1);
  const [opacity, setOpacity] = useState(defaultOpacity);

  const originalSrc = analysis ? assetUrl(analysis.artifacts.original_url) : previewUrl;
  const overlaySrc = analysis ? assetUrl(analysis.artifacts.overlay_url) : null;
  const heatmapSrc = analysis ? assetUrl(analysis.artifacts.heatmap_url) : null;

  return (
    <div className="panel-surface flex flex-col overflow-hidden">
      <div
        className="flex flex-wrap items-center justify-between gap-2 border-b px-3 py-2"
        style={{ borderColor: "var(--border-subtle)", backgroundColor: "var(--surface-muted)" }}
      >
        <div className="flex items-center gap-1" role="tablist" aria-label="Image inspection mode">
          {(
            [
              { id: "original", label: "Original" },
              { id: "segmentation", label: "Segmentation" },
              { id: "explainability", label: "Explainability (Grad-CAM)" },
            ] as const
          ).map((tab) => {
            const active = mode === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setMode(tab.id)}
                className="tactile-btn rounded-md px-3 text-xs font-medium"
                style={{
                  backgroundColor: active ? "var(--surface-panel)" : "transparent",
                  color: active ? "var(--accent-primary)" : "var(--ink-secondary)",
                  border: active ? "1px solid var(--border-subtle)" : "1px solid transparent",
                }}
              >
                {tab.label}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-3">
          {mode !== "original" && (
            <label className="flex items-center gap-2 text-xs" style={{ color: "var(--ink-secondary)" }}>
              <span>Opacity</span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={opacity}
                onChange={(e) => setOpacity(Number(e.target.value))}
                className="w-20 accent-[var(--accent-primary)]"
              />
              <span className="tnum w-8 font-mono text-[11px]">{Math.round(opacity * 100)}%</span>
            </label>
          )}

          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))))}
              className="tactile-btn rounded border px-2"
              style={{ borderColor: "var(--border-subtle)", backgroundColor: "var(--surface-panel)" }}
              aria-label="Zoom out"
            >
              <ZoomOut className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
            <span className="tnum w-11 text-center font-mono text-[11px]">
              {Math.round(zoom * 100)}%
            </span>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(3, Number((z + 0.25).toFixed(2))))}
              className="tactile-btn rounded border px-2"
              style={{ borderColor: "var(--border-subtle)", backgroundColor: "var(--surface-panel)" }}
              aria-label="Zoom in"
            >
              <ZoomIn className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
            <button
              type="button"
              onClick={() => setZoom(1)}
              className="tactile-btn rounded border px-2"
              style={{ borderColor: "var(--border-subtle)", backgroundColor: "var(--surface-panel)" }}
              aria-label="Reset zoom"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>
        </div>
      </div>

      <div
        className="relative flex min-h-[380px] flex-1 items-center justify-center overflow-auto p-4"
        style={{ backgroundColor: "var(--surface-canvas)" }}
      >
        {!originalSrc ? (
          <div className="max-w-sm text-center text-sm" style={{ color: "var(--ink-secondary)" }}>
            Upload a de-identified colonoscopy image (JPG or PNG) or select a saved analysis from the
            left sidebar to inspect segmentation masks and Grad-CAM visual evidence.
          </div>
        ) : (
          <div
            className="relative inline-block overflow-hidden rounded border shadow-xs"
            style={{
              borderColor: "var(--border-subtle)",
              transform: `scale(${zoom})`,
              transformOrigin: "center center",
              transition: "transform 160ms var(--spring-panel)",
            }}
          >
            <img
              src={originalSrc}
              alt={analysis?.filename ?? "Uploaded preview"}
              className="block max-h-[460px] w-auto select-none object-contain"
            />
            {mode === "segmentation" && overlaySrc && (
              <img
                src={overlaySrc}
                alt="Segmentation mask overlay"
                style={{ opacity }}
                className="pointer-events-none absolute inset-0 h-full w-full object-contain"
              />
            )}
            {mode === "explainability" && heatmapSrc && (
              <img
                src={heatmapSrc}
                alt="Grad-CAM visual explanation aid"
                style={{ opacity }}
                className="pointer-events-none absolute inset-0 h-full w-full object-contain"
              />
            )}
          </div>
        )}
      </div>

      {mode === "explainability" && analysis && (
        <div
          className="border-t px-3.5 py-2 text-[11.5px]"
          style={{
            borderColor: "var(--border-subtle)",
            backgroundColor: "var(--surface-muted)",
            color: "var(--ink-secondary)",
          }}
        >
          Grad-CAM highlights encoder activation regions as a visual research aid only; it does not
          validate causal pathology.
        </div>
      )}
    </div>
  );
}

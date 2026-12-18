import { Info } from "lucide-react";
import { ResearchNotice } from "../../components/ResearchNotice";
import type { AnalysisItem } from "../../types/domain";

interface ResultsPanelProps {
  analysis: AnalysisItem | null;
}

export function ResultsPanel({ analysis }: ResultsPanelProps) {
  if (!analysis) {
    return (
      <div className="panel-surface flex flex-col gap-4 p-4">
        <div className="eyebrow">Analysis Results</div>
        <p className="text-sm" style={{ color: "var(--ink-secondary)" }}>
          Run inference on an uploaded image to inspect segmentation output, MC Dropout uncertainty,
          and pixel-space morphology descriptors.
        </p>
        <ResearchNotice compact />
      </div>
    );
  }

  const pred = analysis.prediction;
  const unc = analysis.uncertainty;
  const morph = analysis.morphology;

  const detected = Boolean(pred.lesion_region_detected);
  const conf = Number(unc.calibrated_confidence ?? 0);
  const std = Number(unc.mc_dropout_std ?? 0);
  const abstained = Boolean(unc.abstained);

  const morphRows: Array<[string, string]> = [
    ["Area (px)", `${morph.area_px ?? 0} px²`],
    ["Perimeter (px)", `${morph.perimeter_px ?? 0} px`],
    ["Mask coverage", `${(Number(morph.mask_coverage_ratio ?? 0) * 100).toFixed(2)}%`],
    ["Aspect ratio", `${morph.aspect_ratio ?? 0}`],
    ["Circularity", `${morph.circularity ?? 0}`],
    ["Mean intensity", `${morph.mean_intensity ?? 0}`],
    ["Laplacian var", `${morph.laplacian_texture_var ?? 0}`],
  ];

  return (
    <div className="panel-surface flex flex-col gap-4 p-4">
      <div className="flex items-center justify-between">
        <span className="eyebrow">Supported Model Output</span>
        <span className="font-mono text-[11px]" style={{ color: "var(--ink-secondary)" }}>
          v{analysis.model_version}
        </span>
      </div>

      <ResearchNotice compact />

      <div
        className="rounded-md border p-3"
        style={{ backgroundColor: "var(--surface-muted)", borderColor: "var(--border-subtle)" }}
      >
        <div className="text-xs" style={{ color: "var(--ink-secondary)" }}>
          Polyp Segmentation Task
        </div>
        <div className="mt-1 text-base font-semibold" style={{ color: "var(--ink-primary)" }}>
          {detected ? "Lesion Region Localized" : "No Lesion Region Detected"}
        </div>
        <div className="mt-1.5 text-xs" style={{ color: "var(--ink-secondary)" }}>
          Pathology label:{" "}
          <span className="font-mono">
            {String(pred.pathology_status ?? "UNSUPPORTED_BY_MODEL")}
          </span>
        </div>
      </div>

      <div>
        <div className="flex items-center justify-between text-xs">
          <span className="eyebrow">Calibrated Confidence</span>
          <span className="tnum font-mono font-medium">{(conf * 100).toFixed(1)}%</span>
        </div>
        <div
          className="mt-1.5 h-2 w-full overflow-hidden rounded-full"
          style={{ backgroundColor: "var(--surface-muted)" }}
        >
          <div
            className="h-full rounded-full"
            style={{
              width: `${Math.max(2, Math.min(100, conf * 100))}%`,
              backgroundColor: abstained ? "var(--status-warn)" : "var(--accent-primary)",
            }}
          />
        </div>
        <div
          className="mt-2 flex items-center justify-between text-[11.5px]"
          style={{ color: "var(--ink-secondary)" }}
        >
          <span className="tnum">MC Dropout σ: {std.toFixed(4)}</span>
          <span>{abstained ? "Abstention Flagged" : "Within Threshold"}</span>
        </div>
        {abstained && typeof unc.abstention_reason === "string" && (
          <p className="mt-1.5 text-[11.5px]" style={{ color: "var(--notice-ink)" }}>
            {unc.abstention_reason}
          </p>
        )}
      </div>

      <div>
        <div className="mb-2 flex items-center justify-between">
          <span className="eyebrow">Morphology (Pixel-Space)</span>
          <Info className="h-3.5 w-3.5" style={{ color: "var(--ink-muted)" }} aria-hidden="true" />
        </div>
        <dl className="divide-y rounded-md border text-xs" style={{ borderColor: "var(--border-subtle)" }}>
          {morphRows.map(([label, val]) => (
            <div key={label} className="flex items-center justify-between px-3 py-1.5">
              <dt style={{ color: "var(--ink-secondary)" }}>{label}</dt>
              <dd className="tnum font-mono font-medium" style={{ color: "var(--ink-primary)" }}>
                {val}
              </dd>
            </div>
          ))}
        </dl>
        <p className="mt-1.5 text-[11px]" style={{ color: "var(--ink-muted)" }}>
          Image-space pixels only; physical millimeter sizing requires endoscopic scale calibration.
        </p>
      </div>
    </div>
  );
}

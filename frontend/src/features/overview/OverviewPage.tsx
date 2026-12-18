import { ArrowRight, CheckCircle2, Clock, Cpu, FlaskConical, Layers } from "lucide-react";
import type { AnalysisItem, ExperimentItem, Health, NavSection } from "../../types/domain";
import { ResearchNotice } from "../../components/ResearchNotice";

interface OverviewPageProps {
  health?: Health;
  analyses: AnalysisItem[];
  experiments: ExperimentItem[];
  onNavigate: (section: NavSection) => void;
  onOpenAnalysis: (analysisId: string) => void;
}

export function OverviewPage({
  health,
  analyses,
  experiments,
  onNavigate,
  onOpenAnalysis,
}: OverviewPageProps) {
  const latestExp = experiments[0];
  const latestDice =
    latestExp && typeof latestExp.metrics.dice === "number"
      ? (latestExp.metrics.dice as number).toFixed(4)
      : "—";

  return (
    <div className="mx-auto flex max-w-6xl flex-col gap-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="eyebrow">Colorectal Lesion Characterization</div>
          <h1 className="heading-page mt-1">Research Workspace Overview</h1>
        </div>
        <button
          type="button"
          onClick={() => onNavigate("analyze")}
          className="tactile-btn inline-flex items-center gap-2 rounded-md px-4 text-sm font-medium text-white"
          style={{ backgroundColor: "var(--accent-primary)" }}
        >
          <span>Analyze an image</span>
          <ArrowRight className="h-4 w-4" aria-hidden="true" />
        </button>
      </div>

      <ResearchNotice />

      <section
        aria-label="System telemetry"
        className="grid grid-cols-1 gap-3 md:grid-cols-12"
      >
        <div className="panel-surface flex flex-col justify-between p-4 md:col-span-6">
          <div className="flex items-center justify-between">
            <span className="eyebrow">Active Inference Service</span>
            <Cpu className="h-4 w-4" style={{ color: "var(--accent-primary)" }} aria-hidden="true" />
          </div>
          <div className="mt-3 flex flex-wrap items-baseline justify-between gap-2">
            <span className="font-mono text-sm font-medium" style={{ color: "var(--ink-primary)" }}>
              {health?.active_model_id ?? "No active model"}
            </span>
            <span
              className="inline-flex items-center gap-1.5 text-xs font-medium"
              style={{
                color:
                  health?.active_model_status === "ready"
                    ? "var(--status-ready)"
                    : "var(--status-warn)",
              }}
            >
              <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
              {health?.active_model_status === "ready"
                ? "Checkpoint ready"
                : "Checkpoint not installed"}
            </span>
          </div>
          <div
            className="mt-2 flex flex-wrap gap-x-5 gap-y-1 border-t pt-2.5 text-xs"
            style={{ borderColor: "var(--border-subtle)", color: "var(--ink-secondary)" }}
          >
            <span>API: {health?.status === "ok" ? "Healthy" : "Connecting"}</span>
            <span>Device: {health?.accelerator ?? "—"}</span>
            <span>DB: {health?.database_connected ? "SQLite live" : "Offline"}</span>
          </div>
        </div>

        <div className="panel-surface flex flex-col justify-between p-4 md:col-span-3">
          <div className="flex items-center justify-between">
            <span className="eyebrow">Saved Analyses</span>
            <Layers className="h-4 w-4" style={{ color: "var(--ink-muted)" }} aria-hidden="true" />
          </div>
          <div className="tnum mt-3 text-3xl font-semibold" style={{ color: "var(--ink-primary)" }}>
            {health?.saved_analyses_count ?? analyses.length}
          </div>
          <div className="mt-2 text-xs" style={{ color: "var(--ink-secondary)" }}>
            {health?.registered_models_count ?? 0} model version(s) registered
          </div>
        </div>

        <div className="panel-surface flex flex-col justify-between p-4 md:col-span-3">
          <div className="flex items-center justify-between">
            <span className="eyebrow">Latest Colab Dice</span>
            <FlaskConical className="h-4 w-4" style={{ color: "var(--ink-muted)" }} aria-hidden="true" />
          </div>
          <div className="tnum mt-3 text-3xl font-semibold" style={{ color: "var(--ink-primary)" }}>
            {latestDice}
          </div>
          <div className="mt-2 truncate text-xs" style={{ color: "var(--ink-secondary)" }}>
            {latestExp ? latestExp.run_name : "No Colab run imported yet"}
          </div>
        </div>
      </section>

      <section className="panel-surface overflow-hidden">
        <div
          className="flex items-center justify-between border-b px-4 py-3"
          style={{ borderColor: "var(--border-subtle)", backgroundColor: "var(--surface-muted)" }}
        >
          <div className="flex items-center gap-2">
            <Clock className="h-4 w-4" style={{ color: "var(--ink-secondary)" }} aria-hidden="true" />
            <h2 className="text-sm font-semibold">Recent Analyses</h2>
          </div>
          <button
            type="button"
            onClick={() => onNavigate("analyze")}
            className="text-xs font-medium hover:underline"
            style={{ color: "var(--accent-primary)" }}
          >
            Open workspace
          </button>
        </div>

        {analyses.length === 0 ? (
          <div className="px-4 py-10 text-center text-sm" style={{ color: "var(--ink-secondary)" }}>
            No saved analyses yet. Upload a de-identified colonoscopy image in the Analyze workspace.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-sm">
              <thead>
                <tr
                  className="border-b text-xs uppercase tracking-wider"
                  style={{ borderColor: "var(--border-subtle)", color: "var(--ink-secondary)" }}
                >
                  <th className="px-4 py-2.5 font-medium">Date (UTC)</th>
                  <th className="px-4 py-2.5 font-medium">Analysis ID</th>
                  <th className="px-4 py-2.5 font-medium">File</th>
                  <th className="px-4 py-2.5 font-medium">Model</th>
                  <th className="px-4 py-2.5 font-medium">Confidence</th>
                  <th className="px-4 py-2.5 font-medium">Status</th>
                </tr>
              </thead>
              <tbody>
                {analyses.slice(0, 8).map((item) => {
                  const conf =
                    typeof item.uncertainty.calibrated_confidence === "number"
                      ? `${((item.uncertainty.calibrated_confidence as number) * 100).toFixed(1)}%`
                      : "—";
                  return (
                    <tr
                      key={item.id}
                      onClick={() => onOpenAnalysis(item.id)}
                      className="cursor-pointer border-b transition-colors hover:bg-[var(--surface-muted)]"
                      style={{ borderColor: "var(--border-subtle)" }}
                    >
                      <td className="tnum px-4 py-2.5 text-xs" style={{ color: "var(--ink-secondary)" }}>
                        {new Date(item.created_at).toLocaleString()}
                      </td>
                      <td className="px-4 py-2.5 font-mono text-xs">{item.id}</td>
                      <td className="px-4 py-2.5 text-xs">{item.filename}</td>
                      <td className="px-4 py-2.5 font-mono text-xs" style={{ color: "var(--ink-secondary)" }}>
                        {item.model_id}
                      </td>
                      <td className="tnum px-4 py-2.5 text-xs font-medium">{conf}</td>
                      <td className="px-4 py-2.5 text-xs">{item.status}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}

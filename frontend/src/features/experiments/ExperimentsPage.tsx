import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Upload } from "lucide-react";
import { useRef, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../../lib/api";
import type { ExperimentItem } from "../../types/domain";

interface ExperimentsPageProps {
  experiments: ExperimentItem[];
}

export function ExperimentsPage({ experiments }: ExperimentsPageProps) {
  const qc = useQueryClient();
  const fileRef = useRef<HTMLInputElement>(null);
  const [selectedId, setSelectedId] = useState<string>(experiments[0]?.id ?? "");
  const [importMsg, setImportMsg] = useState<string | null>(null);

  const activeExp = experiments.find((e) => e.id === selectedId) ?? experiments[0] ?? null;

  const importMutation = useMutation({
    mutationFn: (payload: Record<string, unknown>) => api.importColabReport(payload),
    onSuccess: (created) => {
      qc.invalidateQueries({ queryKey: ["experiments"] });
      qc.invalidateQueries({ queryKey: ["models"] });
      qc.invalidateQueries({ queryKey: ["health"] });
      setSelectedId(created.id);
      setImportMsg(`Imported Colab run "${created.run_name}".`);
    },
    onError: (err) => setImportMsg(`Import failed: ${String(err)}`),
  });

  const handleJsonUpload = async (file: File | undefined) => {
    if (!file) return;
    try {
      const parsed = JSON.parse(await file.text());
      importMutation.mutate(parsed);
    } catch {
      setImportMsg("Invalid JSON file. Expected colab_training_report.json.");
    }
  };

  return (
    <div className="mx-auto flex max-w-6xl flex-col gap-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <div className="eyebrow">Reproducible Tracking & Google Colab Runs</div>
          <h1 className="heading-page">Experiments & Training Curves</h1>
        </div>
        <div className="flex items-center gap-2">
          <input
            ref={fileRef}
            type="file"
            accept="application/json"
            className="hidden"
            onChange={(e) => handleJsonUpload(e.target.files?.[0])}
          />
          <button
            type="button"
            onClick={() => fileRef.current?.click()}
            className="tactile-btn inline-flex items-center gap-1.5 rounded-md border px-3 text-xs font-medium"
            style={{ borderColor: "var(--border-strong)", backgroundColor: "var(--surface-panel)" }}
          >
            <Upload className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Import Colab JSON</span>
          </button>
        </div>
      </div>

      {importMsg && (
        <div
          className="rounded-md border px-3 py-2 text-xs"
          style={{ borderColor: "var(--border-subtle)", backgroundColor: "var(--surface-panel)" }}
        >
          {importMsg}
        </div>
      )}

      <div className="panel-surface overflow-x-auto">
        <table className="w-full border-collapse text-left text-xs">
          <thead>
            <tr
              className="border-b uppercase tracking-wider"
              style={{
                borderColor: "var(--border-subtle)",
                backgroundColor: "var(--surface-muted)",
                color: "var(--ink-secondary)",
              }}
            >
              <th className="px-4 py-2.5 font-medium">Run Name</th>
              <th className="px-4 py-2.5 font-medium">Dataset</th>
              <th className="px-4 py-2.5 font-medium">Modality</th>
              <th className="px-4 py-2.5 font-medium">Seed</th>
              <th className="px-4 py-2.5 font-medium">Test Dice</th>
              <th className="px-4 py-2.5 font-medium">Test IoU</th>
              <th className="px-4 py-2.5 font-medium">ECE</th>
              <th className="px-4 py-2.5 font-medium">Hardware</th>
            </tr>
          </thead>
          <tbody>
            {experiments.length === 0 ? (
              <tr>
                <td colSpan={8} className="px-4 py-8 text-center" style={{ color: "var(--ink-secondary)" }}>
                  No experiment runs recorded yet. Run the Colab notebook and import{" "}
                  <code>colab_training_report.json</code>.
                </td>
              </tr>
            ) : (
              experiments.map((exp) => {
                const selected = activeExp?.id === exp.id;
                return (
                  <tr
                    key={exp.id}
                    onClick={() => setSelectedId(exp.id)}
                    className="cursor-pointer border-b"
                    style={{
                      borderColor: "var(--border-subtle)",
                      backgroundColor: selected ? "var(--accent-soft)" : "transparent",
                    }}
                  >
                    <td className="px-4 py-2.5 font-medium">{exp.run_name}</td>
                    <td className="px-4 py-2.5 font-mono">{exp.dataset_id}</td>
                    <td className="px-4 py-2.5">{exp.modality}</td>
                    <td className="tnum px-4 py-2.5 font-mono">{exp.seed}</td>
                    <td className="tnum px-4 py-2.5 font-mono font-medium">
                      {typeof exp.metrics.dice === "number" ? (exp.metrics.dice as number).toFixed(4) : "—"}
                    </td>
                    <td className="tnum px-4 py-2.5 font-mono">
                      {typeof exp.metrics.iou === "number" ? (exp.metrics.iou as number).toFixed(4) : "—"}
                    </td>
                    <td className="tnum px-4 py-2.5 font-mono">
                      {typeof exp.metrics.ece === "number" ? (exp.metrics.ece as number).toFixed(4) : "—"}
                    </td>
                    <td className="px-4 py-2.5 font-mono text-[11px]" style={{ color: "var(--ink-secondary)" }}>
                      {String(exp.environment.accelerator ?? "—")}
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>

      {activeExp && activeExp.history.length > 0 && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <div className="panel-surface p-4">
            <div className="eyebrow mb-3">Loss Curve — {activeExp.run_name}</div>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={activeExp.history}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Line type="monotone" dataKey="train_loss" name="Train Loss" stroke="#1e40af" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="val_loss" name="Val Loss" stroke="#64748b" strokeWidth={2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="panel-surface p-4">
            <div className="eyebrow mb-3">Validation Dice & IoU</div>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={activeExp.history}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Line type="monotone" dataKey="val_dice" name="Val Dice" stroke="#0284c7" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="val_iou" name="Val IoU" stroke="#0f766e" strokeWidth={2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

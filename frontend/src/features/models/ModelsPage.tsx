import { useMutation, useQueryClient } from "@tanstack/react-query";
import { CheckCircle2 } from "lucide-react";
import { api } from "../../lib/api";
import type { ModelItem } from "../../types/domain";

interface ModelsPageProps {
  models: ModelItem[];
}

export function ModelsPage({ models }: ModelsPageProps) {
  const qc = useQueryClient();
  const activateMutation = useMutation({
    mutationFn: (id: string) => api.activateModel(id),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["models"] });
      qc.invalidateQueries({ queryKey: ["health"] });
    },
  });

  return (
    <div className="mx-auto flex max-w-6xl flex-col gap-5">
      <div>
        <div className="eyebrow">Checkpoint Inventory</div>
        <h1 className="heading-page">Models</h1>
      </div>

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
              <th className="px-4 py-2.5 font-medium">Model</th>
              <th className="px-4 py-2.5 font-medium">Task</th>
              <th className="px-4 py-2.5 font-medium">Architecture</th>
              <th className="px-4 py-2.5 font-medium">Checkpoint Status</th>
              <th className="px-4 py-2.5 font-medium">SHA-256</th>
              <th className="px-4 py-2.5 font-medium">Metrics</th>
              <th className="px-4 py-2.5 font-medium">Action</th>
            </tr>
          </thead>
          <tbody>
            {models.map((m) => (
              <tr key={m.id} className="border-b" style={{ borderColor: "var(--border-subtle)" }}>
                <td className="px-4 py-3 font-medium">
                  <div>{m.name}</div>
                  <div className="font-mono text-[11px]" style={{ color: "var(--ink-muted)" }}>
                    {m.id} · v{m.version}
                  </div>
                </td>
                <td className="px-4 py-3 font-mono">{m.task}</td>
                <td className="px-4 py-3">
                  {m.architecture} / {m.encoder}
                </td>
                <td className="px-4 py-3">
                  <span
                    className="font-medium"
                    style={{
                      color: m.status === "ready" ? "var(--status-ready)" : "var(--status-warn)",
                    }}
                  >
                    {m.status}
                  </span>
                </td>
                <td className="px-4 py-3 font-mono text-[11px]" style={{ color: "var(--ink-secondary)" }}>
                  {m.checkpoint_sha256 ? `${m.checkpoint_sha256.slice(0, 14)}...` : "Not installed"}
                </td>
                <td className="tnum px-4 py-3 font-mono text-[11px]">
                  {typeof m.metrics.dice === "number"
                    ? `Dice ${(m.metrics.dice as number).toFixed(4)} / IoU ${Number(m.metrics.iou ?? 0).toFixed(4)}`
                    : "Pending evaluation"}
                </td>
                <td className="px-4 py-3">
                  {m.is_active ? (
                    <span
                      className="inline-flex items-center gap-1 font-medium"
                      style={{ color: "var(--accent-primary)" }}
                    >
                      <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                      Active
                    </span>
                  ) : (
                    <button
                      type="button"
                      onClick={() => activateMutation.mutate(m.id)}
                      className="tactile-btn rounded border px-2.5 py-1 text-xs"
                      style={{ borderColor: "var(--border-strong)" }}
                    >
                      Set Active
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

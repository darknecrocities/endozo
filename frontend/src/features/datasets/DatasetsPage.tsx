import { useMutation, useQueryClient } from "@tanstack/react-query";
import { ExternalLink, Plus } from "lucide-react";
import { useState } from "react";
import { api } from "../../lib/api";
import type { DatasetItem } from "../../types/domain";

interface DatasetsPageProps {
  datasets: DatasetItem[];
}

export function DatasetsPage({ datasets }: DatasetsPageProps) {
  const qc = useQueryClient();
  const [showForm, setShowForm] = useState(false);
  const [form, setForm] = useState({
    id: "",
    name: "",
    role: "",
    license_name: "",
    access_status: "NEEDS_ACCESS_REQUEST",
    schema_notes: "",
  });

  const createMutation = useMutation({
    mutationFn: () => api.createDataset(form),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["datasets"] });
      setShowForm(false);
      setForm({ id: "", name: "", role: "", license_name: "", access_status: "NEEDS_ACCESS_REQUEST", schema_notes: "" });
    },
  });

  return (
    <div className="mx-auto flex max-w-6xl flex-col gap-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <div className="eyebrow">Data Governance & Provenance</div>
          <h1 className="heading-page">Dataset Registry</h1>
        </div>
        <button
          type="button"
          onClick={() => setShowForm((s) => !s)}
          className="tactile-btn inline-flex items-center gap-1.5 rounded-md border px-3 text-xs font-medium"
          style={{ borderColor: "var(--border-strong)", backgroundColor: "var(--surface-panel)" }}
        >
          <Plus className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Register Dataset</span>
        </button>
      </div>

      {showForm && (
        <form
          onSubmit={(e) => {
            e.preventDefault();
            createMutation.mutate();
          }}
          className="panel-surface grid grid-cols-1 gap-3 p-4 sm:grid-cols-3"
        >
          <input
            required
            placeholder="Slug ID (e.g. cvc-clinicdb)"
            value={form.id}
            onChange={(e) => setForm({ ...form, id: e.target.value })}
            className="rounded border px-2.5 py-2 text-xs"
            style={{ borderColor: "var(--border-subtle)" }}
          />
          <input
            required
            placeholder="Dataset Name"
            value={form.name}
            onChange={(e) => setForm({ ...form, name: e.target.value })}
            className="rounded border px-2.5 py-2 text-xs"
            style={{ borderColor: "var(--border-subtle)" }}
          />
          <input
            required
            placeholder="Role in project"
            value={form.role}
            onChange={(e) => setForm({ ...form, role: e.target.value })}
            className="rounded border px-2.5 py-2 text-xs"
            style={{ borderColor: "var(--border-subtle)" }}
          />
          <input
            placeholder="License / Terms"
            value={form.license_name}
            onChange={(e) => setForm({ ...form, license_name: e.target.value })}
            className="rounded border px-2.5 py-2 text-xs"
            style={{ borderColor: "var(--border-subtle)" }}
          />
          <select
            value={form.access_status}
            onChange={(e) => setForm({ ...form, access_status: e.target.value })}
            className="rounded border px-2.5 py-2 text-xs"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <option value="PUBLIC_OPEN">PUBLIC_OPEN</option>
            <option value="NEEDS_ACCESS_REQUEST">NEEDS_ACCESS_REQUEST</option>
            <option value="NEEDS_VERIFICATION">NEEDS_VERIFICATION</option>
          </select>
          <button
            type="submit"
            disabled={createMutation.isPending}
            className="tactile-btn rounded-md px-3 text-xs font-medium text-white"
            style={{ backgroundColor: "var(--accent-primary)" }}
          >
            {createMutation.isPending ? "Saving..." : "Save to Registry"}
          </button>
        </form>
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
              <th className="px-4 py-2.5 font-medium">Dataset</th>
              <th className="px-4 py-2.5 font-medium">Role</th>
              <th className="px-4 py-2.5 font-medium">Access</th>
              <th className="px-4 py-2.5 font-medium">Pathology</th>
              <th className="px-4 py-2.5 font-medium">Samples</th>
              <th className="px-4 py-2.5 font-medium">Split Strategy</th>
              <th className="px-4 py-2.5 font-medium">Source</th>
            </tr>
          </thead>
          <tbody>
            {datasets.map((d) => (
              <tr key={d.id} className="border-b" style={{ borderColor: "var(--border-subtle)" }}>
                <td className="px-4 py-3 font-medium" style={{ color: "var(--ink-primary)" }}>
                  <div>{d.name}</div>
                  <div className="font-mono text-[11px]" style={{ color: "var(--ink-muted)" }}>
                    {d.version}
                  </div>
                </td>
                <td className="max-w-xs px-4 py-3" style={{ color: "var(--ink-secondary)" }}>
                  <div>{d.role}</div>
                  {d.schema_notes && (
                    <div className="mt-0.5 text-[11px]" style={{ color: "var(--ink-muted)" }}>
                      {d.schema_notes}
                    </div>
                  )}
                </td>
                <td className="px-4 py-3 font-mono text-[11px]">{d.access_status}</td>
                <td className="px-4 py-3">{d.pathology_labels_available ? "Documented" : "None"}</td>
                <td className="tnum px-4 py-3 font-mono">{d.sample_count || "—"}</td>
                <td className="px-4 py-3 font-mono text-[11px]" style={{ color: "var(--ink-secondary)" }}>
                  {d.split_strategy}
                </td>
                <td className="px-4 py-3">
                  {d.source_url ? (
                    <a
                      href={d.source_url}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 hover:underline"
                      style={{ color: "var(--accent-primary)" }}
                    >
                      <span>Link</span>
                      <ExternalLink className="h-3 w-3" aria-hidden="true" />
                    </a>
                  ) : (
                    "—"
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

import { Download } from "lucide-react";
import { assetUrl } from "../../lib/api";
import type { ReportItem } from "../../types/domain";

interface ReportsPageProps {
  reports: ReportItem[];
}

export function ReportsPage({ reports }: ReportsPageProps) {
  return (
    <div className="mx-auto flex max-w-5xl flex-col gap-5">
      <div>
        <div className="eyebrow">Evidence-Linked Exports</div>
        <h1 className="heading-page">Research Reports</h1>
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
              <th className="px-4 py-2.5 font-medium">Report ID</th>
              <th className="px-4 py-2.5 font-medium">Analysis ID</th>
              <th className="px-4 py-2.5 font-medium">Format</th>
              <th className="px-4 py-2.5 font-medium">Generated</th>
              <th className="px-4 py-2.5 font-medium">Download</th>
            </tr>
          </thead>
          <tbody>
            {reports.length === 0 ? (
              <tr>
                <td colSpan={5} className="px-4 py-8 text-center" style={{ color: "var(--ink-secondary)" }}>
                  No exported reports yet. Export a PDF or CSV from the Analyze workspace.
                </td>
              </tr>
            ) : (
              reports.map((r) => (
                <tr key={r.id} className="border-b" style={{ borderColor: "var(--border-subtle)" }}>
                  <td className="px-4 py-2.5 font-mono">{r.id}</td>
                  <td className="px-4 py-2.5 font-mono">{r.analysis_id}</td>
                  <td className="px-4 py-2.5 uppercase">{r.format}</td>
                  <td className="tnum px-4 py-2.5" style={{ color: "var(--ink-secondary)" }}>
                    {new Date(r.created_at).toLocaleString()}
                  </td>
                  <td className="px-4 py-2.5">
                    <a
                      href={assetUrl(r.download_url)}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 font-medium hover:underline"
                      style={{ color: "var(--accent-primary)" }}
                    >
                      <Download className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>{r.filename}</span>
                    </a>
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}

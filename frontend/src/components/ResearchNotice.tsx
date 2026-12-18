import { AlertTriangle } from "lucide-react";

interface ResearchNoticeProps {
  compact?: boolean;
}

export function ResearchNotice({ compact = false }: ResearchNoticeProps) {
  return (
    <div
      role="note"
      style={{
        backgroundColor: "var(--notice-bg)",
        borderColor: "var(--notice-border)",
        color: "var(--notice-ink)",
      }}
      className={`flex items-start gap-2.5 rounded-md border ${
        compact ? "px-3 py-2 text-xs" : "px-3.5 py-2.5 text-[13px]"
      }`}
    >
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
      <p className="m-0 leading-snug">
        <strong>Research output only — not a diagnosis.</strong> Review with qualified clinical experts.
      </p>
    </div>
  );
}

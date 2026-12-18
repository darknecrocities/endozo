import type { ReactNode } from "react";
import {
  Activity,
  Box,
  Database,
  FileText,
  FlaskConical,
  Menu,
  ScanSearch,
  Settings,
  X,
} from "lucide-react";
import { useState } from "react";
import type { Health, NavSection } from "../types/domain";
import { EndozoLogo } from "./EndozoLogo";

interface AppShellProps {
  activeSection: NavSection;
  onNavigate: (section: NavSection) => void;
  health?: Health;
  children: ReactNode;
}

const NAV_ITEMS: Array<{ id: NavSection; label: string; icon: typeof Activity }> = [
  { id: "overview", label: "Overview", icon: Activity },
  { id: "analyze", label: "Analyze", icon: ScanSearch },
  { id: "datasets", label: "Datasets", icon: Database },
  { id: "experiments", label: "Experiments", icon: FlaskConical },
  { id: "models", label: "Models", icon: Box },
  { id: "reports", label: "Reports", icon: FileText },
  { id: "settings", label: "Settings", icon: Settings },
];

export function AppShell({ activeSection, onNavigate, health, children }: AppShellProps) {
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  const handleSelect = (id: NavSection) => {
    const run = () => {
      onNavigate(id);
      setMobileNavOpen(false);
    };
    if (typeof document !== "undefined" && "startViewTransition" in document) {
      (document as Document & { startViewTransition: (cb: () => void) => void }).startViewTransition(run);
    } else {
      run();
    }
  };

  return (
    <div className="flex min-h-screen flex-col" style={{ backgroundColor: "var(--surface-canvas)" }}>
      <header
        className="sticky top-0 z-30 flex h-14 items-center justify-between border-b px-4 lg:px-6"
        style={{ backgroundColor: "var(--surface-panel)", borderColor: "var(--border-subtle)" }}
      >
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={() => setMobileNavOpen((prev) => !prev)}
            className="tactile-btn inline-flex items-center justify-center rounded-md border px-2 lg:hidden"
            style={{ borderColor: "var(--border-subtle)", color: "var(--ink-primary)" }}
            aria-label="Toggle navigation"
          >
            {mobileNavOpen ? <X className="h-4 w-4" aria-hidden="true" /> : <Menu className="h-4 w-4" aria-hidden="true" />}
          </button>
          <div className="flex items-center gap-2.5" style={{ color: "var(--ink-primary)" }}>
            <EndozoLogo size={22} />
            <span className="text-[15px] font-semibold tracking-tight">Endozo</span>
          </div>
          <span
            className="rounded border px-2 py-0.5 text-[11px] font-medium uppercase tracking-wider"
            style={{
              backgroundColor: "var(--surface-muted)",
              borderColor: "var(--border-subtle)",
              color: "var(--ink-secondary)",
            }}
          >
            Research
          </span>
        </div>

        <div className="flex items-center gap-4 text-xs" style={{ color: "var(--ink-secondary)" }}>
          <span className="hidden items-center gap-1.5 sm:inline-flex">
            <span
              className="h-2 w-2 rounded-full"
              style={{
                backgroundColor:
                  health?.status === "ok" ? "var(--status-ready)" : "var(--status-warn)",
              }}
            />
            API {health ? "Online" : "Connecting"}
          </span>
          <span className="hidden font-mono text-[11px] md:inline">
            {health?.active_model_id ?? "No active model"}
          </span>
        </div>
      </header>

      <div className="flex flex-1">
        <aside
          className={`${
            mobileNavOpen ? "fixed inset-y-14 left-0 z-20 block w-56 shadow-lg" : "hidden"
          } border-r px-3 py-4 lg:static lg:block lg:w-52 lg:shrink-0 lg:shadow-none`}
          style={{ backgroundColor: "var(--surface-panel)", borderColor: "var(--border-subtle)" }}
        >
          <nav aria-label="Primary" className="flex flex-col gap-1">
            {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
              const active = activeSection === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => handleSelect(id)}
                  className="tactile-btn flex w-full items-center gap-2.5 rounded-md px-3 text-left text-[13.5px] font-medium"
                  style={{
                    backgroundColor: active ? "var(--accent-soft)" : "transparent",
                    color: active ? "var(--accent-primary)" : "var(--ink-secondary)",
                  }}
                >
                  <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                  <span>{label}</span>
                </button>
              );
            })}
          </nav>

          <div
            className="mt-8 rounded-md border p-3 text-[11.5px] leading-relaxed"
            style={{
              backgroundColor: "var(--surface-muted)",
              borderColor: "var(--border-subtle)",
              color: "var(--ink-secondary)",
            }}
          >
            <div className="eyebrow mb-1">Environment</div>
            <div className="font-mono text-[11px]">{health?.accelerator ?? "detecting..."}</div>
            <div className="mt-1">
              Checkpoint:{" "}
              <strong style={{ color: "var(--ink-primary)" }}>
                {health?.active_model_status === "ready" ? "Installed" : "Pending Colab"}
              </strong>
            </div>
          </div>
        </aside>

        <main className="workspace-container flex-1 overflow-x-hidden p-4 lg:p-6">
          {children}
        </main>
      </div>
    </div>
  );
}

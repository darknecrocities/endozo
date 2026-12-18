import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Save } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../../lib/api";
import type { AppSettings } from "../../types/domain";

interface SettingsPageProps {
  settings?: AppSettings;
}

export function SettingsPage({ settings }: SettingsPageProps) {
  const qc = useQueryClient();
  const [threshold, setThreshold] = useState(0.55);
  const [opacity, setOpacity] = useState(0.45);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);

  useEffect(() => {
    if (settings) {
      setThreshold(settings.abstention_threshold);
      setOpacity(settings.default_overlay_opacity);
    }
  }, [settings]);

  const saveMutation = useMutation({
    mutationFn: () =>
      api.updateSettings({
        abstention_threshold: threshold,
        default_overlay_opacity: opacity,
      }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["settings"] });
      setSavedNotice("Settings persisted to SQLite.");
    },
  });

  return (
    <div className="mx-auto flex max-w-3xl flex-col gap-5">
      <div>
        <div className="eyebrow">Application Configuration</div>
        <h1 className="heading-page">Settings</h1>
      </div>

      <div className="panel-surface flex flex-col gap-5 p-5">
        <div>
          <label htmlFor="abstention-range" className="eyebrow block">
            Uncertainty Abstention Threshold ({(threshold * 100).toFixed(0)}%)
          </label>
          <p className="mt-1 text-xs" style={{ color: "var(--ink-secondary)" }}>
            Predictions with calibrated confidence below this value are flagged for abstention.
          </p>
          <input
            id="abstention-range"
            type="range"
            min={0.1}
            max={0.9}
            step={0.05}
            value={threshold}
            onChange={(e) => setThreshold(Number(e.target.value))}
            className="mt-2 w-full accent-[var(--accent-primary)]"
          />
        </div>

        <div>
          <label htmlFor="opacity-range" className="eyebrow block">
            Default Segmentation Overlay Opacity ({Math.round(opacity * 100)}%)
          </label>
          <input
            id="opacity-range"
            type="range"
            min={0.1}
            max={1}
            step={0.05}
            value={opacity}
            onChange={(e) => setOpacity(Number(e.target.value))}
            className="mt-2 w-full accent-[var(--accent-primary)]"
          />
        </div>

        <div
          className="grid grid-cols-1 gap-2 border-t pt-4 text-xs sm:grid-cols-2"
          style={{ borderColor: "var(--border-subtle)", color: "var(--ink-secondary)" }}
        >
          <div>
            Artifact Store: <span className="font-mono">{settings?.artifacts_dir ?? "—"}</span>
          </div>
          <div>
            Version: <span className="font-mono">{settings?.app_version ?? "—"}</span>
          </div>
        </div>

        <div className="flex items-center justify-between">
          <span className="text-xs" style={{ color: "var(--status-ready)" }}>
            {savedNotice ?? ""}
          </span>
          <button
            type="button"
            disabled={saveMutation.isPending}
            onClick={() => saveMutation.mutate()}
            className="tactile-btn inline-flex items-center gap-1.5 rounded-md px-4 text-xs font-medium text-white"
            style={{ backgroundColor: "var(--accent-primary)" }}
          >
            <Save className="h-3.5 w-3.5" aria-hidden="true" />
            <span>{saveMutation.isPending ? "Saving..." : "Save Configuration"}</span>
          </button>
        </div>
      </div>
    </div>
  );
}

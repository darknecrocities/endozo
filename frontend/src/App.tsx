import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { AppShell } from "./components/AppShell";
import { AnalyzePage } from "./features/analysis/AnalyzePage";
import { DatasetsPage } from "./features/datasets/DatasetsPage";
import { ExperimentsPage } from "./features/experiments/ExperimentsPage";
import { ModelsPage } from "./features/models/ModelsPage";
import { OverviewPage } from "./features/overview/OverviewPage";
import { ReportsPage } from "./features/reports/ReportsPage";
import { SettingsPage } from "./features/settings/SettingsPage";
import { api } from "./lib/api";
import type { NavSection } from "./types/domain";

export function App() {
  const [section, setSection] = useState<NavSection>("overview");
  const [selectedAnalysisId, setSelectedAnalysisId] = useState<string | null>(null);

  const healthQuery = useQuery({ queryKey: ["health"], queryFn: api.getHealth, refetchInterval: 15000 });
  const analysesQuery = useQuery({ queryKey: ["analyses"], queryFn: api.listAnalyses });
  const datasetsQuery = useQuery({ queryKey: ["datasets"], queryFn: api.listDatasets });
  const modelsQuery = useQuery({ queryKey: ["models"], queryFn: api.listModels });
  const experimentsQuery = useQuery({ queryKey: ["experiments"], queryFn: api.listExperiments });
  const reportsQuery = useQuery({ queryKey: ["reports"], queryFn: api.listReports });
  const settingsQuery = useQuery({ queryKey: ["settings"], queryFn: api.getSettings });

  const openAnalysis = (id: string) => {
    setSelectedAnalysisId(id);
    setSection("analyze");
  };

  return (
    <AppShell activeSection={section} onNavigate={setSection} health={healthQuery.data}>
      {section === "overview" && (
        <OverviewPage
          health={healthQuery.data}
          analyses={analysesQuery.data ?? []}
          experiments={experimentsQuery.data ?? []}
          onNavigate={setSection}
          onOpenAnalysis={openAnalysis}
        />
      )}
      {section === "analyze" && (
        <AnalyzePage
          analyses={analysesQuery.data ?? []}
          models={modelsQuery.data ?? []}
          selectedAnalysisId={selectedAnalysisId}
          onSelectAnalysis={setSelectedAnalysisId}
          defaultOpacity={settingsQuery.data?.default_overlay_opacity ?? 0.45}
        />
      )}
      {section === "datasets" && <DatasetsPage datasets={datasetsQuery.data ?? []} />}
      {section === "experiments" && <ExperimentsPage experiments={experimentsQuery.data ?? []} />}
      {section === "models" && <ModelsPage models={modelsQuery.data ?? []} />}
      {section === "reports" && <ReportsPage reports={reportsQuery.data ?? []} />}
      {section === "settings" && <SettingsPage settings={settingsQuery.data} />}
    </AppShell>
  );
}

export default App;

import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ResearchNotice } from "../components/ResearchNotice";
import { ResultsPanel } from "../features/analysis/ResultsPanel";

describe("Endozo scientific UI invariants", () => {
  it("renders mandatory research-only disclaimer", () => {
    render(<ResearchNotice />);
    expect(screen.getByText(/Research output only — not a diagnosis/i)).toBeInTheDocument();
  });

  it("renders honest empty state in ResultsPanel when no analysis is active", () => {
    render(<ResultsPanel analysis={null} />);
    expect(screen.getByText(/Run inference on an uploaded image/i)).toBeInTheDocument();
  });
});

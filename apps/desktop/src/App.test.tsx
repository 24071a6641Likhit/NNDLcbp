import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import App from "./App";
vi.mock("@tauri-apps/api/core", () => ({
  invoke: () => Promise.reject(Error("Backend unavailable")),
}));
describe("InspectAI", () => {
  it("reports a failed connection and disables imports", async () => {
    render(<App />);
    expect(await screen.findByRole("alert")).toHaveTextContent("Backend unavailable");
    expect(screen.getByRole("button", { name: "Import images" })).toBeDisabled();
    expect(screen.getByText(/Manual review only/)).toBeVisible();
  });
});

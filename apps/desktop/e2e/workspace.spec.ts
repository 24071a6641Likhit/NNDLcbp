import { test, expect } from "@playwright/test";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
test("sample, batch, review, correction and durable history", async ({ page }, testInfo) => {
  const dir = mkdtempSync(path.join(tmpdir(), "inspectai-test-"));
  const backend = spawn("../../.venv-desktop/Scripts/python.exe", ["../../backend/station.py"], {
    env: { ...process.env, INSPECTAI_HOME: dir },
    stdio: ["pipe", "pipe", "inherit"],
  });
  try {
    const [data] = await once(backend.stdout, "data");
    await page.addInitScript(
      (session) => Object.assign(window, { __TAURI_INTERNALS__: { invoke: async () => session } }),
      JSON.parse(data.toString()),
    );
    await page.setViewportSize({ width: 1360, height: 850 });
    await page.goto("http://localhost:1420");
    const button = (name: string) => page.getByRole("button", { name, exact: true });
    await expect(page.locator(".photo img")).toBeVisible({ timeout: 15000 });
    await expect(page.locator(".thumbs img").first()).toHaveCSS("filter", "none");
    await page.waitForFunction(() => document.querySelector("img")?.complete);
    await page.screenshot({ path: testInfo.outputPath("workspace.png") });
    await page.locator(".matrix i").nth(100).hover();
    await expect(page.locator(".patchFrame")).toBeVisible();
    await page.keyboard.press("ArrowDown");
    await expect(page.locator(".identity h1")).toHaveText("Screw");
    await page.keyboard.press("ArrowUp");
    await expect(page.locator(".identity h1")).toHaveText("Metal nut");
    await button("Heatmap").click();
    await expect(page.locator(".photo img")).toHaveCount(2);
    await button("Split").click();
    await expect(page.getByLabel("Split position")).toBeVisible();
    await page.setViewportSize({ width: 1024, height: 700 });
    await page.screenshot({ path: testInfo.outputPath("small.png") });
    await expect(page.locator("body")).toHaveJSProperty("scrollWidth", 1024);
    const sample = "../../datasets_raw/mvtec_ad/metal_nut/train/good/019.png";
    await page.locator("input[type=file]").setInputFiles([sample, sample]);
    await page.locator("select").selectOption("metal_nut");
    await button("Run inspection").click();
    await button("Record review").click();
    await page.getByLabel("Operator ID").fill("Test");
    await page.getByLabel("Decision").selectOption("Accept");
    await page.getByLabel("Reason").fill("Test only");
    await button("Save review").click();
    await button("View review").click();
    await page.getByLabel("Decision").selectOption("Reject");
    await page.getByLabel("Reason").fill("Correction");
    await button("Save review").click();
    await expect(page.locator("aside").getByText("Reject", { exact: true })).toBeVisible();
    await button("Next pending").click();
    await expect(button("Record review")).toBeVisible();
    await page.reload();
    await expect(button("Record review")).toBeVisible();
    await page.getByRole("button", { name: /Review queue/ }).click();
    await expect(page.locator("button.row")).toHaveCount(1);
    await button("History").click();
    await expect(page.locator("button.row")).toHaveCount(2);
    await page.getByLabel("Search").fill("Reject");
    await expect(page.locator("button.row")).toHaveCount(1);
    const download = page.waitForEvent("download");
    await button("Export CSV").click();
    expect((await download).suggestedFilename()).toContain(".csv");
  } finally {
    backend.stdin.end();
    rmSync(dir, { recursive: true, force: true });
  }
});

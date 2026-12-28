import { defineConfig } from "@playwright/test";

export default defineConfig({
  webServer: { command: "npm run dev", url: "http://localhost:1420", reuseExistingServer: false },
  testDir: "./e2e",
  use: {
    baseURL: "http://127.0.0.1:1420",
    headless: true,
  },
  projects: [
    {
      name: "chromium",
      use: { browserName: "chromium" },
    },
  ],
});

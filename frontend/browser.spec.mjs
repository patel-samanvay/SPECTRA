import { test, expect } from "@playwright/test";
test.use({
  channel: process.env.SPECTRA_BROWSER || "msedge",
  viewport: { width: 1440, height: 960 },
});
test("Recorded workspace", async ({ page }) => {
  test.setTimeout(120000);
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto(process.env.SPECTRA_URL || "http://127.0.0.1:8766");
  const nav = (name) =>
    page.locator("nav").getByText(name, { exact: true }).click();
  const snap = async (name) => {
    await page.waitForTimeout(800);
    await page.screenshot({ path: "../results/screenshots/" + name + ".png" });
  };
  await expect(page.getByText(/2,?29,837/)).toBeVisible({ timeout: 15000 });
  await expect(
    page.getByRole("img", { name: "Interactive data chart" }).first(),
  ).toBeVisible();
  await snap("overview");
  await nav("Dataset explorer");
  await expect(page.getByText("Audit metadata")).toBeVisible();
  await nav("Signal laboratory");
  await expect(
    page.getByRole("img", { name: "Interactive data chart" }),
  ).toHaveCount(4);
  await snap("signals");
  await nav("Occupancy estimation");
  await page.locator("select").last().selectOption("10");
  await page.getByRole("button", { name: "Play", exact: true }).click();
  await expect(page.getByText("Prediction history")).toBeVisible({
    timeout: 20000,
  });
  await page.waitForTimeout(1600);
  await page.getByRole("button", { name: "Pause" }).click();
  await expect(page.getByRole("button", { name: "Resume" })).toBeVisible();
  await snap("replay");
  await page.locator("[aria-label=Seek]").press("ArrowRight");
  await page.getByRole("button", { name: "Resume" }).click();
  await page.getByRole("button", { name: "Restart" }).click();
  await expect(page.getByText("Ready", { exact: true })).toBeVisible();
  await nav("Model training");
  await expect(page.getByText("Start training")).toBeVisible();
  await nav("Model comparison");
  await expect(page.locator("tbody tr").first()).toBeVisible();
  await nav("Cross-room analysis");
  await expect(
    page.getByRole("img", { name: "Interactive data chart" }),
  ).toHaveCount(2);
  await nav("Explainability");
  await expect(page.locator(".feature")).toHaveCount(12);
  await nav("Experiment history");
  await page.getByText("Reproduce", { exact: true }).first().click();
  await expect(page.getByText("Start training")).toBeVisible();
  await nav("Export center");
  const link = page.getByText("Download", { exact: true }).first();
  await expect(link).toBeVisible();
  const download = page.waitForEvent("download");
  await link.click();
  expect((await download).suggestedFilename()).toBeTruthy();
  await page.setViewportSize({ width: 390, height: 850 });
  await page.getByRole("button", { name: "Toggle navigation" }).click();
  await nav("Overview");
  await expect(page.getByText(/2,?29,837/)).toBeVisible();
  await snap("mobile");
  expect(errors).toEqual([]);
});

// @vitest-environment jsdom
import { test, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { Tabs, Stats, Select, download } from "./ui";
test("signal controls and measured stats", () => {
  const on = vi.fn();
  render(
    <>
      <Stats rows={[["Packets", "229,837", "Complete"]]} />
      <Tabs value="CSI" items={["RSSI", "CSI"]} on={on} />
      <Select label="Room" options={["A", "B"]} value="A" on={on} />
    </>,
  );
  fireEvent.click(screen.getByText("RSSI"));
  expect(on).toHaveBeenCalledWith("RSSI");
  fireEvent.change(screen.getByRole("combobox"), { target: { value: "B" } });
  expect(on).toHaveBeenCalledWith("B");
  expect(screen.getByText("229,837")).toBeTruthy();
  expect(download("models/a b")).toContain("a%20b");
});

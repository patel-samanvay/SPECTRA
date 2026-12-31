import { useEffect, useRef, useState, ReactNode } from "react";
import { init, use, graphic } from "echarts/core";
import { CanvasRenderer } from "echarts/renderers";
import { LineChart, BarChart, HeatmapChart } from "echarts/charts";
import {
  TooltipComponent,
  GridComponent,
  LegendComponent,
  VisualMapComponent,
  DataZoomComponent,
} from "echarts/components";
use([
  CanvasRenderer,
  LineChart,
  BarChart,
  HeatmapChart,
  TooltipComponent,
  GridComponent,
  LegendComponent,
  VisualMapComponent,
  DataZoomComponent,
]);
export type Row = Record<string, any>;
export const modes = ["RSSI", "CSI", "Hybrid"],
  colors = ["#38dceb", "#aa91ff", "#3ed7a9", "#ffb679"];
export const fmt = (x: number, n = 2) => Number(x).toFixed(n);
export const pct = (x: number) => fmt(100 * x, 1) + "%";
export const download = (file: string) =>
  "/api/export?file=" + encodeURIComponent(file);
export const labels: Row = {
  Extra: "Extra Trees",
  ExtraReg: "Extra Trees regressor",
  Forest: "Random forest",
  ForestReg: "Random forest regressor",
  Linear: "Linear regression",
  Logistic: "Logistic regression",
  Ridge: "Ridge regression",
  Mean: "Mean baseline",
  Dummy: "Prior baseline",
  Tree: "Decision tree",
  Late: "Late fusion",
  Dual: "Dual branch",
};
export function title(r: Row) {
  return labels[r.algorithm] || r.algorithm;
}
export async function request(url: string, post?: any) {
  const res = await fetch(
    "/api/" + url,
    post
      ? {
          method: "POST",
          body: JSON.stringify(post),
          headers: { "Content-Type": "application/json" },
        }
      : {},
  );
  const v = await res.json();
  if (!res.ok)
    throw Error(typeof v.detail === "string" ? v.detail : "Check input values");
  return v;
}
export function useApi(url: string) {
  const [v, set] = useState<any>(null),
    [error, fail] = useState("");
  useEffect(() => {
    let valid = true;
    fail("");
    if (!url.startsWith("models?")) set(null);
    request(url)
      .then((x) => valid && set(x))
      .catch((e) => valid && fail(e.message));
    return () => {
      valid = false;
    };
  }, [url]);
  return { v, error };
}
export function Status({ error }: { error?: string }) {
  return (
    <div className={"status " + (error ? "bad" : "")}>
      {error || "Loading measurements…"}
    </div>
  );
}
export function Select({
  label,
  value,
  options,
  on,
}: {
  label: string;
  value: any;
  options: any[];
  on: (s: string) => void;
}) {
  return (
    <label>
      {label}
      <select value={value} onChange={(e) => on(e.target.value)}>
        {options.map((x) =>
          Array.isArray(x) ? (
            <option key={x[0]} value={x[0]}>
              {x[1]}
            </option>
          ) : (
            <option key={x}>{x}</option>
          ),
        )}
      </select>
    </label>
  );
}
export function Tabs({
  items,
  value,
  on,
}: {
  items: string[];
  value: string;
  on: (s: string) => void;
}) {
  return (
    <div className="tabs">
      {items.map((k) => (
        <button key={k} aria-pressed={value === k} onClick={() => on(k)}>
          {k}
        </button>
      ))}
    </div>
  );
}
export function Panel({
  heading,
  children,
  action,
  sub,
  cls = "",
}: {
  heading: string;
  children: ReactNode;
  action?: ReactNode;
  sub?: string;
  cls?: string;
}) {
  return (
    <section className={cls}>
      <div className="heading">
        <div>
          <h2>{heading}</h2>
          {sub && <small>{sub}</small>}
        </div>
        {action}
      </div>
      {children}
    </section>
  );
}
export function Chart({
  options,
  height = 260,
}: {
  options: Row;
  height?: number;
}) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = ref.current!,
      chart = init(el, undefined, { renderer: "canvas" });
    const obs = new ResizeObserver(() => chart.resize());
    obs.observe(el);
    chart.setOption({
      animationDuration: 350,
      color: colors,
      textStyle: { color: "#9caec4", fontFamily: "Segoe UI" },
      grid: { left: 48, right: 18, bottom: 36, top: 30 },
      tooltip: {
        trigger: "axis",
        backgroundColor: "#101f32",
        textStyle: { color: "#e5f2ff" },
        borderColor: "#334861",
        confine: true,
      },
      ...options,
    });
    return () => {
      obs.disconnect();
      chart.dispose();
    };
  }, [options]);
  return (
    <div
      ref={ref}
      style={{ height, width: "100%", minWidth: 0 }}
      role="img"
      aria-label="Interactive data chart"
    />
  );
}
export const axis = {
  splitLine: { lineStyle: { color: "#233045", type: "dashed" } },
  axisLine: { lineStyle: { color: "#344259" } },
  axisLabel: { color: "#90a4be" },
};
export function Trace({
  t,
  lines,
  names,
  unit = "",
  height = 270,
  zoom = false,
  fill = false,
}: {
  t: number[];
  lines: number[][];
  names: string[];
  unit?: string;
  height?: number;
  zoom?: boolean;
  fill?: boolean;
}) {
  return (
    <Chart
      height={height}
      options={{
        legend: {
          left: 30,
          top: 2,
          textStyle: { color: "#b2c4d8" },
          icon: "roundRect",
          itemHeight: 3,
          itemWidth: 15,
          itemGap: 18,
        },
        grid: { left: 55, right: 20, bottom: zoom ? 54 : 32, top: 48 },
        dataZoom: zoom
          ? [
              { type: "inside" },
              { type: "slider", height: 16, bottom: 5, borderColor: "#2a3f56" },
            ]
          : [],
        xAxis: {
          ...axis,
          type: "value",
          min: "dataMin",
          max: "dataMax",
          axisLabel: {
            ...axis.axisLabel,
            formatter: (v: number) => +fmt(v, 2) + unit,
          },
        },
        yAxis: { ...axis, type: "value", scale: true },
        series: lines.map((x, k) => ({
          name: names[k],
          type: "line",
          showSymbol: t.length === 1,
          lineStyle: { width: 1.6 },
          areaStyle: fill
            ? {
                color: new graphic.LinearGradient(0, 0, 0, 1, [
                  { offset: 0, color: colors[k] + "55" },
                  { offset: 1, color: colors[k] + "00" },
                ]),
              }
            : undefined,
          data: x.map((v, i) => [t[i], v]),
        })),
      }}
    />
  );
}
export function Heat({
  data,
  x,
  y,
}: {
  data: number[][];
  x: string[];
  y: string[];
}) {
  const vals = data.flatMap((r, i) => r.map((v, j) => [j, i, v]));
  return (
    <Chart
      height={320}
      options={{
        tooltip: {
          position: "top",
          formatter: (p: Row) =>
            x[p.value[0]] + " · " + y[p.value[1]] + " · " + fmt(p.value[2], 3),
        },
        grid: { top: 15, right: 20, left: 55, bottom: 70 },
        visualMap: {
          min: Math.min(...vals.map((x) => x[2])),
          max: Math.max(...vals.map((x) => x[2])),
          orient: "horizontal",
          left: "center",
          bottom: 0,
          inRange: {
            color: ["#141e39", "#5641ab", "#248bab", "#36ecd0", "#e4ffa7"],
          },
        },
        xAxis: { type: "category", data: x, axisLabel: { hideOverlap: true } },
        yAxis: { type: "category", data: y },
        series: [{ type: "heatmap", data: vals, progressive: 0 }],
      }}
    />
  );
}
export function Tag({ mode }: { mode: string }) {
  return <span className={"tag " + mode}>{mode}</span>;
}
export function Stats({ rows }: { rows: any[][] }) {
  return (
    <div className="stats">
      {rows.map(([k, v, s, Icon]) => (
        <section key={k}>
          <div className="row">
            <span>{k}</span>
            {Icon && <Icon size={18} />}
          </div>
          <strong>{v}</strong>
          <small>{s}</small>
        </section>
      ))}
    </div>
  );
}

import { useState, useEffect } from "react";
import {
  LayoutDashboard,
  Database,
  Activity,
  Radio,
  Blocks,
  ChartNoAxesCombined,
  ScanLine,
  AudioLines,
  History,
  Download,
  Play,
  ChevronRight,
  ArrowUpRight,
  Layers3,
  Cpu,
  Menu,
  Wifi,
  Box,
} from "lucide-react";
import {
  Row,
  Panel,
  Select,
  Tabs,
  Tag,
  Stats,
  Trace,
  Heat,
  Chart,
  axis,
  fmt,
  pct,
  useApi,
  Status,
  modes,
  title,
  download,
  colors,
} from "./ui";
import { Replay, Training, Experiments, Exports } from "./workflows";
const pages = [
  "Overview",
  "Dataset explorer",
  "Signal laboratory",
  "Occupancy estimation",
  "Model training",
  "Model comparison",
  "Cross-room analysis",
  "Explainability",
  "Experiment history",
  "Export center",
];
const icons = [
  LayoutDashboard,
  Database,
  AudioLines,
  Radio,
  Blocks,
  ChartNoAxesCombined,
  ScanLine,
  Activity,
  History,
  Download,
];
const subtitles = [
  "Device-free occupancy estimation from recorded Wi-Fi signals.",
  "Inspect packet integrity and antenna configurations.",
  "Explore recorded measurements and window filters.",
  "Replay held-out recordings with a trained model.",
  "Configure and run three evaluation folds locally.",
  "Compare equally weighted room averages.",
  "Evaluate transfer to each unseen room.",
  "Inspect signal associations and individual model outputs.",
  "Inspect saved folds and reproduce configurations.",
  "Download local artifacts and experiment bundles.",
];
export default function App() {
  const [page, nav] = useState(0),
    [open, toggle] = useState(false),
    [revision, reload] = useState(0),
    [preset, edit] = useState<Row | null>(null);
  const a = useApi("dataset"),
    m = useApi("models?r=" + revision),
    f = useApi("features");
  const go = (k: number) => {
    nav(k);
    toggle(false);
    window.scrollTo(0, 0);
  };
  const data = a.v,
    db = m.v;
  const error = a.error || m.error || f.error;
  const p = { db, data, go, primary: f.v?.primary };
  const ready = data && db && f.v;
  return (
    <div className="shell">
      <aside className={open ? "open" : ""}>
        <div className="logo">
          <img src="/icon.svg" />
          SPECTRA
        </div>
        <nav>
          {pages.map((name, k) => {
            const Icon = icons[k];
            return (
              <div key={name}>
                {[0, 4, 8].includes(k) && (
                  <h4>
                    {k === 0 ? "Workspace" : k === 4 ? "Modeling" : "Resources"}
                  </h4>
                )}
                <button
                  className={page === k ? "active" : ""}
                  onClick={() => go(k)}
                >
                  <Icon size={18} />
                  {name}
                </button>
              </div>
            );
          })}
        </nav>
        <div className="foot">
          <Cpu size={17} />
          <div>
            Local workspace<small>Offline processing</small>
          </div>
        </div>
      </aside>
      <main>
        <header>
          <button
            className="mobile"
            aria-label="Toggle navigation"
            onClick={() => toggle(!open)}
          >
            <Menu />
          </button>
          <span className="crumb">
            Workspace <ChevronRight size={14} /> <b>{pages[page]}</b>
          </span>
          <span className="badge">
            <i /> Recorded data
          </span>
        </header>
        <article>
          <div className="title">
            <div>
              <h1>{page ? pages[page] : "Research overview"}</h1>
              <p>{subtitles[page]}</p>
            </div>
            {page === 0 && (
              <button className="primary" onClick={() => go(3)}>
                <Play size={15} fill="currentColor" />
                Open replay
              </button>
            )}
          </div>
          {!ready ? (
            <Status error={error} />
          ) : page === 0 ? (
            <Overview {...p} />
          ) : page === 1 || page === 2 ? (
            <Lab data={data} lab={page === 2} key={page} />
          ) : page === 3 ? (
            <Replay db={db} />
          ) : page === 4 ? (
            <Training
              db={db}
              preset={preset}
              refresh={() => reload(revision + 1)}
            />
          ) : page === 5 ? (
            <Comparison db={db} />
          ) : page === 6 ? (
            <Transfer db={db} />
          ) : page === 7 ? (
            <Explain />
          ) : page === 8 ? (
            <Experiments
              db={db}
              reproduce={(c: Row) => {
                edit(c);
                go(4);
              }}
            />
          ) : (
            <Exports />
          )}
        </article>
      </main>
    </div>
  );
}
function Overview({ db, data, primary, go }: Row) {
  const [mode, set] = useState("CSI"),
    [key, choose] = useState("C3");
  const { v, error } = useApi("signals/" + key + "?span=8");
  const groups: Row[] = db.groups.filter(
    (r: Row) => r.strategy === "loro" && r.profile === "standard",
  );
  const top = modes
    .map((m) => groups.find((r) => r.mode === m))
    .filter(Boolean) as Row[];
  const options = data.recordings
    .filter((i: Row) => i.label < 8)
    .map((i: Row) => [i.id, "Room " + i.room + " · " + i.label + "p"]);
  return (
    <>
      <Stats
        rows={[
          [
            "Recordings",
            data.recordings.length,
            "3 rooms · 2 supplementary",
            Database,
          ],
          [
            "CSI packets",
            data.complete.toLocaleString(),
            "30 subcarrier groups",
            Wifi,
          ],
          [
            "Primary windows",
            primary.toLocaleString(),
            "2 seconds · 0–7 people",
            Layers3,
          ],
          [
            "Trained models",
            db.runs.length,
            db.groups.length + " three-fold experiments",
            Box,
          ],
        ]}
      />
      <div className="split">
        <Panel
          heading="Signal preview"
          sub={
            mode === "CSI"
              ? "CSI amplitude · RX 1 / TX 1 · counts"
              : "RSSI by antenna · dBm"
          }
          action={<Tabs value={mode} on={set} items={["CSI", "RSSI"]} />}
        >
          {v ? (
            <Trace
              height={235}
              fill={mode === "CSI"}
              t={v.t}
              lines={(mode === "CSI" ? [4] : [0, 1, 2]).map((k) =>
                v.raw.map((r: number[]) => r[k]),
              )}
              names={
                mode === "CSI"
                  ? ["Subcarrier group 1"]
                  : ["RX A", "RX B", "RX C"]
              }
              unit="s"
            />
          ) : (
            <Status error={error} />
          )}
          <div className="row">
            <Select label="" value={key} on={choose} options={options} />
            <button className="link" onClick={() => go(2)}>
              Signal lab <ArrowUpRight size={15} />
            </button>
          </div>
        </Panel>
        <Panel
          heading="Cross-room error"
          sub="Mean absolute error · people"
          action={
            <button
              className="icon"
              aria-label="Analyze rooms"
              onClick={() => go(6)}
            >
              <ArrowUpRight size={18} />
            </button>
          }
        >
          {top.length ? (
            <>
              <div className="bars">
                {top.map((r, i) => (
                  <div key={r.group}>
                    <div className="row">
                      <b>{r.mode}</b>
                      <strong>{fmt(r.mae)}</strong>
                    </div>
                    <div className="track">
                      <div
                        style={{
                          width:
                            (r.mae / Math.max(2, ...top.map((x) => x.mae))) *
                              100 +
                            "%",
                          background: colors[i],
                        }}
                      />
                    </div>
                    <small>{title(r)}</small>
                  </div>
                ))}
              </div>
              <small>Lowest standard MAE by signal · lower is better</small>
            </>
          ) : (
            <p>Run the standard profile to compare rooms.</p>
          )}
        </Panel>
      </div>
      <Panel
        heading="Model leaderboard"
        sub="Standard profile · 2 s windows · leave-one-room-out"
        action={
          <button className="link" onClick={() => go(5)}>
            Compare all <ArrowUpRight size={15} />
          </button>
        }
      >
        <Ranking rows={groups.slice(0, 6)} />
      </Panel>
    </>
  );
}
function Ranking({ rows, detail = false }: { rows: Row[]; detail?: boolean }) {
  if (!rows.length) return <p>No matching models.</p>;
  return (
    <div className="scroll">
      <table>
        <thead>
          <tr>
            {[
              "Model",
              "Signal",
              "Method",
              "MAE",
              "RMSE",
              "Exact",
              "Within ±1",
              "Latency",
              ...(detail
                ? ["Macro F1", "Worst MAE", "Size", "Configuration", "Folds"]
                : []),
            ].map((v) => (
              <th key={v}>{v}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={r.group}>
              <td>
                <span className="rank">{String(i + 1).padStart(2, "0")}</span>
                {title(r)}
              </td>
              <td>
                <Tag mode={r.mode} />
              </td>
              <td>{r.kind}</td>
              <td className="accent">{fmt(r.mae, 3)}</td>
              <td>{fmt(r.rmse)}</td>
              <td>{pct(r.accuracy)}</td>
              <td>{pct(r.within1)}</td>
              <td>{fmt(r.latency)} ms</td>
              {detail && (
                <>
                  <td>{fmt(r.macro_f1, 3)}</td>
                  <td>{fmt(r.worst)}</td>
                  <td>{fmt(r.size_mb, 3)} MiB</td>
                  <td>
                    {r.profile} · {r.width}s · {r.method} · {r.subset} ·{" "}
                    {r.reduction} · {r.strategy}
                  </td>
                  <td>
                    {["A", "B", "C"].map((k) => (
                      <a
                        key={k}
                        href={"/api/evaluation/" + r.group + "-" + k}
                        target="_blank"
                        rel="noreferrer"
                      >
                        {k}{" "}
                      </a>
                    ))}
                  </td>
                </>
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
function Lab({ data, lab }: Row) {
  const [key, set] = useState("C3"),
    [rx, R] = useState("1"),
    [tx, T] = useState("1"),
    [sc, S] = useState("1"),
    [method, M] = useState("filtered"),
    [start, D] = useState(0),
    [span, P] = useState("8"),
    [size, Z] = useState("3");
  const item = data.recordings.find((i: Row) => i.id === key);
  const { v, error } = useApi(
    "signals/" +
      key +
      "?rx=" +
      rx +
      "&tx=" +
      tx +
      "&sc=" +
      sc +
      "&method=" +
      method +
      "&start=" +
      start +
      "&span=" +
      span +
      "&size=" +
      size,
  );
  const ids = data.recordings.filter((r: Row) => r.room === key[0]);
  const lines = (k: number) =>
    [v.raw, v.processed].map((x) => x.map((r: number[]) => r[k]));
  const choose = (s: string) => {
    set(s);
    D(0);
  };
  return (
    <>
      <div className="controls">
        <Select
          label="Room"
          value={key[0]}
          options={["A", "B", "C"]}
          on={(s) => choose(s + "0")}
        />
        <Select
          label="People"
          value={key[1]}
          options={ids.map((i: Row) => i.label)}
          on={(s) => choose(key[0] + s)}
        />
        {lab && (
          <>
            <Select label="RX" value={rx} on={R} options={[1, 2, 3]} />
            <Select label="TX" value={tx} on={T} options={[1, 2]} />
            <Select
              label="Group"
              value={sc}
              on={S}
              options={Array.from({ length: 30 }, (_, i) => i + 1)}
            />
            <Select
              label="Filter"
              value={method}
              on={M}
              options={["raw", "filtered", "smooth", "hampel", "normalized"]}
            />
            <Select
              label="Kernel"
              value={size}
              on={Z}
              options={[3, 5, 7, 9, 11]}
            />
            <Select
              label="Seconds"
              value={span}
              on={(s) => {
                P(s);
                D(0);
              }}
              options={[2, 5, 8, 15, 30]}
            />
            <label>
              Start · {start}s
              <input
                type="range"
                value={start}
                max={Math.floor(item.duration - Number(span))}
                onChange={(e) => D(+e.target.value)}
              />
            </label>
          </>
        )}
      </div>
      {item.label === 8 && (
        <p>Supplementary recording · excluded from all model fits</p>
      )}
      {!lab && (
        <Stats
          rows={[
            [
              "Packets",
              item.complete.toLocaleString(),
              JSON.stringify(item.configurations),
            ],
            [
              "Duration",
              fmt(item.duration) + " s",
              fmt(item.hz) + " Hz average",
            ],
            [
              "Discarded",
              item.discarded,
              item.trailing + " incomplete · " + item.malformed + " malformed",
            ],
            [
              "Counter gaps",
              item.missing_estimate,
              "Estimated missing packets",
            ],
          ]}
        />
      )}
      {!v ? (
        <Status error={error} />
      ) : (
        <>
          <div className="equal">
            <Panel
              heading={"RSSI · RX " + rx}
              sub={
                "dBm" +
                (method === "normalized" ? " · processed in z-scores" : "")
              }
            >
              <Trace
                t={v.t}
                lines={lines(+rx - 1)}
                names={["Raw", method]}
                zoom
                unit="s"
              />
            </Panel>
            <Panel
              heading={"CSI amplitude · group " + sc}
              sub={
                "RX " +
                rx +
                " / TX " +
                tx +
                " · counts" +
                (method === "normalized" ? " · processed in z-scores" : "")
              }
            >
              <Trace
                t={v.t}
                lines={lines(4)}
                names={["Raw", method]}
                zoom
                unit="s"
              />
            </Panel>
          </div>
          {lab && (
            <>
              <Panel
                heading="Subcarrier amplitude"
                sub="Rows are groups 1–30 · time in seconds · raw counts"
              >
                <Heat
                  x={v.t.map((n: number) => fmt(n, 3))}
                  y={Array.from({ length: 30 }, (_, i) => String(i + 1))}
                  data={Array.from({ length: 30 }, (_, k) =>
                    v.heat.map((h: number[]) => h[k]),
                  )}
                />
              </Panel>
              <Panel
                heading="Frequency spectrum"
                sub="Interpolated, Hann-windowed power · Hz · squared signal units"
              >
                {v.spectrum ? (
                  <Trace
                    t={v.spectrum.map((x: number[]) => x[0])}
                    lines={[1, 2].map((i) =>
                      v.spectrum.map((x: number[]) => x[i]),
                    )}
                    names={["RSSI", "CSI"]}
                  />
                ) : (
                  <p>Sampling gaps prevent a reliable spectrum.</p>
                )}
              </Panel>
            </>
          )}
        </>
      )}
      {!lab && (
        <Panel
          heading="Recordings"
          sub={"Room " + item.room + " · select a row to preview"}
        >
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  {[
                    "File",
                    "Packets",
                    "3×2",
                    "3×1",
                    "Mean Hz",
                    "Max gap (ms)",
                    "RSSI (dBm)",
                    "Trailing",
                  ].map((k) => (
                    <th key={k}>{k}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {ids.map((r: Row) => (
                  <tr key={r.id} className={r.id === key ? "selected" : ""}>
                    <td>
                      <button className="link" onClick={() => choose(r.id)}>
                        {r.label}p
                      </button>
                    </td>
                    <td>{r.complete}</td>
                    <td>{r.configurations["3x2"]}</td>
                    <td>{r.configurations["3x1"] || 0}</td>
                    <td>{fmt(r.hz)}</td>
                    <td>{fmt(r.max_gap_ms)}</td>
                    <td>{r.dbm.map((n: number) => fmt(n, 1)).join(" to ")}</td>
                    <td>{r.trailing}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <details>
            <summary>Audit metadata</summary>
            <pre>{JSON.stringify(item, null, 2)}</pre>
          </details>
        </Panel>
      )}
    </>
  );
}
function Comparison({ db }: Row) {
  const [mode, M] = useState("All"),
    [profile, P] = useState("standard"),
    [kind, K] = useState("All"),
    [sort, S] = useState("mae"),
    [family, F] = useState("All");
  const rows = db.groups
    .filter(
      (r: Row) =>
        (mode === "All" || r.mode === mode) &&
        (kind === "All" || r.kind === kind) &&
        (profile === "All" || r.profile === profile) &&
        (family === "All" ||
          db.deep.includes(r.algorithm) === (family === "Neural")),
    )
    .sort(
      (a: Row, b: Row) =>
        (["accuracy", "within1", "macro_f1"].includes(sort) ? -1 : 1) *
        (a[sort] - b[sort]),
    );
  return (
    <>
      <div className="controls">
        <Select
          label="Profile"
          value={profile}
          on={P}
          options={["standard", "quick", "full", "custom", "All"]}
        />
        <Select
          label="Signal"
          value={mode}
          on={M}
          options={["All", ...modes]}
        />
        <Select
          label="Method"
          value={kind}
          on={K}
          options={["All", "classification", "regression", "ordinal"]}
        />
        <Select
          label="Family"
          value={family}
          on={F}
          options={["All", "Classical", "Neural"]}
        />
        <Select
          label="Sort by"
          value={sort}
          on={S}
          options={[
            "mae",
            "rmse",
            "accuracy",
            "within1",
            "macro_f1",
            "latency",
            "worst",
            "size_mb",
          ]}
        />
      </div>
      <Panel
        heading={rows.length + " comparisons"}
        sub="Rounded counts · click a fold letter for all metrics"
      >
        <Ranking detail rows={rows} />
      </Panel>
    </>
  );
}
function Transfer({ db }: Row) {
  const [id, set] = useState(""),
    [room, R] = useState("C");
  const rows = db.groups.filter((x: Row) => x.strategy === "loro");
  const r =
    rows.find((x: Row) => x.group === id) ||
    rows.find(
      (x: Row) =>
        x.algorithm === "ExtraReg" &&
        x.mode === "Hybrid" &&
        x.profile === "standard",
    ) ||
    rows[0];
  const { v, error } = useApi("evaluation/" + r?.group + "-" + room);
  const levels = Array.from({ length: 8 }, (_, i) => String(i));
  if (!r) return <p>Train a model to inspect transfer.</p>;
  return (
    <>
      <div className="controls">
        <Select
          label="Experiment"
          value={r.group}
          on={set}
          options={rows.map((x: Row) => [
            x.group,
            title(x) +
              " · " +
              x.mode +
              " · " +
              x.width +
              "s · " +
              x.profile +
              " · " +
              x.group.slice(0, 5),
          ])}
        />
        <Select
          label="Held out"
          value={room}
          on={R}
          options={["A", "B", "C"]}
        />
      </div>
      <Stats
        rows={[
          ...["A", "B", "C"].map((k) => [
            "Test " + k,
            fmt(r[k]),
            "Train " + ["A", "B", "C"].filter((x) => x !== k).join(" + "),
          ]),
          ["Worst MAE", fmt(r.worst), "SD " + fmt(r.std)],
        ]}
      />
      {v ? (
        <div className="equal">
          <Panel
            heading="Confusion matrix"
            sub="Actual rows · predicted columns · normalized"
          >
            <Heat x={levels} y={levels} data={v.metrics.normalized} />
          </Panel>
          <Panel
            heading="Counting error by class"
            sub="Mean absolute error · people"
          >
            <Chart
              options={{
                xAxis: { ...axis, type: "category", data: levels },
                yAxis: { ...axis, type: "value" },
                series: [
                  { type: "bar", data: Object.values(v.metrics.by_level) },
                ],
              }}
            />
            <a href={download("results/runs/" + v.id + ".csv")}>
              Download signed errors
            </a>
          </Panel>
        </div>
      ) : (
        <Status error={error} />
      )}
      <Panel
        heading="Chronological comparison"
        sub="Extra Trees regression · 2 s · mean MAE across rooms"
      >
        {modes.map((k) => {
          const c = db.groups.find(
              (x: Row) =>
                x.mode === k && x.strategy === "chrono" && x.profile === "full",
            ),
            a = rows.find(
              (x: Row) =>
                x.algorithm === "ExtraReg" &&
                x.mode === k &&
                x.profile === "standard",
            );
          return c && a ? (
            <p className="row" key={k}>
              <Tag mode={k} />
              Within {fmt(c.mae)} · Cross {fmt(a.mae)} · Gap{" "}
              {fmt(a.mae - c.mae)}
            </p>
          ) : (
            <p key={k}>Run standard and full for {k} gaps.</p>
          );
        })}
      </Panel>
    </>
  );
}
function Explain() {
  const { v, error } = useApi("explain"),
    [room, R] = useState("C"),
    [kind, K] = useState("permutation");
  if (!v) return <Status error={error} />;
  const d = v[room],
    rows = d.names
      .map((n: string, i: number) => [n, d[kind][i]])
      .sort((a: any, b: any) => Math.abs(b[1]) - Math.abs(a[1]));
  const sum = (mode: string) =>
    rows.reduce(
      (acc: number, [n, x]: any[]) =>
        acc + (n.startsWith(mode) ? Math.abs(x) : 0),
      0,
    );
  return (
    <>
      <div className="controls">
        <Select
          label="Test room"
          value={room}
          on={R}
          options={["A", "B", "C"]}
        />
        <Select
          label="Attribution"
          value={kind}
          on={K}
          options={[
            ["permutation", "Permutation · Extra Trees regression"],
            ["tree", "Impurity · Extra Trees regression"],
            ["shap", "Mean |SHAP| · CatBoost"],
            ["local", "One prediction · CatBoost SHAP"],
          ]}
        />
      </div>
      <Panel
        heading="Signal contributions"
        sub="Share of absolute attribution · associations only"
      >
        {["RSSI", "CSI"].map((k) => (
          <p className="row" key={k}>
            <Tag mode={k} />
            {pct(sum(k) / (sum("CSI") + sum("RSSI")))}
          </p>
        ))}
      </Panel>
      <Panel
        heading="Leading features"
        sub={
          kind === "local"
            ? "Window " +
              d.example.window +
              " · actual " +
              d.example.actual +
              " · predicted " +
              d.example.prediction +
              " · base logit " +
              fmt(d.example.base) +
              " → " +
              fmt(d.example.logit)
            : kind === "permutation"
              ? "Change in counting MAE after shuffling"
              : kind === "tree"
                ? "Fraction of impurity reduction"
                : "First 64 held-out windows · mean absolute logit contribution across classes"
        }
      >
        {rows.slice(0, 12).map(([n, x]: any[]) => (
          <div className="feature" key={n}>
            <code>{n}</code>
            <div className="track">
              <div
                style={{
                  background: n.startsWith("CSI") ? colors[1] : colors[0],
                  width: pct(Math.abs(x / rows[0][1])),
                }}
              />
            </div>
            {fmt(x, 4)}
          </div>
        ))}
      </Panel>
    </>
  );
}

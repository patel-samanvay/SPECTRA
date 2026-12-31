import { useState, useEffect, useRef } from "react";
import { Play, Pause, RotateCcw, Download, Square } from "lucide-react";
import {
  Row,
  Panel,
  Select,
  Tabs,
  Tag,
  Stats,
  Trace,
  Chart,
  axis,
  fmt,
  pct,
  useApi,
  Status,
  modes,
  title,
  download,
  request,
  colors,
} from "./ui";
const widths = [0.5, 1, 2, 5, 10];
export function Replay({ db }: Row) {
  const [room, R] = useState("C"),
    [people, Y] = useState("3"),
    [mode, M] = useState("Hybrid"),
    [width, W] = useState("2"),
    [speed, S] = useState("1"),
    [group, G] = useState(""),
    [playing, play] = useState(false),
    [history, update] = useState<Row[]>([]),
    [error, fail] = useState(""),
    [seek, J] = useState(0);
  const options = db.groups.filter(
    (r: Row) => r.mode === mode && r.width === +width && r.strategy === "loro",
  );
  const chosen =
    options.find((r: Row) => r.group === group) ||
    options.find(
      (r: Row) => r.profile === "standard" && r.algorithm === "Extra",
    ) ||
    options[0];
  const id = chosen?.group,
    key = room + people;
  const frame = history.at(-1);
  const cursor = useRef(0),
    revision = useRef(0);
  useEffect(() => {
    revision.current++;
    play(false);
    update([]);
    cursor.current = 0;
    J(0);
    fail("");
  }, [key, id]);
  useEffect(() => {
    if (!playing || !id) return;
    const source = new EventSource(
      "/api/replay/" +
        id +
        "/" +
        key +
        "?speed=" +
        speed +
        "&index=" +
        cursor.current,
    );
    source.onmessage = (e) => {
      const x = JSON.parse(e.data);
      if (x.done) {
        source.close();
        play(false);
        return;
      }
      cursor.current = x.index + 1;
      J(x.index);
      update((h) => [...h, x]);
      if (x.index + 1 === x.total) {
        source.close();
        play(false);
      }
    };
    source.onerror = () => {
      source.close();
      play(false);
      fail("Replay interrupted. Check the model and connection, then resume.");
    };
    return () => source.close();
  }, [playing, id, key, speed]);
  function restart() {
    revision.current++;
    play(false);
    cursor.current = 0;
    J(0);
    update([]);
    fail("");
  }
  async function jump(i: number) {
    const version = ++revision.current;
    play(false);
    J(i);
    cursor.current = i + 1;
    try {
      const f = await request("predict/" + id + "/" + key + "/" + i);
      if (version !== revision.current) return;
      update([f]);
      fail("");
    } catch (e: any) {
      fail(e.message);
    }
  }
  const done = frame && frame.index + 1 >= frame.total;
  return (
    <>
      <div className="controls">
        <Select label="Room" options={["A", "B", "C"]} value={room} on={R} />
        <Select
          label="Recorded people"
          options={[0, 1, 2, 3, 4, 5, 6, 7]}
          value={people}
          on={Y}
        />
        <Select label="Signal" value={mode} on={M} options={modes} />
        <Select label="Window (s)" value={width} on={W} options={widths} />
        {id && (
          <Select
            label="Held-out model"
            value={id}
            on={G}
            options={options.map((r: Row) => [
              r.group,
              title(r) +
                " · " +
                r.profile +
                " · " +
                r.method +
                " · " +
                r.subset +
                " · " +
                r.reduction +
                " · " +
                r.group.slice(0, 5),
            ])}
          />
        )}
      </div>
      {!id ? (
        <p>No matching model. Train a model for this selection.</p>
      ) : (
        <>
          <div className="split">
            <Panel
              heading="Occupancy estimate"
              sub={
                "RECORDED DATA · Room " +
                room +
                " · " +
                people +
                "p · " +
                width +
                " s"
              }
              action={<Tag mode={mode} />}
            >
              <div className="score">
                <div>
                  <strong>{frame?.count ?? "–"}</strong>
                  <small>Predicted people</small>
                </div>
                <div>
                  <b>{people}</b>
                  <small>Recorded</small>
                </div>
                <div>
                  <b>{frame?.error ?? "–"}</b>
                  <small>Absolute error</small>
                </div>
              </div>
              <div className="controls">
                <button
                  className="primary"
                  onClick={() => {
                    revision.current++;
                    if (done) restart();
                    fail("");
                    play(!playing);
                  }}
                >
                  {playing ? <Pause size={16} /> : <Play size={16} />}
                  {playing
                    ? "Pause"
                    : done
                      ? "Play again"
                      : frame
                        ? "Resume"
                        : "Play"}
                </button>
                <button onClick={restart}>
                  <RotateCcw size={15} />
                  Restart
                </button>
                <Select
                  label=""
                  value={speed}
                  on={S}
                  options={widths.map((k) => [k, k + "×"])}
                />
                <small>
                  {frame
                    ? fmt(frame.end) + "s · " + (seek + 1) + " / " + frame.total
                    : playing
                      ? "Collecting first window…"
                      : "Ready"}
                </small>
              </div>
              <input
                aria-label="Seek"
                type="range"
                min="0"
                max={(frame?.total || 1) - 1}
                value={seek}
                disabled={!frame}
                onChange={(e) => jump(+e.target.value)}
              />
              {error && <p className="bad">{error}</p>}
            </Panel>
            <Panel
              heading="Inference details"
              sub={
                title(chosen) +
                " · trained on " +
                ["A", "B", "C"].filter((r) => r !== room).join(" + ")
              }
            >
              {[
                ["Packets", frame?.packets],
                ["Max interval", frame && fmt(frame.gap) + " ms"],
                ["Feature pipeline", frame && fmt(frame.feature) + " ms"],
                ["Inference", frame && fmt(frame.ms, 3) + " ms"],
                ["Raw output", frame && fmt(frame.raw)],
              ].map(([n, v]) => (
                <p className="row" key={n}>
                  {n}
                  <b>{v ?? "–"}</b>
                </p>
              ))}
            </Panel>
          </div>
          {frame && (
            <>
              <Panel
                heading="Prediction history"
                sub="Recorded time (s) · people"
              >
                <Trace
                  t={history.map((x) => x.end)}
                  lines={[
                    history.map((x) => x.count),
                    history.map((x) => x.actual),
                  ]}
                  names={["Predicted", "Recorded"]}
                  unit="s"
                />
              </Panel>
              <div className="equal">
                <Panel
                  heading="Latest signal"
                  sub={
                    mode === "CSI"
                      ? "Mean CSI amplitude · counts"
                      : "Aggregate RSSI · dBm"
                  }
                >
                  <Trace
                    t={frame.signal.map((r: number[]) => r[0])}
                    lines={[
                      frame.signal.map(
                        (r: number[]) => r[mode === "CSI" ? 2 : 1],
                      ),
                    ]}
                    names={[mode === "CSI" ? "CSI" : "RSSI"]}
                    unit="s"
                  />
                </Panel>
                <Panel
                  heading={
                    frame.probabilities
                      ? "Class scores"
                      : "Prediction distribution"
                  }
                  sub={
                    frame.probabilities
                      ? "Uncalibrated · people 0–7"
                      : "Replayed windows by predicted count"
                  }
                >
                  <Chart
                    options={{
                      xAxis: {
                        ...axis,
                        type: "category",
                        data: [0, 1, 2, 3, 4, 5, 6, 7],
                      },
                      yAxis: { ...axis, type: "value" },
                      series: [
                        {
                          type: "bar",
                          data:
                            frame.probabilities ||
                            Array.from(
                              { length: 8 },
                              (_, i) =>
                                history.filter((x) => x.count === i).length,
                            ),
                        },
                      ],
                    }}
                  />
                </Panel>
              </div>
            </>
          )}
        </>
      )}
    </>
  );
}
export function Training({ db, preset, refresh }: Row) {
  const [c, set] = useState<Row>(
    preset || {
      mode: "Hybrid",
      algorithm: "Extra",
      method: "filtered",
      width: 2,
      seed: 42,
      epochs: 12,
      trees: 48,
      lr: 0.003,
      batch: 96,
      strategy: "loro",
      subset: "all",
      reduction: "none",
      tune: false,
    },
  );
  const [job, change] = useState<Row>({ status: "idle" }),
    [error, fail] = useState(""),
    [nonce, watch] = useState(0);
  const completed = useRef("");
  useEffect(() => {
    const es = new EventSource("/api/jobs/events");
    es.onmessage = (e) => {
      const j = JSON.parse(e.data);
      change(j);
      if (j.status !== "running") {
        es.close();
        if (j.status === "completed" && j.id !== completed.current) {
          completed.current = j.id;
          refresh();
        }
      }
    };
    es.onerror = () => {
      es.close();
      fail("Training connection interrupted. Reopen this page to reconnect.");
    };
    return () => es.close();
  }, [nonce]);
  const running = job.status === "running";
  async function submit(cancel = false, resume = false) {
    try {
      fail("");
      const j = await request(
        cancel ? "jobs/cancel" : "jobs",
        cancel ? {} : resume ? job.config : c,
      );
      change(j);
      watch(nonce + 1);
    } catch (e: any) {
      fail(e.message);
    }
  }
  const select = (k: string, label: string, options: any[]) => (
    <Select
      label={label}
      value={c[k]}
      on={(v) => set({ ...c, [k]: k === "width" ? +v : v, profile: "custom" })}
      options={options}
    />
  );
  const number = (k: string, label: string) => (
    <label>
      {label}
      <input
        type="number"
        step="any"
        value={c[k]}
        onChange={(e) => set({ ...c, [k]: +e.target.value, profile: "custom" })}
      />
    </label>
  );
  const deep = db.deep.includes(c.algorithm);
  return (
    <>
      <Panel
        heading="Training configuration"
        sub="Three folds · checkpoints saved locally"
        action={<Tag mode={c.mode} />}
      >
        <div className="controls">
          {select(
            "algorithm",
            "Algorithm",
            db.algorithms.map((a: string) => [
              a,
              title({ algorithm: a }) +
                " · " +
                (db.reg.includes(a)
                  ? "regression"
                  : a === "Ordinal"
                    ? "ordinal"
                    : "classification"),
            ]),
          )}
          {select("mode", "Signal", modes)}
          {select("width", "Window (s)", widths)}
          {select("method", "Preprocessing", [
            "filtered",
            "raw",
            "smooth",
            "normalized",
            "hampel",
            "calibrated",
          ])}
          {select("strategy", "Evaluation", [
            ["loro", "Leave one room out"],
            ["chrono", "Chronological"],
          ])}
          {number("seed", "Seed")}
          {deep ? (
            <>
              {number("epochs", "Epochs")}
              {number("lr", "Learning rate")}
              {number("batch", "Batch size")}
            </>
          ) : (
            <>
              {select("subset", "Features", ["all", "stat", "time", "freq"])}
              {select("reduction", "Reduction", ["none", "PCA", "select"])}
              {number("trees", "Trees / iterations")}
              {["Extra", "SVR", "Ridge"].includes(c.algorithm) && (
                <label>
                  <input
                    type="checkbox"
                    checked={c.tune}
                    onChange={(e) =>
                      set({ ...c, tune: e.target.checked, profile: "custom" })
                    }
                  />{" "}
                  Group tuning
                </label>
              )}
            </>
          )}
        </div>
        <button className="primary" disabled={running} onClick={() => submit()}>
          <Play size={15} />
          Start training
        </button>
        {error && <p className="bad">{error}</p>}
      </Panel>
      <Panel
        heading={"Job · " + job.status}
        sub={
          job.id ? job.id + " · " + job.elapsed + " s" : "No active training"
        }
        action={
          running ? (
            <button onClick={() => submit(true)}>
              <Square size={14} />
              Cancel
            </button>
          ) : ["cancelled", "failed"].includes(job.status) ? (
            <button onClick={() => submit(false, true)}>Resume</button>
          ) : null
        }
      >
        {job.id && (
          <>
            <progress value={job.folds} max={3} />
            <p>Saved folds · {job.folds} / 3</p>
            <pre>{job.log || "Starting worker…"}</pre>
          </>
        )}
      </Panel>
    </>
  );
}
export function Experiments({ db, reproduce }: Row) {
  const [term, set] = useState("");
  const rows = [...db.runs, ...db.failures]
    .sort((a, b) => b.started.localeCompare(a.started))
    .filter((x) =>
      JSON.stringify(x).toLowerCase().includes(term.toLowerCase()),
    );
  return (
    <Panel
      heading="Experiment registry"
      sub={
        db.runs.length +
        " saved folds · " +
        db.failures.length +
        " failed attempts"
      }
      action={
        <input
          placeholder="Filter experiments"
          value={term}
          onChange={(e) => set(e.target.value)}
        />
      }
    >
      {rows.length ? (
        <div className="scroll">
          <table>
            <thead>
              <tr>
                {[
                  "Fold / local time",
                  "Model",
                  "Configuration",
                  "Dataset · version",
                  "Duration",
                  "MAE",
                  "Status",
                  "",
                ].map((k) => (
                  <th key={k}>{k}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r, i) => (
                <tr key={i}>
                  <td>
                    {r.id ? (
                      <a
                        href={"/api/evaluation/" + r.id}
                        target="_blank"
                        rel="noreferrer"
                      >
                        {r.id}
                      </a>
                    ) : (
                      "Room " + r.room
                    )}
                    <small>{new Date(r.started).toLocaleString()}</small>
                  </td>
                  <td>
                    {title(r.config)}
                    <small>{r.config.mode}</small>
                  </td>
                  <td>
                    {r.config.width}s · {r.config.method}
                    <small>
                      {r.config.profile} · {r.config.strategy}
                    </small>
                  </td>
                  <td>
                    {r.dataset?.slice(0, 9)} · {r.version}
                  </td>
                  <td>{r.stats ? fmt(r.stats.seconds) + " s" : "–"}</td>
                  <td>{r.mae != null ? fmt(r.mae) : "–"}</td>
                  <td title={r.error}>{r.error ? "Failed" : "Saved"}</td>
                  <td>
                    <button onClick={() => reproduce(r.config)}>
                      Reproduce
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <p>No matching folds.</p>
      )}
    </Panel>
  );
}
export function Exports() {
  const { v, error } = useApi("files"),
    [category, C] = useState("results/"),
    [term, T] = useState("");
  if (!v) return <Status error={error} />;
  const files = v.filter(
    (p: string) =>
      p.substring(0, p.lastIndexOf("/") + 1) === category &&
      p.toLowerCase().includes(term.toLowerCase()),
  );
  return (
    <>
      <div className="controls">
        <Select
          label="Artifact type"
          value={category}
          on={(s) => {
            C(s);
            T("");
          }}
          options={[
            ["results/", "Results & audit"],
            ["results/runs/", "Predictions & configurations"],
            ["results/confusion/", "Confusion matrices"],
            ["results/figures/", "Figures"],
            ["data/features/", "Feature matrices"],
            ["models/", "Trained models"],
            ["releases/", "Release archives"],
          ]}
        />
        <label>
          Filter
          <input
            value={term}
            onChange={(e) => T(e.target.value)}
            placeholder="Filename"
          />
        </label>
      </div>
      <Panel
        heading={files.length + " files"}
        sub="Feature matrices are for local research use. Only load models from a trusted workspace."
      >
        {files.length ? (
          files.map((p: string) => (
            <div className="row file" key={p}>
              {p.endsWith(".png") ? (
                <a
                  href={"/api/figure/" + p.split("/").at(-1)}
                  target="_blank"
                  rel="noreferrer"
                >
                  {p.split("/").at(-1)}
                </a>
              ) : (
                <code>{p.split("/").at(-1)}</code>
              )}
              <a href={download(p)}>
                <Download size={14} /> Download
              </a>
            </div>
          ))
        ) : (
          <p>No matching exports.</p>
        )}
      </Panel>
    </>
  );
}

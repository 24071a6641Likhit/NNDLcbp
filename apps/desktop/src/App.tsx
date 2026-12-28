import { useEffect, useState, useRef } from "react";
import type { ReactNode } from "react";
import {
  Activity,
  ArrowRight,
  Box,
  Check,
  ChevronLeft,
  ChevronRight,
  ClipboardCheck,
  Clock3,
  Cpu,
  Download,
  Expand,
  FileImage,
  Grid2X2,
  History,
  Image as Picture,
  Layers,
  LoaderCircle,
  Maximize,
  Minimize,
  Minus,
  PanelLeft,
  Plus,
  ScanLine,
  Search,
  Settings2,
  Files,
  Upload,
  X,
  ShieldCheck,
  Monitor,
  RefreshCw,
} from "lucide-react";
import { api, exportRows, label, readFile } from "./station";
import type { Station, Row, Result, Sample } from "./station";
import "./App.css";

const tabs = ["Inspect", "Review queue", "History", "Model"];
const icons = [ScanLine, ClipboardCheck, History, Box];
const modes = ["Original", "Heatmap", "Split"];
const views = [Picture, Layers, PanelLeft];
function Modal({
  title,
  close,
  children,
}: {
  title: string;
  close: () => void;
  children: ReactNode;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const el = ref.current!;
    el.showModal();
    return () => el.close();
  }, []);
  return (
    <dialog ref={ref} onCancel={close}>
      <div className="bar">
        <h2>{title}</h2>
        <button aria-label="Close" onClick={close}>
          <X />
        </button>
      </div>
      {children}
    </dialog>
  );
}
function Viewer({
  item,
  opacity,
  change,
  patch,
  mode,
  setMode,
}: {
  item: Result;
  opacity: number;
  change: (v: number) => void;
  patch: number;
  mode: number;
  setMode: (v: number) => void;
}) {
  const [zoom, scale] = useState(1),
    [full, expand] = useState(false),
    [split, setSplit] = useState(50);
  const area = useRef<HTMLDivElement>(null);
  const [size, resize] = useState([1, 1]);
  useEffect(() => {
    const ob = new ResizeObserver(([e]) => resize([e.contentRect.width, e.contentRect.height]));
    ob.observe(area.current!);
    const esc = (e: KeyboardEvent) => {
      if (e.key === "Escape") expand(false);
    };
    window.addEventListener("keydown", esc);
    return () => {
      ob.disconnect();
      window.removeEventListener("keydown", esc);
    };
  }, []);
  const [x, y, w, h] = item.box;
  const step = (item.product.startsWith("pcb") ? 392 : 256) / 18;
  const ratio = Math.min((size[0] - 76) / item.width, (size[1] - 76) / item.height) * zoom;
  return (
    <section className={"viewer panel " + (full ? "full" : "")}>
      <div className="bar">
        <div className="modes">
          {views.map((Icon, i) => (
            <button key={i} aria-pressed={mode === i} onClick={() => setMode(i)}>
              <Icon />
              {modes[i]}
            </button>
          ))}
        </div>
        <div className="tools">
          <button aria-label="Zoom out" disabled={zoom <= 0.5} onClick={() => scale(zoom - 0.25)}>
            <Minus />
          </button>
          <button title="Reset zoom" onClick={() => scale(1)}>
            {zoom === 1 ? "Fit" : Math.round(zoom * 100) + "%"}
          </button>
          <button aria-label="Zoom in" disabled={zoom >= 4} onClick={() => scale(zoom + 0.25)}>
            <Plus />
          </button>
          <i />
          <button aria-label="Fit image" onClick={() => scale(1)}>
            <Expand />
          </button>
          <button aria-label="Toggle full screen" onClick={() => expand(!full)}>
            {full ? <Minimize /> : <Maximize />}
          </button>
        </div>
      </div>
      <div className="viewport" ref={area}>
        <div className="scroll">
          <div
            className="photo"
            style={{
              width: Math.max(1, item.width * ratio),
              height: Math.max(1, item.height * ratio),
            }}
          >
            <img alt={label(item.product)} src={item.image} draggable={false} />
            {mode !== 0 && (
              <img
                alt="Relative anomaly intensity"
                src={item.heat}
                style={{
                  opacity: opacity / 100,
                  clipPath: mode === 2 ? "inset(0 0 0 " + split + "%)" : "",
                }}
              />
            )}
            {mode === 2 && (
              <>
                <b style={{ left: split + "%" }} />
                <input
                  type="range"
                  aria-label="Split position"
                  value={split}
                  onChange={(e) => setSplit(+e.target.value)}
                />
              </>
            )}
            {patch >= 0 && (
              <div className="patchFrame">
                <div
                  style={{
                    left: (100 * ((patch % 18) * step - x)) / w + "%",
                    top: (100 * (Math.floor(patch / 18) * step - y)) / h + "%",
                    width: (100 * step) / w + "%",
                    height: (100 * step) / h + "%",
                  }}
                />
              </div>
            )}
            <span />
            <span />
            <span />
            <span />
          </div>
        </div>
      </div>
      <div className="caption">
        <FileImage />
        <strong title={item.name}>{item.name}</strong>
        <em />
        {item.width} × {item.height} px
        {mode > 0 ? (
          <label>
            Opacity
            <input
              aria-label="Heatmap opacity"
              type="range"
              value={opacity}
              onChange={(e) => change(+e.target.value)}
            />
            {opacity}%
          </label>
        ) : (
          <div className="zoomLabel">
            {Math.round(ratio * 100)}% · {zoom === 1 ? "Fit to view" : "Zoomed"}
          </div>
        )}
      </div>
    </section>
  );
}
function Analysis({
  item: r,
  review,
  patch,
  point,
  next,
}: {
  item: Result;
  review: () => void;
  patch: number;
  point: (n: number) => void;
  next?: () => void;
}) {
  const last = r.events.at(-1);
  const cells = r.grid.flat();
  const min = Math.min(...cells.filter((v) => v > 0));
  const selected = patch < 0 ? cells.indexOf(r.raw) : patch;
  return (
    <aside className="panel">
      <div className="bar">
        <h2>
          <Activity />
          Analysis
        </h2>
        <small className={r.id ? last?.verdict || "warn" : ""}>
          {r.id ? last?.verdict || "Pending review" : "Sample"}
        </small>
      </div>
      <div className="section identity">
        <h1>{label(r.product)}</h1>
        <p>{r.id ? "Batch " + r.batch.slice(0, 8).toUpperCase() : "MVTec AD  /  Validation"}</p>
      </div>
      <div className="section metrics">
        <div>
          Raw score<strong>{r.raw.toFixed(4)}</strong>
        </div>
        <div>
          Deviation
          <strong>
            {r.z > 0 ? "+" : ""}
            {r.z.toFixed(2)} σ
          </strong>
        </div>
      </div>
      <div className="section spatial">
        <h3>
          <Grid2X2 />
          Patch response <span>18 × 18</span>
        </h3>
        <div className="spatialBody">
          <div
            className="matrix"
            aria-label="Relative patch scores"
            onPointerLeave={() => point(-1)}
          >
            {cells.map((v, i) => (
              <i
                key={i}
                onPointerEnter={() => point(i)}
                className={patch === i ? "marked" : ""}
                style={{
                  background: v
                    ? "rgba(242,242,242," +
                      (0.1 + (0.9 * (v - min)) / Math.max(0.000001, r.raw - min)) +
                      ")"
                    : "#101010",
                }}
              />
            ))}
          </div>
          <div className="readout">
            <span>{patch < 0 ? "Peak patch" : "Patch"}</span>
            <strong>
              {(selected % 18) + 1}, {Math.floor(selected / 18) + 1}
            </strong>
            <span>Score</span>
            <strong>{cells[selected]?.toFixed(4) || "—"}</strong>
          </div>
        </div>
        <div className="legend">
          Low
          <i />
          High
        </div>
      </div>
      <div className="section details">
        <h3>
          <Cpu />
          Inference
        </h3>
        <dl>
          <dt>Model</dt>
          <dd>E_2x128 · S43</dd>
          <dt>Runtime</dt>
          <dd>OpenVINO · {r.device}</dd>
          <dt>Duration</dt>
          <dd>{r.ms.toFixed(1)} ms</dd>
        </dl>
      </div>
      <div className="action">
        {r.id ? (
          <>
            <p>{last ? "Reviewed by " + last.operator : "A manual decision is required."}</p>
            <button className={last ? "border" : "primary"} onClick={review}>
              <ClipboardCheck />
              {last ? "View review" : "Record review"}
            </button>
            {last && next && (
              <button className="primary" onClick={next}>
                Next pending
                <ArrowRight />
              </button>
            )}
          </>
        ) : (
          <>
            <h3>
              <ShieldCheck />
              Sample mode
            </h3>
            <p>Samples stay out of your history and review queue.</p>
          </>
        )}
      </div>
    </aside>
  );
}
export default function App() {
  const [station, setup] = useState<Station>(),
    [item, select] = useState<Result>(),
    [rows, save] = useState<Row[]>([]);
  const [tab, go] = useState(0),
    [mode, setMode] = useState(0),
    [opacity, change] = useState(75);
  const [busy, wait] = useState("Connecting to local service"),
    [error, fail] = useState(""),
    [modal, show] = useState("");
  const [query, find] = useState(""),
    [files, stage] = useState<File[]>([]),
    [product, choose] = useState("");
  const [operator, identify] = useState(localStorage.getItem("operator") || ""),
    [reason, note] = useState(""),
    [verdict, decide] = useState("");
  const [patch, point] = useState(-1);
  const file = useRef<HTMLInputElement>(null);
  const pending = rows.filter((r) => !r.events.length);
  const visible = (tab === 1 ? pending : rows).filter((r) =>
    [r.name, label(r.product), r.events.at(-1)?.operator, r.events.at(-1)?.verdict, r.batch]
      .join(" ")
      .toLowerCase()
      .includes(query.toLowerCase()),
  );
  const strip: Sample[] = item?.id
    ? rows.filter((r) => r.batch === item.batch).reverse()
    : station?.samples || [];
  const index = strip.findIndex((s) => (item?.id ? s.id === item.id : s.product === item?.product));
  useEffect(() => {
    let live = true;
    async function init() {
      const config = await api<Station>("/station");
      const history = await api<Row[]>("/inspections");
      if (!live) return;
      setup(config);
      save(history);
      wait("Loading model");
      const resume = history.find((r) => !r.events.length) ?? history[0];
      if (resume) select(await api<Result>("/inspections/" + resume.id));
      else if (config.samples.length)
        select(await api<Result>("/samples/" + config.samples[0].product));
    }
    init()
      .catch((e) => {
        if (live) fail(String(e));
      })
      .finally(() => {
        if (live) wait("");
      });
    return () => {
      live = false;
    };
  }, []);
  async function task(text: string, work: () => Promise<void>) {
    point(-1);
    wait(text);
    fail("");
    show("");
    try {
      await work();
    } catch (e) {
      fail(String(e));
    } finally {
      wait("");
    }
  }
  function open(s: Sample) {
    void task("Loading inspection", async () => {
      const result = await api<Result>(s.id ? "/inspections/" + s.id : "/samples/" + s.product);
      select(result);
      go(0);
    });
  }
  useEffect(() => {
    function shortcut(e: KeyboardEvent) {
      if (
        tab !== 0 ||
        busy ||
        modal ||
        e.altKey ||
        e.ctrlKey ||
        e.metaKey ||
        document.querySelector(".full") ||
        e.target instanceof HTMLInputElement
      )
        return;
      const dest = index + (e.key === "ArrowDown" ? 1 : e.key === "ArrowUp" ? -1 : 0);
      if (dest !== index && strip[dest]) {
        e.preventDefault();
        open(strip[dest]);
      }
      if (["1", "2", "3"].includes(e.key)) setMode(Number(e.key) - 1);
    }
    window.addEventListener("keydown", shortcut);
    return () => window.removeEventListener("keydown", shortcut);
  });
  function prepare(list: FileList | null) {
    if (!station || !list?.length || busy) return;
    stage(Array.from(list));
    choose("");
    show("Import images");
  }
  function upload() {
    file.current?.click();
  }
  function run() {
    void task("Inspecting images", async () => {
      const batch = crypto.randomUUID(),
        errors: string[] = [];
      let first = "";
      for (const [i, f] of files.entries()) {
        wait("Inspecting " + (i + 1) + " of " + files.length);
        try {
          const id = await api<string>("/inspect", {
            batch,
            product,
            name: f.name,
            data: await readFile(f),
          });
          first ||= id;
        } catch (e) {
          errors.push(f.name + " · " + String(e));
        }
      }
      save(await api<Row[]>("/inspections"));
      if (first) {
        select(await api<Result>("/inspections/" + first));
        go(0);
        setMode(0);
      }
      if (errors.length) fail(errors.length + " failed. " + errors[0]);
      stage([]);
    });
  }
  function submit() {
    if (item)
      void task("Saving review", async () => {
        await api("/feedback", {
          id: item.id,
          version: item.events.length,
          operator,
          reason,
          verdict,
        });
        localStorage.setItem("operator", operator);
        select(await api<Result>("/inspections/" + item.id));
        save(await api<Row[]>("/inspections"));
      });
  }
  return (
    <div
      className="app"
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault();
        if (!modal) prepare(e.dataTransfer.files);
      }}
    >
      <input
        hidden
        type="file"
        multiple
        ref={file}
        accept=".png,.jpg,.jpeg,.webp,.bmp,.tiff,.tif"
        onChange={(e) => {
          prepare(e.target.files);
          e.target.value = "";
        }}
      />
      <header>
        <div className="brand">
          <svg viewBox="0 0 32 32" aria-hidden>
            <path
              fill="currentColor"
              fillRule="evenodd"
              d="M0 0H32V32H0ZM5 5V27H10V5ZM14 5V18H19V5ZM23 5V27H27V5ZM14 22V27H19V22Z"
            />
          </svg>
          Inspect<span>AI</span>
        </div>
        <nav>
          {icons.map((Icon, i) => (
            <button
              key={i}
              aria-pressed={tab === i}
              onClick={() => {
                go(i);
                find("");
              }}
            >
              <Icon />
              {tabs[i]}
              {i === 1 && pending.length > 0 && <small>{pending.length}</small>}
            </button>
          ))}
        </nav>
        {tab === 0 && (
          <button className="primary" disabled={!station || !!busy} onClick={upload}>
            <Upload />
            Import images
          </button>
        )}
        <div className="status">
          <b className={station ? "online" : ""} />
          {station ? "Local service" : "Offline"}
        </div>
        <button aria-label="Settings" onClick={() => show("Settings")}>
          <Settings2 />
        </button>
      </header>
      <main>
        {tab !== 0 && (
          <div className="heading">
            <h1>
              {["Inspection workspace", "Review queue", "Inspection history", "Model details"][tab]}
            </h1>

            {(tab === 1 || tab === 2) && (
              <button
                className="border"
                disabled={!visible.length}
                onClick={() => exportRows(visible)}
              >
                <Download />
                Export CSV
              </button>
            )}
            <button className="primary" disabled={!station || !!busy} onClick={upload}>
              <Upload />
              Import images
            </button>
          </div>
        )}
        {error && (
          <div role="alert">
            {error}
            <button onClick={() => location.reload()}>
              <RefreshCw />
              Reload
            </button>
            <button onClick={() => fail("")}>
              <X />
            </button>
          </div>
        )}
        {tab === 0 && item && (
          <div className="workspace">
            <section className="strip panel">
              <div className="striphead">
                <h2>
                  <Files />
                  {item.id ? "Batch" : "Samples"}
                </h2>
                <span>
                  {index + 1} / {strip.length}
                </span>
                <button
                  aria-label="Previous image"
                  disabled={index <= 0}
                  onClick={() => open(strip[index - 1])}
                >
                  <ChevronLeft />
                </button>
                <button
                  aria-label="Next image"
                  disabled={index >= strip.length - 1}
                  onClick={() => open(strip[index + 1])}
                >
                  <ChevronRight />
                </button>
              </div>
              <div className="thumbs">
                {strip.map((s, i) => (
                  <button
                    ref={(el) => {
                      if (i === index)
                        el?.scrollIntoView?.({ block: "nearest", inline: "nearest" });
                    }}
                    key={s.id || s.product}
                    aria-pressed={index === i}
                    title={s.id ? s.name : label(s.product)}
                    onClick={() => open(s)}
                  >
                    <img alt="" src={s.thumb} />
                    <div>
                      <strong>{s.id ? s.name : label(s.product)}</strong>
                      <span>
                        {s.id ? (s as Row).events.at(-1)?.verdict || "Pending review" : s.name}
                      </span>
                    </div>
                    {i === index && <ChevronRight />}
                  </button>
                ))}
              </div>
              {rows.length > 0 && (
                <button
                  className="source"
                  onClick={() =>
                    item.id
                      ? station?.samples[0] && open(station.samples[0])
                      : open(pending[0] || rows[0])
                  }
                >
                  <Picture />
                  {item.id ? "Browse samples" : "Resume inspections"}
                </button>
              )}
            </section>
            <Viewer
              key={item.id || item.product}
              {...{ item, opacity, mode, setMode, change, patch }}
            />
            <Analysis
              {...{ item, patch, point }}
              next={
                pending.length
                  ? () => open(pending.find((r) => r.batch === item.batch) || pending[0])
                  : undefined
              }
              review={() => {
                decide("");
                note("");
                show("Operator review");
              }}
            />
          </div>
        )}
        {tab === 0 && !item && !busy && (
          <div className="empty panel">
            <FileImage />
            Drop images here or use Import images.
          </div>
        )}
        {(tab === 1 || tab === 2) && (
          <section className="panel list">
            <div className="bar">
              <Search />
              <input
                aria-label="Search"
                value={query}
                placeholder="Search files, products, operators…"
                onChange={(e) => find(e.target.value)}
              />
              <span>{visible.length} records</span>
            </div>
            {!visible.length ? (
              <div className="empty">
                <ClipboardCheck />
                {query
                  ? "No matching records"
                  : tab === 1
                    ? "No pending inspections"
                    : "Imported inspections will appear here."}
              </div>
            ) : (
              <>
                <div className="row labels">
                  <span>Image</span>
                  <span>Product</span>
                  <span>Inspected</span>
                  <span>Raw score</span>
                  <span>Review</span>
                </div>
                {visible.map((r) => (
                  <button key={r.id} className="row" onClick={() => open(r)}>
                    <span>
                      <img src={r.thumb} alt="" />
                      {r.name}
                    </span>
                    <span>{label(r.product)}</span>
                    <span>{new Date(r.created).toLocaleString()}</span>
                    <span>{r.raw.toFixed(4)}</span>
                    <span>
                      <small className={r.events.at(-1)?.verdict || "warn"}>
                        {r.events.at(-1)?.verdict || "Pending"}
                      </small>
                    </span>
                    <ChevronRight />
                  </button>
                ))}
              </>
            )}
          </section>
        )}
        {tab === 3 && (
          <section className="panel model">
            <div className="bar">
              <h2>
                <Cpu />
                {station?.model}
              </h2>
              <small>Research candidate</small>
            </div>
            <div className="section">
              <h3>Frozen inspection model</h3>
              <p>DINOv2 · 252 × 252 px · 2 × 128 decoder · OpenVINO FP32</p>
              <p>
                Maximum valid patch score with equal shallow and deep weighting. The σ value
                measures distance from the selected product’s clean training mean in standard
                deviations. Heatmaps show relative intensity within one image.
              </p>
              <h3>Supported products</h3>
              <div>
                {station?.products.map((p) => (
                  <small key={p}>{label(p)}</small>
                ))}
              </div>
              <h3>Review policy</h3>
              <p>
                Manual product selection and human review only. No automatic decisions or model
                updates.
              </p>
            </div>
          </section>
        )}
      </main>
      <footer>
        <ShieldCheck />
        Manual review only
        <i />
        <Monitor />
        Local storage
        <span />
        {tab === 0 && (
          <>
            <kbd>↑</kbd>
            <kbd>↓</kbd> Images
            <i />
            <kbd>1</kbd>
            <kbd>2</kbd>
            <kbd>3</kbd> Views
            <i />
          </>
        )}
        <Cpu />
        OpenVINO FP32
        <i />
        v0.1.0
      </footer>
      {busy && (
        <div className="busy" role="status">
          <LoaderCircle />
          {busy}
        </div>
      )}
      {modal && (
        <Modal title={modal} close={() => show("")}>
          {modal === "Import images" ? (
            <>
              <p>
                {files.length} image(s) · {files[0]?.name}
              </p>
              <label>
                Product for all images
                <select value={product} onChange={(e) => choose(e.target.value)}>
                  <option value="">Select a product</option>
                  {station?.products.map((p) => (
                    <option key={p} value={p}>
                      {label(p)}
                    </option>
                  ))}
                </select>
              </label>
              <p>
                Use one product per batch. Images and review records will be saved on this computer.
              </p>
              <button className="primary" disabled={!product} onClick={run}>
                <ScanLine />
                Run inspection
              </button>
            </>
          ) : (
            <>
              {modal === "Operator review" &&
                item?.events.map((e) => (
                  <p key={e.created}>
                    <Clock3 /> {new Date(e.created).toLocaleString()} · {e.operator} · {e.verdict}
                    <br />
                    {e.reason}
                  </p>
                ))}
              <label>
                Operator ID
                <input maxLength={60} value={operator} onChange={(e) => identify(e.target.value)} />
              </label>
              {modal === "Settings" ? (
                <>
                  <p>
                    Operator ID is stored on this device for future reviews. Inspection data stays
                    in %LOCALAPPDATA%\InspectAI\v1.
                  </p>
                  <button
                    className="primary"
                    onClick={() => {
                      localStorage.setItem("operator", operator);
                      show("");
                    }}
                  >
                    Save settings
                  </button>
                </>
              ) : (
                <>
                  <label>
                    Decision
                    <select value={verdict} onChange={(e) => decide(e.target.value)}>
                      <option value="">Select verdict</option>
                      <option>Accept</option>
                      <option>Reject</option>
                    </select>
                  </label>
                  <label>
                    Reason
                    <textarea
                      maxLength={500}
                      value={reason}
                      onChange={(e) => note(e.target.value)}
                    />
                  </label>
                  <button
                    className="primary"
                    disabled={!operator.trim() || !reason.trim() || !verdict}
                    onClick={submit}
                  >
                    <Check />
                    Save review
                  </button>
                </>
              )}
            </>
          )}
        </Modal>
      )}
    </div>
  );
}

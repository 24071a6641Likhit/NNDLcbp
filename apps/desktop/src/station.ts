import { invoke } from "@tauri-apps/api/core";
type Session = { url: string; token: string };
export type Sample = { product: string; name: string; thumb: string; id?: string };
export type Station = { samples: Sample[]; products: string[]; model: string };
export type Decision = { operator: string; reason: string; verdict: string; created: string };
export type Row = Sample & {
  id: string;
  batch: string;
  created: string;
  events: Decision[];
  model: string;
  device: string;
  ms: number;
  width: number;
  height: number;
  raw: number;
  z: number;
};
export type Result = Row & { image: string; heat: string; grid: number[][]; box: number[] };
let connection: Promise<Session> | undefined;
export async function api<T>(path: string, body?: unknown): Promise<T> {
  connection ??= invoke<Session>("connect");
  const session = await connection;
  const res = await fetch(session.url + path, {
    headers: { Authorization: "Bearer " + session.token, "Content-Type": "application/json" },
    method: body ? "POST" : "GET",
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    const message = await res.json().catch(() => null);
    throw Error(
      typeof message?.detail === "string"
        ? message.detail
        : "Inspection service error (" + res.status + "). Check the image and model files.",
    );
  }
  return res.json();
}
export function readFile(file: File) {
  return new Promise<string>((resolve, reject) => {
    if (file.size > 20 * 1024 * 1024) return reject(Error("File exceeds 20 MB"));
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",")[1]);
    reader.onerror = () => reject(Error("Could not read file"));
    reader.readAsDataURL(file);
  });
}
export function label(s: string) {
  return s
    .replaceAll("_", " ")
    .replace(/^pcb/, "PCB ")
    .replace(/^./, (c) => c.toUpperCase());
}
export function exportRows(rows: Row[]) {
  const columns = [
    "id",
    "batch",
    "name",
    "created",
    "product",
    "model",
    "device",
    "ms",
    "raw",
    "z",
  ] as const;
  const quote = (v: string | number) =>
    '"' +
    String(v)
      .replace(/^[\s]*[=+@-]/, (m) => (typeof v === "string" ? "'" + m : m))
      .replaceAll('"', '""') +
    '"';
  const lines = rows.map((r) =>
    [...columns.map((k) => r[k]), r.events.at(-1)?.verdict ?? "Pending", JSON.stringify(r.events)]
      .map(quote)
      .join(","),
  );
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([[columns.join(",") + ",review,events", ...lines].join("\r\n")], { type: "text/csv" }),
  );
  a.download = "InspectAI-history.csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 30000);
}

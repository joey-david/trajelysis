// Calls to the server's tool API, and the shared state every call returns.

export interface Edit {
  kind: "weights" | "activation" | "skip";
  label: string;
  target: string; // tensor name (weights) or module path
  op: string;
  value: number;
  rows?: [number, number];
  cols?: [number, number];
}

export interface State {
  model: string;
  live: { state: "idle" | "loading" | "ready" | "error"; device: string; error: string | null };
  edits: Edit[];
  versions: Record<string, number>;
}

const listeners: ((s: State) => void)[] = [];
export const onState = (f: (s: State) => void) => listeners.push(f);
export const publish = (s: State) => listeners.forEach((f) => f(s));

export async function getState(): Promise<State> {
  const s = await (await fetch("/api/state")).json();
  publish(s);
  return s;
}

let busy = 0;
const busyListeners: ((n: number) => void)[] = [];
export const onBusy = (f: (n: number) => void) => busyListeners.push(f);
const setBusy = (d: number) => { busy += d; busyListeners.forEach((f) => f(busy)); };

/** Call a tool; the new state is published before the result is returned. Errors carry the server's message. */
export async function tool<T = unknown>(name: string, args: Record<string, unknown> = {}): Promise<T> {
  setBusy(1);
  try {
    const r = await fetch(`/api/tools/${name}`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(args) });
    const body = await r.json();
    if (!r.ok) throw new Error(body.detail ?? r.statusText);
    publish(body.state);
    return body.result as T;
  } finally {
    setBusy(-1);
  }
}

export async function chat(text: string): Promise<{ type: string; text?: string; name?: string; input?: unknown; error?: boolean }[]> {
  setBusy(1);
  try {
    const r = await fetch("/api/chat", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ text }) });
    const body = await r.json();
    if (body.state) publish(body.state);
    return body.events ?? [{ type: "error", text: body.detail ?? r.statusText }];
  } finally {
    setBusy(-1);
  }
}

export interface RunResult {
  rows: { token: string; before: number; after: number }[];
  kl: number;
  before: string;
  after: string;
  tokens: string[];
}

export interface NeuronInfo {
  layer: number;
  neuron: number;
  promotes: [string, number][];
  suppresses: [string, number][];
  down_norm: number;
  gate_norm: number;
  up_norm: number;
  tokens?: string[];
  acts?: number[];
}

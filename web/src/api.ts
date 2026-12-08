// Calls to the server's tool API, and the shared state every call returns.

export interface Edit {
  kind: "weights" | "activation" | "layers";
  label: string;
  target: string; // tensor name (weights) or module path
  op: string;
  value: number;
  rows?: [number, number];
  cols?: [number, number];
  order?: number[]; // layers: the original layers, in the order they now run
}

export interface State {
  model: string;
  live: { state: "idle" | "loading" | "ready" | "error"; device: string; error: string | null };
  edits: Edit[];
  versions: Record<string, number>;
  run: { n: number; prompt: string } | null; // the latest prompt run, whose activations light the map
}

const listeners: ((s: State) => void)[] = [];
export const onState = (f: (s: State) => void) => listeners.push(f);
export const publish = (s: State) => listeners.forEach((f) => f(s));

export async function getState(): Promise<State> {
  const s = await (await fetch("/api/state")).json();
  publish(s);
  return s;
}

/** Agents edit the model from outside the page; check for their changes once a second. */
export async function watchState(): Promise<void> {
  let last = "";
  for (;;) {
    try {
      const s = await (await fetch("/api/state")).json();
      const key = JSON.stringify(s);
      if (key !== last) { last = key; publish(s); }
    } catch { /* server restarting */ }
    await new Promise((r) => setTimeout(r, 1000));
  }
}

/** Call a tool; the new state is published before the result is returned. Errors carry the server's message. */
export async function tool<T = unknown>(name: string, args: Record<string, unknown> = {}): Promise<T> {
  const r = await fetch(`/api/tools/${name}?state=1`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(args) });
  const body = await r.json();
  if (!r.ok) throw new Error(body.detail ?? r.statusText);
  publish(body.state);
  return body.result as T;
}

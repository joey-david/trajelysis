// The server's description of a model (see src/loupe/structure.py).

export interface TensorMeta {
  shape: number[];
  dtype: string;
  params: number;
}

export interface Groups {
  axis: 0 | 1; // 0: rows of the weight matrix, 1: columns
  size: number; // rows or columns per group
  count: number;
  label: string; // "head", "kv head", "neuron"
}

export interface ModelNode {
  path: string;
  name: string;
  kind: string; // embedding, stack, block, attention, mlp, norm, linear, lm_head, module
  cls: string;
  params: number;
  tensors: { role: string; tensor: string; tied: boolean }[];
  children: ModelNode[];
  groups?: Groups;
  role?: string; // a layer's matrices: q, k, v, qkv, o, gate, up, gate_up, down
  in_axis?: 0 | 1; // the weight axis that meets the input: 1 for nn.Linear, 0 for GPT-2's Conv1D
}

export interface Structure {
  model: { ref: string; revision: string; arch: string; params: number; config: Record<string, number | string | boolean> };
  root: ModelNode;
  tensors: Record<string, TensorMeta>;
}

export const TILE = 256;

// Tensors are drawn as matrices: vectors as one row, higher ranks with leading axes merged (as on the server).
export function matrixShape(shape: number[]): [number, number] {
  if (shape.length === 1) return [1, shape[0]];
  return [shape.slice(0, -1).reduce((a, b) => a * b, 1), shape[shape.length - 1]];
}

/** The level at which the whole tensor is one texel (as on the server), so tensors seen small cost little. */
export function topLevel(rows: number, cols: number): number {
  return Math.max(0, Math.ceil(Math.log2(Math.max(rows, cols))));
}

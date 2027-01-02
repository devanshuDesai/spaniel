export interface Filter {
  votes?: number;
  window_ms?: number | null;
  hold_ms?: number;
  ttl_ms?: number;
}

type Prompt = { id: string; text: string; threshold?: number };
export type Question = Prompt & (
  | { type?: "yes_no" | "count"; filter?: Filter }
  | { type: "choice"; options: readonly string[]; filter?: Filter }
  | { type: "moment"; cooldown_ms?: number }
  | { type: "points" | "boxes"; heatmap?: boolean }
);
export type Questions = string | Question | readonly Question[];
export type Point = { x: number; y: number; score: number };
export type Box = { x0: number; y0: number; x1: number; y1: number; score: number };
export type Heatmap = { w: number; h: number; cells: string };
export type Span = [number, number];

export type Answer = {
  id: string;
  question: string;
  time_ms: number;
  confidence: number | null;
  reason?: string;
  evidence?: {
    window_ms?: Span;
    relation?: "before" | "after";
    left_ms?: Span | null;
    right_ms?: Span | null;
    pair_votes?: [boolean | null, boolean | null];
    reason?: "ordered" | "overlap" | "insufficient_evidence";
  };
  heatmap?: Heatmap;
} & (
  | { type: "yes_no" | "moment"; value: boolean | null }
  | { type: "count"; value: number | null }
  | { type: "choice"; value: string | null }
  | { type: "boxes"; value: Box[] | null }
  | { type: "points"; value: Point[] | null }
);

export interface Result {
  kind: "frame" | "update" | "gap" | "end" | "tick";
  seq: number;
  time_ms: number;
  version: number;
  latency_ms: number | null;
  dropped: number;
  answers: Record<string, Answer>;
  changes: Answer[];
}
export interface Health {
  status: "ok";
  api: "v1";
  capacity: number;
  streams: number;
  frame_rate: number;
  max_image_bytes: number;
}
export interface Session {
  id: string;
  version: number;
  next_seq: number;
  idle_seconds: number;
  frame_rate: number;
  questions: Question[];
  ws_path: string;
  ws_ticket?: string;
}
export type ImageBytes = Uint8Array | Blob;
export type FrameOptions = { timeMs?: number; gap?: boolean };
export type ConnectOptions = { transport?: "http" | "websocket" };
export type ClientOptions = { port?: number; token?: string; timeoutMs?: number; frameRetries?: number };

export interface Problem {
  code: string;
  message: string;
  version?: number;
  next_seq?: number;
}

export class SpanielError extends Error {
  constructor(readonly problem: Problem, readonly status?: number) {
    super(problem.message);
    this.name = "SpanielError";
  }
  get code(): string { return this.problem.code; }
}

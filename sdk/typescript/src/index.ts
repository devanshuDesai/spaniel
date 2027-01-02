/// <reference lib="esnext.disposable" preserve="true" />

import { Disconnected, Socket } from "./socket.js";
import {
  SpanielError, type ClientOptions, type ConnectOptions, type FrameOptions, type Health,
  type ImageBytes, type Problem, type Question, type Questions, type Result, type Session,
} from "./types.js";
export * from "./types.js";

function normalize(q: Questions): Question[] {
  if (typeof q === "string") return [{ id: "q1", text: q }];
  return Array.isArray(q) ? q : [q as Question];
}

function base64(data: Uint8Array): string {
  let binary = "";
  for (let i = 0; i < data.length; i += 8192) {
    binary += String.fromCharCode(...data.subarray(i, i + 8192));
  }
  return btoa(binary);
}

type Request = <T>(path: string, method: string, body?: object) => Promise<T>;

/** Connect only to a local Spaniel server. No runtime dependencies or external HTTP calls. */
export class Spaniel {
  readonly #port: number;
  readonly #timeout: number;
  readonly #token: string | undefined;
  readonly #retries: number;

  constructor({ port = 8765, token, timeoutMs = 120_000, frameRetries = 2 }: ClientOptions = {}) {
    if (!Number.isInteger(port) || port < 1 || port > 65535) throw new RangeError("Invalid port");
    if (!Number.isInteger(timeoutMs) || timeoutMs < 1 || timeoutMs > 2147483647) throw new RangeError("Invalid timeout");
    if (!Number.isInteger(frameRetries) || frameRetries < 0 || frameRetries > 8) throw new RangeError("Invalid frameRetries");
    this.#port = port;
    this.#token = token;
    this.#timeout = timeoutMs;
    this.#retries = frameRetries;
  }

  async #request<T>(path: string, method: string, body?: object): Promise<T> {
    const headers = new Headers();
    if (this.#token) headers.set("Authorization", "Bearer " + this.#token);
    const init: RequestInit = { method, headers, redirect: "error", signal: AbortSignal.timeout(this.#timeout) };
    if (body instanceof Uint8Array) {
      headers.set("Content-Type", body[0] === 0x89 ? "image/png" : "image/jpeg");
      init.body = new Uint8Array(body);
    } else if (body) {
      headers.set("Content-Type", "application/json");
      init.body = JSON.stringify(body);
    }
    const response = await fetch("http://127.0.0.1:" + this.#port + path, init);
    const data = await response.json() as T & { error?: Problem };
    if (!response.ok) throw new SpanielError(data.error ?? { code: "http_error", message: response.statusText }, response.status);
    return data;
  }

  health(): Promise<Health> {
    return this.#request("/health", "GET");
  }

  async connect(questions: Questions, { transport = "http" }: ConnectOptions = {}): Promise<Stream> {
    const created = await this.#request<Session>("/v1/streams", "POST", { questions: normalize(questions) });
    const socket = transport === "websocket"
      ? new Socket("ws://127.0.0.1:" + this.#port + created.ws_path, created, this.#timeout) : undefined;
    if (socket) {
      try { await socket.open(); }
      catch (error) {
        await this.#request("/v1/streams/" + created.id, "DELETE").catch(() => {});
        throw error;
      }
    }
    return new Stream(this.#request.bind(this), created, socket, this.#retries);
  }

  /** Pull the next frame only after processing the previous one. Early breaks release the stream. */
  async *watchFrames(source: AsyncIterable<ImageBytes> | Iterable<ImageBytes>, questions: Questions,
                     options: ConnectOptions = {}): AsyncGenerator<Result> {
    const stream = await this.connect(questions, options);
    let closing = false;
    try {
      for await (const frame of source) yield await stream.send(frame);
      closing = true;
      const end = await stream.close();
      if (end.changes.length) yield end;
    } finally {
      // A failed frame can retire its stream. Keep the original processing
      // error even if cleanup then reports that the stream no longer exists.
      if (!closing) await stream.close().catch(() => {});
    }
  }
}

export class Stream {
  readonly id: string;
  readonly frameRate: number;
  readonly #path: string;
  readonly #request: Request;
  readonly #socket: Socket | undefined;
  #seq: number;
  #version: number;
  #questions: Question[];
  #end?: Result;
  #busy = false;

  constructor(request: Request, created: Session, socket?: Socket, private readonly retries = 2) {
    this.id = created.id;
    this.frameRate = created.frame_rate;
    this.#version = created.version;
    this.#questions = created.questions;
    this.#seq = created.next_seq;
    this.#path = "/v1/streams/" + this.id;
    this.#request = request;
    this.#socket = socket;
  }

  get version(): number { return this.#version; }
  get nextSeq(): number { return this.#seq; }
  get questions(): Question[] { return structuredClone(this.#questions); }

  async #one<T>(action: () => Promise<T>): Promise<T> {
    if (this.#busy) throw new Error("Await the previous operation first");
    if (this.#end) throw new Error("Stream is closed");
    this.#busy = true;
    try { return await action(); }
    finally { this.#busy = false; }
  }

  /** Adopt the current questions and counters. This skips any unacknowledged frame result. */
  refresh(): Promise<void> {
    return this.#one(async () => {
      const current = this.#socket
        ? await this.#socket.refresh()
        : await this.#request<Session>(this.#path, "GET");
      this.#questions = current.questions;
      this.#version = current.version;
      this.#seq = current.next_seq;
    });
  }

  /** Send encoded JPEG/PNG. Repeat the same call to retry when a frame reply was lost. */
  send(image: ImageBytes, { timeMs, gap = false }: FrameOptions = {}): Promise<Result> {
    return this.#one(async () => {
      if (timeMs !== undefined && (!Number.isSafeInteger(timeMs) || timeMs < 0)) throw new RangeError("Invalid timeMs");
      const size = image instanceof Uint8Array ? image.byteLength : image.size;
      if (size < 1 || size > 4194304) throw new RangeError("Images must fit in 4 MiB");
      // Hold a snapshot so a capture loop can reuse its buffer while we wait
      // for a response. An automatic retry must be byte-for-byte identical.
      const bytes = new Uint8Array(image instanceof Uint8Array ? image : await image.arrayBuffer());
      const params = { seq: this.#seq, version: this.#version, gap, ...(timeMs === undefined ? {} : { time_ms: timeMs }) };
      const query = new URLSearchParams(Object.entries(params).map(([key, value]) => [key, String(value)]));
      const message = this.#socket && { op: "frame", ...params, data: base64(bytes) };
      for (let attempt = 0; ; attempt++) {
        try {
          const result = this.#socket && message
            ? await this.#socket.command(message)
            : await this.#request<Result>(this.#path + "/frames?" + query, "POST", bytes);
          this.#seq = result.seq + 1;
          return result;
        } catch (error) {
          const retry = error instanceof Disconnected ||
            (!this.#socket && (error instanceof TypeError || (error instanceof DOMException && error.name === "TimeoutError"))) ||
            (attempt > 0 && error instanceof SpanielError && error.code === "busy");
          if (!retry || attempt >= this.retries) throw error;
          await new Promise(resolve => setTimeout(resolve, Math.min(1000, 100 * 2 ** attempt)));
        }
      }
    });
  }

  replace(questions: Questions): Promise<Result> {
    return this.#one(async () => {
      const params = { version: this.#version, questions: structuredClone(normalize(questions)) };
      const result = this.#socket
        ? await this.#socket.command({ op: "questions", ...params })
        : await this.#request<Result>(this.#path + "/questions", "PUT", params);
      this.#questions = params.questions;
      this.#version = result.version;
      this.#seq = result.seq;
      return result;
    });
  }

  async update(id: string, text: string): Promise<Result> {
    if (!this.#questions.some(q => q.id === id)) throw new RangeError("Unknown question ID");
    return this.replace(this.#questions.map(q => q.id === id ? { ...q, text } : q));
  }

  add(question: Question): Promise<Result> {
    return this.replace([...this.#questions, question]);
  }

  async remove(id: string): Promise<Result> {
    if (!this.#questions.some(q => q.id === id)) throw new RangeError("Unknown question ID");
    return this.replace(this.#questions.filter(q => q.id !== id));
  }

  disconnect(): Promise<Result> {
    return this.#one(async () => {
      const result = this.#socket
        ? await this.#socket.command({ op: "gap", version: this.#version })
        : await this.#request<Result>(this.#path + "/gap?version=" + this.#version, "POST");
      this.#seq = result.seq;
      return result;
    });
  }

  async close(): Promise<Result> {
    if (this.#end) return this.#end;
    return this.#one(async () => {
      try {
        this.#end = this.#socket ? await this.#socket.command({ op: "end" }) : await this.#request<Result>(this.#path, "DELETE");
        return this.#end;
      } finally {
        this.#socket?.detach();
      }
    });
  }

  async [Symbol.asyncDispose](): Promise<void> { await this.close(); }
}

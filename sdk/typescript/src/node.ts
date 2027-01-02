/** Node-only source adapter. FFmpeg runs on the caller's machine, outside the service. */
import { spawn } from "node:child_process";
import { readFile, stat } from "node:fs/promises";
import { Spaniel as Client, type ConnectOptions, type Questions, type Result } from "./index.js";
export * from "./types.js";
export { Stream } from "./index.js";

const EOI = Buffer.from([0xff, 0xd9]);
const MAX_BYTES = 4194304;

/** Split the MJPEG written by our FFmpeg invocation, including markers spanning chunks. */
async function* images(source: string, fps: number, signal?: AbortSignal, pace = false): AsyncGenerator<Buffer> {
  if (source !== "-" && !source.includes("://") && /\.(jpe?g|png)$/i.test(source)) {
    yield await readFile(source, signal ? { signal } : {});
    return;
  }
  // Pace a recording for a live demo. Stdin, devices, FIFOs and network feeds
  // must be free to drain any backlog that built up during model warmup.
  const file = pace && source !== "-" && !source.includes("://") && await stat(source).then(info => info.isFile(), () => false);
  const speed = file ? ["-re"] : [];
  const child = spawn("ffmpeg", [
    "-nostdin", "-v", "error", ...speed, "-i", source === "-" ? "pipe:0" : source,
    "-map", "0:v:0", "-map_metadata", "-1", "-an", "-vf", "fps=" + fps,
    "-c:v", "mjpeg", "-q:v", "3", "-f", "image2pipe", "pipe:1",
  ], { stdio: [source === "-" ? "inherit" : "ignore", "pipe", "ignore"], killSignal: "SIGKILL", ...(signal ? { signal } : {}) });
  const exited = new Promise<boolean>(resolve => {
    child.once("error", () => resolve(false));
    child.once("close", code => resolve(code === 0));
  });
  let pending = Buffer.alloc(0);
  try {
    for await (const chunk of child.stdout!) {
      let offset = Math.max(0, pending.length - 1);
      pending = Buffer.concat([pending, chunk]);
      let end;
      while ((end = pending.indexOf(EOI, offset)) !== -1) {
        if (end + 2 > MAX_BYTES) throw new RangeError("Decoded JPEG exceeds 4 MiB");
        const frame = pending.subarray(0, end + 2);
        if (frame[0] !== 0xff || frame[1] !== 0xd8) throw new Error("Unexpected MJPEG data");
        pending = pending.subarray(end + 2);
        offset = 0;
        yield frame;
      }
      if (pending.length > MAX_BYTES) throw new RangeError("Decoded JPEG exceeds 4 MiB");
    }
    signal?.throwIfAborted();
    if (!(await exited) || pending.length) throw new Error("FFmpeg failed to decode the video");
  } finally {
    if (child.exitCode === null) child.kill("SIGKILL");
    await exited;
  }
}

type Sample = { image: Buffer; timeMs: number; dropped: number };

async function* samples(source: string, fps: number, latest: boolean, signal?: AbortSignal): AsyncGenerator<Sample> {
  if (!latest) {
    let index = 0;
    for await (const image of images(source, fps, signal)) {
      yield { image, timeMs: Math.round(index++ * 1000 / fps), dropped: 0 };
    }
    return;
  }

  // Drain the decoder while inference or the consumer is busy. Retain one unsent image.
  const stop = new AbortController();
  const reading = signal ? AbortSignal.any([signal, stop.signal]) : stop.signal;
  let pending: Sample | undefined, wake: (() => void) | undefined;
  let ended = false, failure: unknown;
  const reader = (async () => {
    let start: number | undefined, last = -1;
    try {
      for await (const image of images(source, fps, reading, true)) {
        const now = performance.now();
        start ??= now;
        last = Math.max(last + 1, Math.round(now - start));
        pending = { image, timeMs: last, dropped: pending ? pending.dropped + 1 : 0 };
        wake?.();
      }
    } catch (error) {
      failure = error;
    } finally {
      ended = true;
      wake?.();
    }
  })();
  try {
    while (!ended || pending) {
      if (!pending) await new Promise<void>(resolve => { wake = resolve; });
      wake = undefined;
      if (!pending) break;
      const newest = pending;
      pending = undefined;
      yield newest;
    }
    signal?.throwIfAborted();
    if (failure) throw failure;
  } finally {
    stop.abort();
    await reader;
  }
}

export type WatchOptions = ConnectOptions & { signal?: AbortSignal; sampling?: "ordered" | "latest" };

export class Spaniel extends Client {
  /** Process samples in order, or use "latest" to skip stale camera frames and report drops. */
  async *watch(source: string, questions: Questions, options: WatchOptions = {}): AsyncGenerator<Result> {
    options.signal?.throwIfAborted();
    if (options.sampling !== undefined && !["ordered", "latest"].includes(options.sampling)) throw new RangeError("Invalid sampling mode");
    const stream = await this.connect(questions, options);
    let closing = false;
    try {
      for await (const { image, timeMs, dropped } of samples(source, stream.frameRate, options.sampling === "latest", options.signal)) {
        options.signal?.throwIfAborted();
        const packet = await stream.send(image, { timeMs, gap: dropped > 0 });
        yield { ...packet, dropped };
      }
      if (!stream.nextSeq) throw new Error("No frame came from the video");
      closing = true;
      const end = await stream.close();
      if (end.changes.length) yield end;
    } finally {
      if (!closing) await stream.close().catch(() => {});
    }
  }
}

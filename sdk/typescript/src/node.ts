/** Node-only source adapter. FFmpeg runs on the caller's machine, outside the service. */
import { spawn } from "node:child_process";
import { readFile } from "node:fs/promises";
import { Spaniel as Client, type ConnectOptions, type Questions, type Result } from "./index.js";
export * from "./types.js";
export { Stream } from "./index.js";

const EOI = Buffer.from([0xff, 0xd9]);
const MAX_BYTES = 4194304;

/** Split the MJPEG written by our FFmpeg invocation, including markers spanning chunks. */
async function* images(source: string, fps: number, signal?: AbortSignal): AsyncGenerator<Buffer> {
  if (source !== "-" && !source.includes("://") && /\.(jpe?g|png)$/i.test(source)) {
    yield await readFile(source, signal ? { signal } : {});
    return;
  }
  const child = spawn("ffmpeg", [
    "-nostdin", "-v", "error", "-i", source === "-" ? "pipe:0" : source,
    "-map", "0:v:0", "-map_metadata", "-1", "-an", "-vf", "fps=" + fps,
    "-c:v", "mjpeg", "-q:v", "3", "-f", "image2pipe", "pipe:1",
  ], { stdio: [source === "-" ? "inherit" : "ignore", "pipe", "ignore"], ...(signal ? { signal } : {}) });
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

export class Spaniel extends Client {
  /** Decode and sample a file, URL, or '-' locally. Timestamps count sample periods from zero. */
  async *watch(source: string, questions: Questions, options: ConnectOptions & { signal?: AbortSignal } = {}): AsyncGenerator<Result> {
    options.signal?.throwIfAborted();
    const stream = await this.connect(questions, options);
    let closing = false;
    try {
      for await (const image of images(source, stream.frameRate, options.signal)) {
        options.signal?.throwIfAborted();
        const timeMs = Math.round(stream.nextSeq * 1000 / stream.frameRate);
        yield await stream.send(image, { timeMs });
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

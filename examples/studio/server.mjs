// Fixed asset list only. Never expose the checkout, dotfiles, model cache, or recorded memory.
import { createReadStream } from "node:fs";
import { stat } from "node:fs/promises";
import { createServer } from "node:http";

const port = Number(process.env.STUDIO_PORT ?? 5173);
if (!Number.isInteger(port) || port < 0 || port > 65535) throw new Error("Invalid STUDIO_PORT");
const files = new Map([
  ["/", ["index.html", "text/html"]],
  ["/app.js", ["app.js", "text/javascript"]],
  ["/style.css", ["style.css", "text/css"]],
  ["/logo.png", ["../../docs/media/spaniel.png", "image/png"]],
  ["/Inter.woff", ["../../docs/media/Inter.woff", "font/woff"]],
]);
for (const name of ["warehouse", "parking", "conveyor"]) files.set("/" + name + ".mp4", ["../../docs/media/" + name + ".mp4", "video/mp4"]);
for (const name of ["index", "types", "socket"]) files.set("/sdk/" + name + ".js", ["../../sdk/typescript/dist/" + name + ".js", "text/javascript"]);
const server = createServer(async (req, res) => {
  const asset = files.get(req.url);
  if (req.headers.host !== "127.0.0.1:" + server.address().port || !asset || !["GET", "HEAD"].includes(req.method)) {
    res.writeHead(404).end();
    return;
  }
  const [source, type] = asset;
  const path = new URL(source, import.meta.url);
  try {
    const { size } = await stat(path);
    res.setHeader("Content-Type", type);
    res.setHeader("X-Content-Type-Options", "nosniff");
    res.setHeader("Content-Security-Policy", "default-src 'self'; media-src 'self' blob:; connect-src 'self' http://127.0.0.1:*; frame-ancestors 'none'; base-uri 'none'; form-action 'none'");
    res.setHeader("Cache-Control", "no-store");
    res.setHeader("Accept-Ranges", "bytes");
    let start = 0, end = size - 1;
    if (req.headers.range) {
      const range = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range);
      if (!range || Number(range[1]) >= size || (range[2] && Number(range[2]) < Number(range[1]))) {
        res.writeHead(416, { "Content-Range": "bytes */" + size }).end();
        return;
      }
      start = Number(range[1]);
      if (range[2]) end = Math.min(end, Number(range[2]));
      res.statusCode = 206;
      res.setHeader("Content-Range", "bytes " + start + "-" + end + "/" + size);
    }
    res.setHeader("Content-Length", end - start + 1);
    if (req.method === "HEAD") res.end();
    else {
      const data = createReadStream(path, { start, end });
      res.on("close", () => data.destroy());
      data.on("error", () => res.destroy());
      data.pipe(res);
    }
  } catch {
    res.writeHead(404).end();
  }
});
server.listen(port, "127.0.0.1", () => console.log("http://127.0.0.1:" + server.address().port));

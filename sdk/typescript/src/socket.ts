import { SpanielError, type Problem, type Result, type Session } from "./types.js";

export class Disconnected extends Error {}

/** One outstanding request. A broken socket can reattach to the same stream during its idle window. */
export class Socket {
  #socket: WebSocket | undefined;

  constructor(private readonly address: string, private readonly session: Session, private readonly timeout: number) {}

  private read<T>(ws: WebSocket, send?: string): Promise<T> {
    return new Promise((resolve, reject) => {
      const finish = () => {
        clearTimeout(timer);
        ws.onmessage = ws.onerror = ws.onclose = null;
      };
      const fail = () => {
        finish();
        this.detach();
        reject(new Disconnected("Spaniel WebSocket disconnected or timed out"));
      };
      const timer = setTimeout(fail, this.timeout);
      ws.onclose = ws.onerror = fail;
      ws.onmessage = event => {
        finish();
        try {
          const message = JSON.parse(String(event.data)) as T & { error?: Problem };
          if (message.error) reject(new SpanielError(message.error));
          else resolve(message);
        } catch (err) {
          this.detach();
          reject(err);
        }
      };
      if (send !== undefined) {
        try { ws.send(send); } catch { fail(); }
      }
    });
  }

  async #ready(ws: WebSocket, send?: string): Promise<Session> {
    const first = await this.read<Session & { kind: string }>(ws, send);
    if (first.kind !== "ready" || first.id !== this.session.id) {
      this.detach();
      throw new Error("Unexpected WebSocket greeting");
    }
    return first;
  }

  async open(): Promise<Session | undefined> {
    if (this.#socket?.readyState === WebSocket.OPEN) return;
    this.detach();
    const protocols = ["spaniel.v1"];
    if (this.session.ws_ticket) protocols.push("stream." + this.session.ws_ticket);
    const ws = new WebSocket(this.address, protocols);
    this.#socket = ws;
    return this.#ready(ws);
  }

  async refresh(): Promise<Session> {
    // Reattachment also sends metadata. Only an explicit refresh adopts it,
    // so a lost frame can still be replayed using its original sequence.
    return await this.open() ?? this.#ready(this.#socket!, JSON.stringify({ op: "refresh" }));
  }

  async command(data: object): Promise<Result> {
    await this.open();
    return this.read<Result>(this.#socket!, JSON.stringify(data));
  }

  detach(): void {
    const ws = this.#socket;
    this.#socket = undefined;
    if (ws && ws.readyState < WebSocket.CLOSING) ws.close();
  }
}

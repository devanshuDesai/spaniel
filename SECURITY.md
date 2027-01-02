# Security

## Report a problem

Do not open a public issue. Use "Report a vulnerability" on the Security tab of this repository. Say which version you use and how to repeat the problem.

Only the newest version on `main` gets corrections.

## What to know before you use it

- **The pictures are private data.** `spaniel watch --memory` writes pictures of your camera to disk without encryption. Protect the folder.
- **The video stays on your computer,** with one exception: `spaniel ask --second-url` sends pictures to the address that you give.
- **Two functions download files:** `spaniel models` gets the models and checks each file against a SHA-256 in the repository. `--low-bit` gets the kernels of FlashRT from the Hugging Face hub at a fixed revision, and it runs their code.
- **An address with a password is visible.** Other users of the same computer can see `rtsp://user:password@…` in the list of processes. The messages of `spaniel` do not have it.
- **The optional race player** opens YouTube only on request. Local video and imported logs stay in the browser. Keep question files private if they describe sensitive activity.
- **Example notifications are optional.** The kitchen example sends fixed alert text to your chosen topic only when you pass `--ntfy`. Anyone subscribed there could infer activity at home. Use a private topic.
- **The local API is optional.** `spaniel serve` binds to `127.0.0.1`. By default any local process can submit images and consume GPU time. Set `SPANIEL_TOKEN` to require a bearer token. Allow only trusted browser origins. Never expose the port directly to a network. Loopback HTTP does not use TLS.
- **Treat stream details as private.** Keep the bearer token, WebSocket ticket and stream IDs out of logs. Closing a stream releases its state. The engine can retain temporary image and model buffers in process memory. The server has no recording endpoint. JSONL exports can contain sensitive prompt text, answers and locations.
- **Run the playground on the same computer.** The example page submits sampled JPEGs to loopback. Stop the example and the service when finished. The TypeScript client requires an explicit token if the server uses one.
- **The answers can be wrong.** Do not use them for the safety of persons.

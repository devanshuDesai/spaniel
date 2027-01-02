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
- **There is no server and no login.** If you build one on top, you must control the access.
- **The answers can be wrong.** Do not use them for the safety of persons.

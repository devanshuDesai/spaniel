# Security

## Report a problem

Do not open a public issue. Use "Report a vulnerability" on the Security tab of this repository. Say which version you use and how to repeat the problem.

Only the newest version on `main` gets corrections.

## What to know before you use it

- **The pictures are private data.** `vq watch --memory` writes pictures of your camera to disk without encryption. Protect the folder.
- **The video stays on your computer,** with one exception: `vq ask --second-url` sends pictures to the address that you give.
- **Two functions download files:** `vq models` gets the models and checks each file against a SHA-256 in the repository. `--low-bit` gets the kernels of FlashRT from the Hugging Face hub at a fixed revision, and it runs their code.
- **An address with a password is visible.** Other users of the same computer can see `rtsp://user:password@…` in the list of processes. The messages of `vq` do not have it.
- **There is no server and no login.** If you build one on top, you must control the access.
- **The answers can be wrong.** Do not use them for the safety of persons.

# How to contribute

Thank you for your help. You can report a defect, correct a document, add a test on your GPU, or change the code.

## Set up

You need Linux, Python 3.11 or later, and `ffmpeg`. The tests need no GPU and no model.

```bash
python -m venv .venv
```

```bash
.venv/bin/pip install -e ".[engine,server,dev]" mypy
```

```bash
.venv/bin/python -m pytest -n auto
```

```bash
.venv/bin/ruff check .
```

With only `.[dev]` installed, pytest still exercises the core, configuration, CLI parsing, SDK imports and documentation. Install `.[engine,dev]` to run the service tests too. The development extra includes the server and OpenAPI test dependencies. The engine CI job requires the full service suite, including the walkthrough that uses Bash, curl, jq and FFmpeg.

## Check the public interfaces

Use Node 22.4+ and keep the Python virtual environment active. The service tests need loopback networking. The scripted engine reads pixel colors and exercises the real server. It does not test model accuracy. The optional browser test uses a local Chromium or Chrome with H.264 support. Set `CHROME` to the executable path if it is not called `chromium`.

```bash
source .venv/bin/activate
mypy --follow-imports=silent --check-untyped-defs src/spaniel src/vqcore/api.py
python -m openapi_spec_validator docs/openapi.yaml
(cd sdk/typescript && npm ci --ignore-scripts && npm test)
python -m pip install "playwright>=1.51,<2"
python tests/studio_smoke.py
```

For an API change, update [the contract](docs/openapi.yaml), [wire examples](docs/api.md) and [affected clients](sdk/README.md) together. Run the [cross-language test](sdk/README.md#check-the-clients-without-models) to compare the results. Keep the default CLI output suitable for an existing Unix pipeline.

## Before you open a pull request

1. Open an issue first if the change is large. Say what problem it solves.
2. Keep the pull request small. One pull request has one purpose.
3. Add a test that fails without your change.
4. Run all tests and `ruff`.
5. If you change a number, a threshold, or a compiled program, say how you measured it: the GPU, the driver, the command, and the result.
6. Do not commit result files, pictures, or videos. Put a result into the pull request or into an issue, and a maintainer adds it to the [wiki](../../wiki).

## Rules for the code

- **`vqcore` has no model.** It uses the standard library and numpy. `vqengine` imports `vqcore`. `benchmarks` and `evals` import both. No import goes in the other direction, and a test checks this.
- **Prefer to delete.** Add an option only if a user needs it now.
- **Check input at the edge.** The command line and the settings file check their values. The functions inside trust them.
- **A comment says why.** Give the reason for each number that is not obvious.
- **Failed experiments count too.** Write down in the [wiki](../../wiki) what did not work. Then nobody repeats it.

## Rules for the text

Write short sentences in plain English. Use one name for one thing. Give a measured result with its conditions, and say what nobody measured.

## New models

A default model needs a license from the list in `src/vqengine/models.py`. Add it to `MODELS`, and run `.venv/bin/python -m vqengine.lock make --only NAME`. This command records the revision and the checksum of each file.

## Licenses

Add only code and data with an open license. A script can download a test video with other terms, if `docs/licenses.md` names them.

Your contribution is under the [Apache License 2.0](LICENSE), as section 5 of the license says.

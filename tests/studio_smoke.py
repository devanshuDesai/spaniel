"""Optional browser smoke test. Run after npm run build in sdk/typescript."""
import asyncio
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from aiohttp import web
from pixel_engine import PixelEngine
from playwright.async_api import async_playwright, expect

from spaniel import Client
from spaniel.server import create_app
from vqengine.session import Runtime


async def check_recovery(page, port):
    """Hold or discard real loopback replies at the browser boundary."""
    run, apply, prompt = (page.locator(sel) for sel in ("#run", "#apply", "#prompt"))
    ready, release = asyncio.Event(), asyncio.Event()
    failures, frames = [], []

    async def intercept(route):
        method, url = route.request.method, route.request.url
        op = "frame" if "/frames?" in url else "edit" if method == "PUT" else "open" if url.endswith("/streams") else ""
        if method == "OPTIONS" or not op:
            return await route.continue_()
        mode = failures.pop(0)[1] if failures and failures[0][0] == op else "ok"
        if mode == "conflict":
            # A different sample has already occupied this sequence number.
            alternate = re.sub(r"time_ms=(\d+)", lambda m: f"time_ms={int(m[1])+1}", url)
            assert (await route.fetch(url=alternate)).ok
        response = None if mode == "fail" else await route.fetch()
        if mode == "conflict":
            assert response.status == 409 and (await response.json())["error"]["code"] == "sequence_conflict"
        if mode in ("hold", "fail"):
            ready.set()
            await asyncio.wait_for(release.wait(), 8)
        if mode in ("fail", "drop"):
            return await route.abort()
        if op == "frame" and response.ok:
            frames.append(await response.json())
        await route.fulfill(response=response)

    async def block(op, mode="hold"):
        ready.clear()
        release.clear()
        failures.append((op, mode))
        await run.click()
        await asyncio.wait_for(ready.wait(), 8)

    async def change(text):
        await prompt.fill(text)
        await apply.click()

    async def paused():
        await expect(page.locator("#reset")).to_be_enabled()
        await expect(run).to_have_text("Resume")

    async def one_frame(text):
        await block("frame")
        await run.click()
        release.set()
        await paused()
        assert frames[-1]["answers"]["live"]["question"] == text

    pattern = f"http://127.0.0.1:{port}/**"
    await page.route(pattern, intercept)
    try:
        await page.locator("#kind").select_option("count")
        # A failed open invalidates only edits from that attempt.
        await block("open", "fail")
        await change("Stale connection edit?")
        release.set()
        await expect(run).to_have_text("Run")
        await expect(run).to_be_enabled()
        await prompt.fill("New connection?")
        await one_frame("New connection?")
        await page.locator("#reset").click()
        await block("open")
        await change("Edit during connect?")
        release.set()
        await expect(page.locator("#version")).to_have_text("v2")
        await run.click()
        await paused()
        assert frames[-1]["answers"]["live"]["question"] == "Edit during connect?"

        await block("frame")
        await run.click()
        await change("Edit while pausing?")
        release.set()
        await paused()
        await expect(page.locator("#version")).to_have_text("v3")
        await change("Latest edit?")
        await expect(page.locator("#version")).to_have_text("v4")
        await one_frame("Latest edit?")

        # The initial request and both exact retries reach the service.
        before = frames[-1]
        failures.extend([("frame", "drop")] * 3)
        await run.click()
        await paused()
        await expect(page.locator("#message")).to_contain_text("reply")
        await change("After a missing frame?")
        await expect(page.locator("#version")).to_have_text("v5")
        await one_frame("After a missing frame?")
        assert frames[-1]["seq"] == before["seq"] + 2
        assert frames[-1]["time_ms"] == before["time_ms"] + 400

        failures.append(("edit", "drop"))
        await change("Did the edit arrive?")
        await paused()
        await expect(page.locator("#version")).to_have_text("v6")
        await expect(apply).to_be_disabled()
        await one_frame("Did the edit arrive?")

        before = frames[-1]
        failures.append(("frame", "conflict"))
        await run.click()
        await paused()
        await one_frame("Did the edit arrive?")
        assert frames[-1]["seq"] == before["seq"] + 2
        assert frames[-1]["time_ms"] == before["time_ms"] + 400

        # Revert while a paused, direct edit is still being processed.
        ready.clear()
        release.clear()
        failures.append(("edit", "hold"))
        await change("Revert this edit?")
        await asyncio.wait_for(ready.wait(), 8)
        await change("Did the edit arrive?")
        release.set()
        await paused()
        await expect(page.locator("#version")).to_have_text("v8")
        await one_frame("Did the edit arrive?")
        assert not failures
        async with page.expect_download() as download:
            await page.locator("#download").click()
        packets = [json.loads(line) for line in (await (await download.value).path()).read_text().splitlines()]
        recorded = [packet for packet in packets if packet["kind"] == "frame"]
        assert recorded[0]["answers"]["live"]["question"] == "Edit during connect?"
        assert recorded[-1]["answers"]["live"]["question"] == "Did the edit arrive?"
        assert all(a["time_ms"] < b["time_ms"] for a, b in zip(recorded, recorded[1:]))

        # The final frame was processed but its reply did not get into the log.
        # Complete the order question and retain both the first frame and the end.
        await page.locator("#seek").fill("12.6")
        await page.locator("#kind").select_option("order")
        failures.extend([("frame", "ok")] + [("frame", "drop")] * 3)
        await run.click()
        await expect(page.locator("#badge")).to_have_text("Complete")
        await expect(page.locator("#message")).to_contain_text("reply")
        await expect(page.locator("#evidence")).to_contain_text("Could not confirm both events")
        await expect(run).to_have_text("Replay")
        async with page.expect_download() as download:
            await page.locator("#download").click()
        packets = [json.loads(line) for line in (await (await download.value).path()).read_text().splitlines()]
        assert [(p["kind"], p["seq"]) for p in packets] == [("frame", 0), ("end", 2)]
        assert packets[1]["changes"][0]["evidence"]["reason"] == "insufficient_evidence"
        assert not failures
        await page.locator("#reset").click()
    finally:
        release.set()
        await page.unroute(pattern, intercept)


async def verify(browser, origin, port, engine):
    page = await browser.new_page(viewport={"width": 1320, "height": 880})
    page.set_default_timeout(8000)
    errors, urls = [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda request: urls.append(request.url))
    await page.goto(origin)
    await expect(page.locator("#run")).to_be_enabled()
    await expect(page.locator("#clock")).to_contain_text("0:13")
    await page.locator("#settings").click()
    await page.locator("#port").fill(str(port))
    await page.locator("#token").fill("test-studio")
    await page.locator("#test").click()
    await expect(page.locator("#check")).to_contain_text("Ready")
    await page.locator("#cancel").click()
    screenshots = os.environ.get("STUDIO_SCREENSHOTS")
    if screenshots:
        await page.evaluate("""window.presented = new Promise(resolve => {
            const video = document.querySelector("video");
            const check = (_, frame) => frame.mediaTime > 5 ? resolve(true) : video.requestVideoFrameCallback(check);
            video.requestVideoFrameCallback(check);
        }); true""")
        await page.locator("#seek").fill("5.60")
        await expect(page.locator("#clock")).to_contain_text("0:05")
        await asyncio.wait_for(page.evaluate("window.presented"), 5)
        await page.evaluate("document.fonts.ready")
        await page.screenshot(path=f"{screenshots}/playground.jpg", quality=92, full_page=True)
        await page.locator("#reset").click()
        await expect(page.locator("#clock")).to_contain_text("0:00")
    await page.locator("#run").click()
    await expect(page.locator("#stable")).to_have_text(re.compile("0|5"))
    await page.locator("#kind").select_option("boxes")
    await page.locator("#heat").check()
    await page.locator("#apply").click()
    await expect(page.locator("#version")).to_have_text("v2")
    await expect(page.locator("#stable")).to_have_text("90%")
    assert engine.detections and engine.detector.names == ["person"]
    await page.locator("#run").click()
    await expect(page.locator("#run")).to_have_text("Resume")
    await expect(page.locator("#reset")).to_be_enabled()
    assert await page.locator("#overlay").evaluate("c => c.getContext('2d').getImageData(0, 0, c.width, c.height).data.some(n => n > 0)")
    async with page.expect_download() as download:
        await page.locator("#download").click()
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "packets.jsonl"
        await (await download.value).save_as(path)
        packets = [json.loads(line) for line in path.read_text().splitlines()]
        assert packets[0]["answers"]["live"]["type"] == "count"
        assert packets[-1]["answers"]["live"]["type"] == "boxes"
        assert len({r["seq"] for r in packets if r["kind"] == "frame"}) == sum(r["kind"] == "frame" for r in packets)
    await page.locator("#kind").select_option("choice")
    await page.locator("#choices").fill("one")
    await page.locator("#apply").click()
    await expect(page.locator("#message")).to_contain_text("choice")
    await expect(page.locator("#version")).to_have_text("v2")
    await page.locator("#choices").fill("one, two")
    await page.locator("#apply").click()
    await expect(page.locator("#version")).to_have_text("v3")
    await page.locator("#settings").click()
    await page.locator("#token").fill("changed")
    await page.locator("#token").fill("test-studio")
    await page.locator("#cancel").click()
    await expect(page.locator("#run")).to_have_text("Run")
    await expect(page.locator("#download")).to_be_enabled()
    await check_recovery(page, port)
    await page.locator("#seek").fill("12.6")
    await page.locator("#kind").select_option("order")
    await expect(page.locator("#hint")).to_be_visible()
    await expect(page.locator("#prompt")).to_have_value(re.compile("before"))
    await page.locator("#run").click()
    await expect(page.locator("#badge")).to_have_text("Complete")
    await expect(page.locator("#evidence")).to_contain_text("Could not confirm both events")
    await expect(page.locator("#stable")).to_have_text("Unknown")
    await page.locator("#kind").select_option("count")
    await page.locator("[data-clip=parking]").click()
    await expect(page.locator("#clock")).to_contain_text("0:07")
    await expect(page.locator("#prompt")).to_have_value("How many cars are visible?")
    await page.locator("#kind").select_option("choice")
    await expect(page.locator("#prompt")).to_have_value("Where is the red car?")
    await expect(page.locator("#choices")).to_have_value("left, center, right, not visible")
    await page.locator("[data-clip=conveyor]").click()
    await expect(page.locator("#clock")).to_contain_text("0:12")
    await page.set_viewport_size({"width": 390, "height": 844})
    assert await page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    if screenshots:
        await page.screenshot(path=f"{screenshots}/playground-mobile.png", full_page=True)
    assert not errors, errors
    assert all(url.startswith(("http://127.0.0.1:", "blob:http://127.0.0.1:")) for url in urls)
    await page.close()


async def main():
    root = Path(__file__).resolve().parents[1]
    assets = await asyncio.create_subprocess_exec("node", "examples/studio/server.mjs", cwd=root,
                                                  env={**os.environ, "STUDIO_PORT": "0"}, stdout=asyncio.subprocess.PIPE)
    try:
        origin = (await assets.stdout.readline()).decode().strip()
        engine, client = PixelEngine(), Client()
        client._runtime = Runtime(engine, shared=True)
        runner = web.AppRunner(create_app(client, token="test-studio", origins=[origin]), access_log=None)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", port=0).start()
            async with async_playwright() as p:
                browser = await p.chromium.launch(executable_path=os.getenv("CHROME") or shutil.which("chromium"))
                try:
                    await verify(browser, origin, runner.addresses[0][1], engine)
                finally:
                    await browser.close()
        finally:
            await runner.cleanup()
    finally:
        assets.terminate()
        await assets.wait()
    print("Chromium desktop and mobile checks passed")


if __name__ == "__main__":
    asyncio.run(main())

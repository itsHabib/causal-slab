#!/usr/bin/env python3
"""Drive live and file-mode labs in Chromium. Install Playwright and Chromium first."""
import argparse
import os
from pathlib import Path
import subprocess

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def exercise(page, url, name):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
    get = page.locator
    if url.startswith("http:"):
        pending = []
        page.route("**/api/replay?*", lambda route: pending.append(route), times=1)
        with page.expect_request("**/api/replay?*"):
            page.goto(url, wait_until="domcontentloaded")
        expect(get("#previous")).to_be_disabled(timeout=1000)
        expect(get("#next")).to_be_disabled(timeout=1000)
        pending[0].continue_()
    else:
        page.goto(url)
    expect(get("#difference")).to_have_text("+768")
    expect(get("#joined")).to_have_text("[273]")
    expect(get("#used")).to_contain_text("201 / 240")
    page.screenshot(path=ROOT / "target" / (name + ".png"), full_page=True)
    get("#mmu-rail button").first.focus()
    page.keyboard.press("ArrowRight")
    expect(get("#inspector")).to_contain_text("superseded")
    for profile in ("openai", "gemini", "anthropic"):
        get("#profile").select_option(profile)
        expect(get("#replay")).to_have_attribute("aria-busy", "false")
        expect(get("#aligned")).to_have_text("1,836" if profile == "anthropic" else "1,792")
        if page.evaluate("document.documentElement.scrollWidth > window.innerWidth"):
            raise AssertionError(f"{name} layout overflow in {profile}")
    expect(get("#mmu-rail .marked")).to_have_count(4)
    get('[data-size="96"]').click()
    expect(get("#used")).to_contain_text("59 / 96")
    get("#pause").click()
    expect(get("#turn")).to_contain_text("Cold wake")
    expect(get("#aligned")).to_have_text("0")
    expect(get("#dead")).to_have_text("0")
    get("summary").click()
    expect(get("#debt")).to_contain_text("301 seconds")
    page.screenshot(path=ROOT / "target" / (name + "-idle.png"), full_page=True)
    get("#next").click()
    expect(get("#turn")).to_contain_text("04 / 08")
    get("#steps button").last.click()
    expect(get("#next")).to_be_disabled()
    get("#right").fill("space")
    expect(get("#fence")).to_contain_text("boundary held")
    get("#left").fill("hello")
    get("#right").fill(" world")
    expect(get("#joined")).to_have_text("[265]")
    get("#reset").click()
    expect(get("#difference")).to_have_text("+768")
    expect(get("#joined")).to_have_text("[273]")
    if errors:
        raise AssertionError(errors)
    print(name, "verified settings, markup, TTL, budget and seam")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", help="use chrome for a system Chrome install")
    args = parser.parse_args()
    with subprocess.Popen(["node", "lab/server.mjs"], cwd=ROOT, text=True, stdout=subprocess.PIPE,
                          env={**os.environ, "PORT": "0"}) as server:
        try:
            url = server.stdout.readline().strip().split()[-1]
            with sync_playwright() as p:
                browser = p.chromium.launch(channel=args.channel, headless=True)
                for surface, link in [("live", url), ("file", (ROOT / "lab/index.html").as_uri())]:
                    for view, w, h in [("desktop", 1300, 940), ("phone", 390, 844)]:
                        page = browser.new_page(viewport={"width": w, "height": h})
                        exercise(page, link, surface + "-" + view)
                        page.close()
                browser.close()
        finally:
            server.terminate()
            if server.wait(timeout=10) != 0:
                raise RuntimeError("lab failed to shut down cleanly")


if __name__ == "__main__":
    main()

"""Visit the live Streamlit app in a real browser so Community Cloud counts it as traffic, and wake it if it is asleep.

Streamlit Community Cloud puts an app to sleep after 12 hours without a visit and has no "always on" setting. This script is run
by a GitHub Actions schedule (see .github/workflows/keep_awake.yml) every 6 hours:
  1. open the app URL in headless Chromium;
  2. if the "this app has gone to sleep" page appears, click its wake-up button;
  3. wait until the app's own title is visible (the app runs inside an iframe, so every frame is checked);
  4. stay on the page for a few seconds, then exit 0.  If the app never comes up, exit 1 so GitHub e-mails you.

Environment variables (all optional):  APP_URL, READY_TEXT, WAKE_BUTTON, WAKE_TIMEOUT_S, STAY_S
Run locally:  pip install playwright && playwright install chromium && python scripts/keep_awake.py
"""
from __future__ import annotations

import os
import sys
import time

from playwright.sync_api import Page, sync_playwright

APP_URL = os.environ.get("APP_URL", "https://growth-experimentation-platform.streamlit.app")
READY_TEXT = os.environ.get("READY_TEXT", "Growth Experimentation Platform")      # the sidebar title shown only when the app is running
WAKE_BUTTON = os.environ.get("WAKE_BUTTON", "get this app back up")              # part of the sleeping page's button label
WAKE_TIMEOUT_S = float(os.environ.get("WAKE_TIMEOUT_S", "240"))                  # a cold start can take a couple of minutes
STAY_S = float(os.environ.get("STAY_S", "15"))                                   # remain connected briefly so the visit registers


def _visible_anywhere(page: Page, text: str) -> bool:
    """True if the text is visible in the page or in any iframe (Community Cloud runs the app inside an iframe)."""
    for frame in page.frames:
        try:
            if frame.get_by_text(text, exact=False).first.is_visible():
                return True
        except Exception:                                                        # a frame can be mid-navigation; just try again later
            continue
    return False


def _click_wake_button(page: Page) -> bool:
    for frame in page.frames:
        try:
            button = frame.get_by_role("button", name=WAKE_BUTTON, exact=False).first
            if button.is_visible():
                button.click()
                return True
        except Exception:
            continue
    return False


def visit() -> int:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        print(f"Opening {APP_URL}")
        page.goto(APP_URL, wait_until="domcontentloaded", timeout=60_000)
        deadline = time.time() + WAKE_TIMEOUT_S
        woke = False
        while time.time() < deadline:
            if _visible_anywhere(page, READY_TEXT):
                print("The app is awake" + (" (it was asleep; woken by this visit)" if woke else "") + ".")
                page.wait_for_timeout(int(STAY_S * 1000))
                browser.close()
                return 0
            if not woke and _click_wake_button(page):
                print("The app was asleep: clicked the wake-up button, waiting for it to start...")
                woke = True
            page.wait_for_timeout(2_000)
        print(f"FAILED: the app did not show '{READY_TEXT}' within {WAKE_TIMEOUT_S:.0f} s.")
        page.screenshot(path="keep_awake_failure.png")
        browser.close()
        return 1


if __name__ == "__main__":
    sys.exit(visit())

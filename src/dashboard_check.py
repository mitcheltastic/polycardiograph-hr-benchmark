"""Headless check of the dashboard (Playwright is not installed; uses headless Chrome/Edge instead).

For each tab (#hash routing) the page is rendered headless; the page itself records JS errors in
window.__errors and sets <body data-status="ok"|"errors">, which is read back via --dump-dom.
Console output is captured from Chrome's stderr log. Screenshots go to 07_dashboard/screenshots/.
"""
from __future__ import annotations

import logging
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import quote

from . import config as C

log = logging.getLogger(__name__)
OUT = C.WORKSPACE / "07_dashboard"
BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]
TABS = ["overview", "explore", "sensors", "models", "subjects", "agreement", "methods"]
SHOTS = {"overview": "01_overview.png", "models": "02_models.png", "agreement": "03_agreement.png"}


def browser() -> str | None:
    return next((b for b in BROWSERS if Path(b).exists()), None)


def url(tab: str) -> str:
    p = (OUT / "index.html").resolve().as_posix()
    return "file:///" + quote(p, safe="/:") + f"#{tab}"


def run(args: list[str], timeout=120) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")


def main() -> dict:
    b = browser()
    if not b:
        log.info("no headless browser found; skipping dashboard check")
        return {"skipped": True}
    prof = tempfile.mkdtemp(prefix="dash_chk_")
    base = [b, "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={prof}", "--hide-scrollbars",
            "--virtual-time-budget=15000", "--enable-logging=stderr", "--v=0"]
    res = {}
    try:
        for tab in TABS:
            p = run(base + ["--dump-dom", url(tab)])
            m = re.search(r'<body[^>]*data-status="([a-z]+)"', p.stdout)
            console_err = [ln for ln in p.stderr.splitlines() if "CONSOLE" in ln and re.search(r"error|uncaught", ln, re.I)]
            res[tab] = {"status": m.group(1) if m else "unknown", "console_errors": console_err,
                        "plots": len(re.findall(r'class="[^"]*js-plotly-plot', p.stdout))}
            log.info("tab %-10s status=%s plotly-divs=%d console-errors=%d", tab, res[tab]["status"], res[tab]["plots"], len(console_err))
            for ln in console_err[:5]:
                log.info("   %s", ln[:300])
        sd = OUT / "screenshots"
        sd.mkdir(exist_ok=True)
        for tab, fn in SHOTS.items():
            p = run(base + ["--window-size=1440,2200", f"--screenshot={sd / fn}", url(tab)])
            log.info("screenshot %s: %s", fn, "ok" if (sd / fn).exists() else p.stderr[-300:])
    finally:
        shutil.rmtree(prof, ignore_errors=True)
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    main()

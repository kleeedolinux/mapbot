"""mapbot collector: visits public Instagram map pages without login and saves their recent posts.

Sources (tried in the order given by --sources):
  ig   the public logged-out view of instagram.com in a plain headless browser (profile grid + embed)
  isv  insta-stories-viewer.com, an alternative viewer whose robots.txt allows crawling
       (Crawl-delay: 175 is honoured). Its post list often never loads; kept as a fallback.

No login, no captcha solving, no anti-bot evasion: a source that shows a challenge is skipped.

Usage:  python bot/scrape.py [--pages bot/pages.json] [--limit N] [--discover 40] [--sources ig,isv]
Output: data/posts.jsonl (one post per line), data/raw/<id>.jpg, data/pages_state.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sys
import time
from pathlib import Path

from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
POSTS = DATA / "posts.jsonl"
STATE = DATA / "pages_state.json"

MAP_WORDS = re.compile(r"map|mapa|carto|atlas|geograf|geograph|geo_|geo\.|_geo|\.geo", re.I)
BR_WORDS = re.compile(r"mapas|tem[aá]tico|mapa_|mapa\.|brasil|geografia|mundo|curios|cartografia|_br$|\.br$|br_", re.I)
MONTHS = {m: i + 1 for i, m in enumerate(
    "January February March April May June July August September October November December".split())}
ISV_DELAY = 175  # seconds, from insta-stories-viewer.com/robots.txt


def find_chrome() -> str | None:
    env = os.environ.get("MAPBOT_CHROME") or os.environ.get("DD_CHROME")
    if env and Path(env).exists():
        return env
    base = Path.home() / "AppData/Local/ms-playwright"
    hits = sorted(base.glob("chromium-*/chrome-win*/chrome.exe")) if base.exists() else []
    return str(hits[-1]) if hits else None  # None -> playwright's own browser


def asset_key(url: str) -> str:
    """Stable id of a CDN picture: the same post image keeps it in every size and format."""
    m = re.search(r"/(\d+_\d+)_\d+_n\.", url.split("?")[0])
    return m.group(1) if m else url.split("?")[0].rsplit("/", 1)[-1]


def parse_date(alt: str) -> str | None:
    m = re.search(r" on (\w+) (\d{1,2}), (\d{4})", alt or "")
    if m and m.group(1) in MONTHS:
        return f"{m.group(3)}-{MONTHS[m.group(1)]:02d}-{int(m.group(2)):02d}"
    return None


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf8").splitlines() if l.strip()] if p.exists() else []


class Blocked(Exception):
    pass


GRID_JS = """(handle) => {
  const out = [];
  for (const a of document.querySelectorAll('a[href*="/p/"]')) {
    const href = a.getAttribute('href') || '';
    const m = href.match(/^\\/([\\w.]+)\\/p\\/([\\w-]+)/) || href.match(/^()\\/p\\/([\\w-]+)/);
    const img = a.querySelector('img');
    if (!m || !img) continue;
    if (m[1] && m[1].toLowerCase() !== handle.toLowerCase()) continue;
    let best = img.currentSrc || img.src, bw = img.naturalWidth || 0;
    for (const part of (img.getAttribute('srcset') || '').split(',')) {
      const [u, w] = part.trim().split(/\\s+/);
      const n = parseInt(w || '0');
      if (u && n > bw) { best = u; bw = n; }
    }
    out.push({ code: m[2], src: best, w: bw, alt: img.alt || '' });
  }
  return out;
}"""


async def ig_profile(ctx, handle: str) -> dict:
    """Public profile page: up to 12 recent posts + suggested accounts."""
    pg = await ctx.new_page()
    suggested: list[dict] = []

    async def on_resp(r):
        if "/graphql" in r.url and r.request.method == "POST" and "AYML" in (r.request.post_data or ""):
            try:
                d = await r.json()
                suggested.extend(d["data"]["xig_user_by_igid_v2"]["ayml_logged_out"] or [])
            except Exception:
                pass

    pg.on("response", lambda r: asyncio.ensure_future(on_resp(r)))
    try:
        resp = await pg.goto(f"https://www.instagram.com/{handle}/", wait_until="domcontentloaded", timeout=60000)
        if resp and resp.status == 429:
            raise Blocked("429 on profile page")
        if "/accounts/login" in pg.url or "/challenge" in pg.url:
            raise Blocked(f"redirected to {pg.url[:60]}")
        try:
            await pg.wait_for_selector('a[href*="/p/"] img', timeout=20000)
        except Exception:
            body = (await pg.inner_text("body"))[:400]
            if "isn't available" in body or "Page Not Found" in body or "may be broken" in body:
                return {"status": "missing", "posts": [], "suggested": []}
            if "Log in" in body and "Sign up" in body and handle not in (await pg.title()).lower():
                raise Blocked("login wall")
            return {"status": "empty", "posts": [], "suggested": suggested}
        await pg.wait_for_timeout(2500)
        await pg.mouse.wheel(0, 2500)
        await pg.wait_for_timeout(2000)
        posts = await pg.evaluate(GRID_JS, handle)
        title = await pg.title()
        name = re.sub(r"\s*\(@.*", "", title).strip() or handle
        return {"status": "ok", "posts": posts, "suggested": suggested, "name": name}
    finally:
        await pg.close()


async def ig_embed_captions(browser, handle: str) -> dict[str, str]:
    """Profile embed: full captions of the newest posts, keyed by CDN asset id.

    Runs in its own clean context: after a profile visit the embed stays empty in the same one."""
    ectx = await browser.new_context(locale="en-US", viewport={"width": 1200, "height": 2000})
    pg = await ectx.new_page()
    try:
        await pg.goto(f"https://www.instagram.com/{handle}/embed/", wait_until="domcontentloaded", timeout=60000)
        rows = []
        for _ in range(8):
            await pg.wait_for_timeout(2000)
            rows = await pg.eval_on_selector_all(
                "img", "els => els.map(e => [e.currentSrc || e.src, e.alt || ''])")
            rows = [r for r in rows if "profile picture" not in r[1] and "cdninstagram" in r[0] or "fbcdn" in r[0]]
            if rows:
                break
        return {asset_key(u): alt for u, alt in rows if alt}
    finally:
        await ectx.close()


_isv_last = 0.0


async def isv_profile(ctx, handle: str) -> dict:
    """Alternative viewer. Honours its Crawl-delay; gives up when the post list does not load."""
    global _isv_last
    wait = ISV_DELAY - (time.time() - _isv_last)
    if wait > 0:
        print(f"    isv: crawl-delay, waiting {wait:.0f}s", flush=True)
        await asyncio.sleep(wait)
    _isv_last = time.time()
    pg = await ctx.new_page()
    try:
        await pg.goto(f"https://insta-stories-viewer.com/{handle}/", wait_until="load", timeout=60000)
        if await pg.locator("#captcha *").count():
            raise Blocked("isv shows a captcha")
        await pg.wait_for_timeout(8000)
        tab = pg.get_by_text("Publications", exact=True)
        if not await tab.count():
            return {"status": "empty", "posts": [], "suggested": []}
        await tab.first.click()
        try:
            await pg.wait_for_function(
                "document.querySelectorAll('.profile__tabs-posts img[src*=\"img2.php\"]').length > 0", timeout=45000)
        except Exception:
            return {"status": "empty", "posts": [], "suggested": []}
        rows = await pg.eval_on_selector_all(
            ".profile__tabs-posts img[src*='img2.php']", "els => els.map(e => [e.src, e.alt || '', e.naturalWidth])")
        posts = [{"code": "isv" + str(abs(hash(u)) % 10**10), "src": u, "w": w, "alt": alt} for u, alt, w in rows]
        return {"status": "ok", "posts": posts, "suggested": [], "name": handle}
    finally:
        await pg.close()


async def download(ctx, url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 2000:
        return True
    for attempt in range(2):
        try:
            r = await ctx.request.get(url, timeout=40000)
            if r.ok:
                body = await r.body()
                if len(body) > 2000:
                    dest.write_bytes(body)
                    return True
        except Exception:
            pass
        await asyncio.sleep(2 + attempt * 3)
    return False


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", default=str(ROOT / "bot" / "pages.json"))
    ap.add_argument("--limit", type=int, default=0, help="stop after N pages with posts (0 = all)")
    ap.add_argument("--discover", type=int, default=40, help="max extra map pages to add from suggestions")
    ap.add_argument("--sources", default="ig,isv")
    ap.add_argument("--only", default="", help="comma list of handles")
    ap.add_argument("--refresh", action="store_true", help="revisit pages already done")
    ap.add_argument("--headful", action="store_true")
    a = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    seeds = json.loads(Path(a.pages).read_text(encoding="utf8"))
    state: dict = json.loads(STATE.read_text(encoding="utf8")) if STATE.exists() else {}
    have = {p["id"] for p in load_jsonl(POSTS)}
    queue = [dict(s, origin="seed") for s in seeds]
    if a.only:
        want = set(a.only.split(","))
        queue = [q for q in queue if q["handle"] in want] or [{"handle": h, "country": "intl", "origin": "cli"} for h in want]
    # pages discovered in earlier runs
    for h, st in state.items():
        if st.get("origin") == "discovered" and h not in {q["handle"] for q in queue} and not a.only:
            queue.append({"handle": h, "country": st.get("country", "intl"), "origin": "discovered"})
    queued = {q["handle"].lower() for q in queue}
    discovered = sum(1 for q in queue if q["origin"] == "discovered")
    sources = [s for s in a.sources.split(",") if s]
    ok_pages = blocked_streak = 0

    async with async_playwright() as p:
        chrome = find_chrome()
        browser = await p.chromium.launch(headless=not a.headful, **({"executable_path": chrome} if chrome else {}))
        ctx = await browser.new_context(locale="en-US", viewport={"width": 1280, "height": 2200}, device_scale_factor=2)
        i = 0
        while i < len(queue):
            q = queue[i]
            i += 1
            h = q["handle"]
            st = state.get(h, {})
            if st.get("status") in ("ok", "missing") and not a.refresh:
                continue
            print(f"[{i}/{len(queue)}] @{h} ({q['country']}, {q['origin']})", flush=True)
            res, used = None, None
            for src in sources:
                try:
                    res = await (ig_profile if src == "ig" else isv_profile)(ctx, h)
                    used = src
                    if res["status"] in ("ok", "missing", "empty"):
                        break  # isv is only a fallback for when ig refuses or errors
                except Blocked as e:
                    print(f"    {src}: blocked ({e})", flush=True)
                    res = {"status": "blocked", "posts": [], "suggested": []}
                    if src == "ig":
                        blocked_streak += 1
                except Exception as e:
                    print(f"    {src}: error {str(e)[:100]}", flush=True)
                    res = {"status": "error", "posts": [], "suggested": []}
            if res["status"] == "ok":
                blocked_streak = 0
                caps = {}
                if used == "ig":
                    try:
                        caps = await ig_embed_captions(browser, h)
                    except Exception as e:
                        print(f"    embed: {str(e)[:80]}", flush=True)
                new = 0
                with POSTS.open("a", encoding="utf8") as f:
                    for po in res["posts"]:
                        pid = f"{h}_{po['code']}"
                        if pid in have:
                            continue
                        if not await download(ctx, po["src"], RAW / f"{pid}.jpg"):
                            continue
                        rec = {"id": pid, "page": h, "page_name": res.get("name", h), "country": q["country"],
                               "code": po["code"], "url": f"https://www.instagram.com/p/{po['code']}/" if used == "ig" else f"https://www.instagram.com/{h}/",
                               "alt": po["alt"], "caption": caps.get(asset_key(po["src"]), ""),
                               "date": parse_date(po["alt"]), "source": used, "fetched": int(time.time())}
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        have.add(pid)
                        new += 1
                print(f"    {used}: {len(res['posts'])} posts, {new} new, {len(caps)} captions", flush=True)
                ok_pages += 1
                for s in res["suggested"]:
                    u = (s.get("username") or "").lower()
                    text = f"{u} {s.get('full_name', '')}"
                    if u and u not in queued and discovered < a.discover and MAP_WORDS.search(text) and not a.only:
                        c = "br" if BR_WORDS.search(text) else "intl"
                        queue.append({"handle": u, "country": c, "origin": "discovered"})
                        queued.add(u)
                        discovered += 1
                        state[u] = {"status": "new", "origin": "discovered", "country": c, "via": h}
                        print(f"    + discovered @{u} ({s.get('full_name', '')}) [{c}]", flush=True)
            else:
                print(f"    -> {res['status']}", flush=True)
            state[h] = {**st, "status": res["status"], "origin": q["origin"], "country": q["country"],
                        "source": used, "name": res.get("name", h), "posts": len(res["posts"]), "at": int(time.time())}
            STATE.write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding="utf8")
            if blocked_streak >= 3:
                print("Instagram is refusing the logged-out view (3 pages in a row). Stopping; run again later.", flush=True)
                break
            if a.limit and ok_pages >= a.limit:
                break
            await asyncio.sleep(random.uniform(7, 12))
        await browser.close()
    print(f"done: {ok_pages} pages ok this run, {len(have)} posts in total", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

"""Browser check of the built site (run after site/build.py): per page, console errors and warnings, failed or >= 400
requests, KaTeX errors, broken images and horizontal overflow at 1440 and 390 px, plus full-page screenshots.
Needs Playwright with Chromium (pip install playwright; python -m playwright install chromium).
Pass: every list empty, every count of errors 0, overflow 0.
usage: python site/check_browser.py _site <screenshot dir> [page ...]"""
import sys, json, pathlib, threading, http.server, functools
from playwright.sync_api import sync_playwright
root, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
pages = sys.argv[3:] or sorted(p.stem for p in root.glob('*.html'))
class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


srv = http.server.ThreadingHTTPServer(('127.0.0.1', 8765), functools.partial(QuietHandler, directory=str(root)))
threading.Thread(target=srv.serve_forever, daemon=True).start()
res = {}
with sync_playwright() as p:
    b = p.chromium.launch()
    for name in pages:
        r = dict(console=[], failed=[], bad_status=[])
        for w, h, tag in ((1440, 900, 'wide'), (390, 844, 'phone')):
            pg = b.new_page(viewport=dict(width=w, height=h))
            pg.on('console', lambda m: r['console'].append(m.text) if m.type in ('error', 'warning') else None)
            pg.on('requestfailed', lambda q: r['failed'].append(q.url))
            pg.on('response', lambda s: r['bad_status'].append((s.status, s.url)) if s.status >= 400 else None)
            pg.goto(f'http://127.0.0.1:8765/{name}.html', wait_until='networkidle')
            pg.wait_for_timeout(400)
            r[f'katex_{tag}'] = pg.evaluate("document.querySelectorAll('.katex').length")
            r[f'katex_err_{tag}'] = pg.evaluate("document.querySelectorAll('.katex-error').length")
            r[f'overflow_{tag}'] = pg.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
            r[f'broken_img_{tag}'] = pg.evaluate("[...document.images].filter(i => !i.complete || i.naturalWidth === 0).map(i => i.src)")
            pg.screenshot(path=str(out / f'{name}_{tag}.png'), full_page=True)
            pg.close()
        res[name] = r
    b.close()
srv.shutdown()
print(json.dumps(res, indent=1))
ok = all(not r['console'] and not r['failed'] and not r['bad_status'] and all(r[f'{k}_{t}'] in (0, []) for k in ('katex_err', 'overflow', 'broken_img') for t in ('wide', 'phone')) for r in res.values())
print('BROWSER CHECK', 'PASS' if ok else 'FAIL')

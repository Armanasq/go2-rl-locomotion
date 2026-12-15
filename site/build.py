"""Build the research website into _site/ and check it.

Pages are article fragments in site/pages/<slug>.html:
    <!-- title: Problem formulation -->
    <!-- description: one sentence for search engines and link previews -->
    <article> ... </article>
The build wraps each in the shared shell (header, navigation, contents column generated from the h2/h3 ids, footer),
copies site/assets, site/vendor, site/data and every repository file a page references (figures/, media/, runs/, ...),
and fails on: a missing page or asset, a link to a missing page or anchor, duplicate ids, an h2/h3 without an id, an
image without alt text, a video without a caption, unbalanced \\( \\) or \\[ \\], and the writing rules the project keeps
(list items ending in a full stop, a short list of inflated words).
usage: python3 site/build.py [--out _site]   (standard library only)"""
import html, json, pathlib, re, shutil, sys

SITE = pathlib.Path(__file__).resolve().parent
REPO = SITE.parent
OUT = REPO / (sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else '_site')
GITHUB = 'https://github.com/Armanasq/go2-rl-locomotion'

PAGES = [('index', 'Overview'), ('formulation', 'Formulation'), ('implementation', 'Implementation'),
         ('experiments', 'Experiments'), ('dynamics', 'Learning dynamics'), ('results', 'Results'),
         ('failures', 'Failures'), ('reproduce', 'Reproduce'), ('references', 'References')]
INFLATED = ['leverage', 'utilize', 'utilise', 'delve', 'seamless', 'cutting-edge', 'state-of-the-art', 'synerg',
            'holistic', 'groundbreaking', 'revolutionary', 'game-changing', 'unlock', 'showcase',
            'it is important to note', 'it is worth noting', 'in conclusion', 'furthermore', 'moreover',
            'plays a crucial role', 'a testament to', 'robust and', 'comprehensive']

GROUPS = [('Home', 'home', [('index', 'Overview')]),
          ('Research', 'doc', [('formulation', 'Problem & formulation'), ('implementation', 'Implementation')]),
          ('Experiments', 'flask', [('experiments', 'Design & training'), ('results', 'Results')]),
          ('Analysis', 'chart', [('dynamics', 'Learning dynamics'), ('failures', 'Failure analysis')]),
          ('Resources', 'book', [('reproduce', 'Reproduce'), ('references', 'References')])]
TOPNAV = [('index', 'Home'), ('formulation', 'Method'), ('experiments', 'Experiments'), ('dynamics', 'Dynamics'),
          ('results', 'Results'), ('failures', 'Failures'), ('reproduce', 'Reproduce')]
ICON = {'home': '<path d="M3 10.5 12 3l9 7.5"/><path d="M5 9v11h5v-6h4v6h5V9"/>',
        'doc': '<path d="M6 3h8l5 5v13H6z"/><path d="M14 3v5h5M9 13h6M9 17h6"/>',
        'flask': '<path d="M9 3h6M10 3v6l-5.6 9.6A1.6 1.6 0 0 0 5.8 21h12.4a1.6 1.6 0 0 0 1.4-2.4L14 9V3M7.5 15h9"/>',
        'chart': '<path d="M4 4v16h16"/><path d="m7.5 15 3.5-4.5 3 2.5 5-6.5"/>',
        'book': '<path d="M5 4.5A1.5 1.5 0 0 1 6.5 3H19v15H6.5A1.5 1.5 0 0 0 5 19.5z"/><path d="M5 19.5A1.5 1.5 0 0 0 6.5 21H19v-3"/>'}
GH = ('<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17'
      '.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08'
      '.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36'
      '-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 '
      '2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01'
      ' 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8z"/></svg>')
MARK = ('<svg class="mark" viewBox="0 0 30 22" aria-hidden="true"><rect x="1" y="1" width="13" height="3.6" rx="1.8" fill="#1d4ed8"/>'
        '<rect x="15" y="6.4" width="14" height="3.6" rx="1.8" fill="#111827"/><rect x="15" y="11.8" width="13" height="3.6" rx="1.8" '
        'fill="#111827"/><rect x="1" y="17.2" width="14" height="3.6" rx="1.8" fill="#1d4ed8"/></svg>')

SHELL = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · Go2 RL Locomotion</title>
<meta name="description" content="{description}">
<link rel="stylesheet" href="vendor/katex/katex.min.css">
<link rel="stylesheet" href="assets/site.css">
<script defer src="vendor/katex/katex.min.js"></script>
<script defer src="vendor/katex/auto-render.min.js"></script>
<script defer src="assets/site.js"></script>{extra_head}
</head>
<body>
<header class="topbar">
<a class="brand" href="index.html">{mark}Go2 RL Locomotion <span class="tag">Dec 2026</span></a>
<nav class="topnav" aria-label="Main">{topnav}</nav>
<a class="gh" href="{github}" aria-label="Source code on GitHub">{gh}</a>
</header>
<div class="layout">
<aside class="sidebar"><div class="side-inner">
<nav aria-label="Pages">{side}</nav>
<a class="side-foot" href="{github}">{gh}<div><b>Open source</b><span>Code, configurations, checkpoints and logs</span></div></a>
</div></aside>
<main class="main">
{article}
</main>
</div>
<footer class="site-footer">
Arman Asgharpoor Golroudbari. Every number on this site is read from a file in the <a href="{github}">repository</a>;
figures and videos come from the training runs and evaluations recorded there. Built {built} from commit <code>{commit}</code>.
</footer>
</body>
</html>
"""


def fail(errors, msg):
    errors.append(msg)


def strip_tags(s):
    return re.sub(r'<[^>]+>', '', s)


def main():
    errors, warnings = [], []
    # No deletes (standing rule: deletes only inside ~/go2-nav-sim). Files are overwritten in place; a file removed from
    # the sources stays in a local _site until removed by hand. CI builds into a fresh checkout.
    OUT.mkdir(parents=True, exist_ok=True)
    for d in ('assets', 'vendor', 'data'):
        if (SITE / d).exists():
            shutil.copytree(SITE / d, OUT / d, dirs_exist_ok=True)
    (OUT / '.nojekyll').write_text('')
    import subprocess, datetime
    try:
        commit = subprocess.run(['git', '-C', str(REPO), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip() or 'uncommitted'
    except OSError:
        commit = 'unknown'
    built = datetime.date.today().isoformat()
    ids_by_page, bodies, refs = {}, {}, set()
    for slug, label in PAGES:
        p = SITE / 'pages' / f'{slug}.html'
        if not p.exists():
            fail(errors, f'missing page {p.relative_to(REPO)}'); continue
        src = p.read_text()
        meta = dict(re.findall(r'<!--\s*(title|description|head):\s*(.*?)\s*-->', src, re.S))
        m = re.search(r'<article.*?</article>', src, re.S)
        if not m or 'title' not in meta:
            fail(errors, f'{slug}: needs <!-- title: --> and one <article>'); continue
        art = m.group(0)
        ids = re.findall(r'\sid="([^"]+)"', art)
        dup = {i for i in ids if ids.count(i) > 1}
        if dup:
            fail(errors, f'{slug}: duplicate ids {sorted(dup)}')
        ids_by_page[slug] = set(ids)
        toc = []
        for lvl, attrs, inner in re.findall(r'<h([23])([^>]*)>(.*?)</h\1>', art, re.S):
            hid = re.search(r'id="([^"]+)"', attrs)
            if not hid:
                fail(errors, f'{slug}: h{lvl} without id: {strip_tags(inner)[:60]}'); continue
            text = re.sub(r'<span class="n">.*?</span>', '', inner); text = strip_tags(text).strip()
            if lvl == '2':
                toc.append(f'<li><a href="#{hid.group(1)}">{text}</a></li>')
        cur = ' aria-current="page"'
        topnav = ''.join(f'<a href="{p_}.html"{cur if p_ == slug else ""}>{l}</a>' for p_, l in TOPNAV)
        side = []
        for g, icon, items in GROUPS:
            lis = []
            for p_, l in items:
                sec = f'<ol class="sec">{"".join(toc)}</ol>' if p_ == slug and toc else ''
                lis.append(f'<li><a class="p" href="{p_}.html"{cur if p_ == slug else ""}>{l}</a>{sec}</li>')
            side.append(f'<div class="side-group"><div class="g"><svg class="i" viewBox="0 0 24 24" aria-hidden="true">'
                        f'{ICON[icon]}</svg>{g}</div><ul>{"".join(lis)}</ul></div>')
        page = SHELL.format(title=html.escape(meta['title']), description=html.escape(meta.get('description', '')),
                            topnav=topnav, side=''.join(side), mark=MARK, gh=GH, article=art, github=GITHUB, commit=commit, built=built,
                            extra_head=('\n' + meta['head']) if 'head' in meta else '')
        (OUT / f'{slug}.html').write_text(page); bodies[slug] = art
        # checks on the article
        for tag in re.findall(r'<img\b[^>]*>', art):
            if not re.search(r'\balt="[^"]+"', tag):
                fail(errors, f'{slug}: img without alt: {tag[:90]}')
        for fig in re.findall(r'<figure\b.*?</figure>', art, re.S):
            if '<video' in fig and '<figcaption' not in fig:
                fail(errors, f'{slug}: video figure without caption')
        text = re.sub(r'<pre.*?</pre>|<code>.*?</code>|<script.*?</script>', '', art, flags=re.S)
        if text.count('\\(') != text.count('\\)') or text.count('\\[') != text.count('\\]'):
            fail(errors, f'{slug}: unbalanced math delimiters')
        for li in re.findall(r'<li\b[^>]*>(.*?)</li>', text, re.S):
            t = strip_tags(li).strip()
            if t.endswith('.') and not t.endswith('..') and '<ul' not in li and '<ol' not in li:
                fail(errors, f'{slug}: list item ends with a full stop: "...{t[-70:]}"')
        low = strip_tags(text).lower()
        for w in INFLATED:
            for mm in re.finditer(re.escape(w), low):
                fail(errors, f'{slug}: wording "{w}": "...{low[max(0, mm.start() - 50):mm.end() + 30]}..."')
        dashes = strip_tags(text).count('—')
        if dashes > 3:
            warnings.append(f'{slug}: {dashes} em dashes')
        for attr, val in re.findall(r'\b(src|href|poster|data-src)="([^"#][^"]*)"', art):
            if re.match(r'(https?:|mailto:)', val):
                continue
            refs.add((slug, val.split('#')[0], val))
    # repository files named inside site/data/*.json (the explorer's clips and posters): any string value that is a path
    # under media/ or figures/
    def json_paths(x):
        if isinstance(x, dict):
            for v in x.values():
                yield from json_paths(v)
        elif isinstance(x, list):
            for v in x:
                yield from json_paths(v)
        elif isinstance(x, str) and x.startswith(('media/', 'figures/')):
            yield x
    for jf in sorted((SITE / 'data').glob('*.json')) if (SITE / 'data').exists() else []:
        for path in json_paths(json.loads(jf.read_text())):
            refs.add((f'data/{jf.name}', path, path))
    # links and assets
    page_files = {f'{s}.html' for s, _ in PAGES}
    for slug, path, full in sorted(refs):
        if path in page_files:
            anchor = full.split('#')[1] if '#' in full else None
            if anchor and anchor not in ids_by_page.get(path[:-5], set()):
                fail(errors, f'{slug}: link to missing anchor {full}')
            continue
        if path.startswith(('assets/', 'vendor/', 'data/')):
            if not (OUT / path).exists():
                fail(errors, f'{slug}: missing {path}')
            continue
        srcf = REPO / path
        if not srcf.exists():
            fail(errors, f'{slug}: missing repository file {path}'); continue
        (OUT / path).parent.mkdir(parents=True, exist_ok=True)
        if srcf.is_file():
            shutil.copy2(srcf, OUT / path)
    for slug, art in bodies.items():
        for a in re.findall(r'href="#([^"]+)"', art):
            if a not in ids_by_page[slug]:
                fail(errors, f'{slug}: in-page link to missing anchor #{a}')
    size = sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())
    report = dict(pages=len(bodies), files=sum(1 for f in OUT.rglob('*') if f.is_file()), mb=round(size / 1e6, 1),
                  errors=errors, warnings=warnings)
    print(json.dumps(report, indent=1))
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())

"""Smoke test for the references page: every arXiv id and DOI the page prints resolves to the title and first author
written below (written before any query). Independent known answers: the title in the PDF text extracted earlier
(scratchpad/txt) and the titles in site/claims/formulation_refs.tsv (another agent's record).
PASS iff every check below matches; any mismatch or failed lookup is a FAIL.
The PDF texts were extracted into a session scratchpad (SP) that the repository does not keep; set SP to a folder with
those texts, or the PDF checks are missing. The arXiv and Crossref lookups need network (HTTPS_PROXY on this machine).
usage: python3 site/checks/smoke_refs.py"""
import json, re, subprocess, sys, unicodedata, xml.etree.ElementTree as ET, pathlib
import os
SP = pathlib.Path(os.environ.get('SP', '/tmp/claude-1000/s/176511625036/scratchpad'))
EXPECT = {  # id: (title to print, first-author surname)
 '1707.06347': ('Proximal Policy Optimization Algorithms', 'Schulman'),
 '1506.02438': ('High-Dimensional Continuous Control Using Generalized Advantage Estimation', 'Schulman'),
 '2109.11978': ('Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning', 'Rudin'),
 '2502.08844': ('MuJoCo Playground', 'Zakka'),
 '2206.14176': ('DayDreamer: World Models for Physical Robot Learning', 'Wu'),
 '2212.03238': ('Walk These Ways: Tuning Robot Control for Generalization with Multiplicity of Behavior', 'Margolis'),
 '2205.02824': ('Rapid Locomotion via Reinforcement Learning', 'Margolis'),
 '2111.01674': ('Minimizing Energy Consumption Leads to the Emergence of Gaits in Legged Robots', 'Fu'),
 '2509.06296': ('Learning to Walk with Less: a Dyna-Style Approach to Quadrupedal Locomotion', '?'),
 '2208.07860': ('A Walk in the Park: Learning to Walk in 20 Minutes With Model-Free Reinforcement Learning', 'Smith'),
 '1901.08652': ('Learning Agile and Dynamic Motor Skills for Legged Robots', 'Hwangbo'),
 '2106.13281': ('Brax -- A Differentiable Physics Engine for Large Scale Rigid Body Simulation', 'Freeman'),
}
DOIS = {'10.1109/IROS.2012.6386109': ('MuJoCo: A physics engine for model-based control', 'Todorov'),
        '10.1126/scirobotics.aau5872': ('Learning agile and dynamic motor skills for legged robots', 'Hwangbo')}
PDF = {'2109.11978': 'rudin', '2206.14176': 'daydreamer', '2212.03238': 'wtw', '2205.02824': 'rapid',
       '2111.01674': 'fu_energy', '2208.07860': 'walkinpark', '1901.08652': 'hwangbo2019'}
def norm(s):
    s = unicodedata.normalize('NFKD', s).replace('ﬁ', 'fi').replace('ﬀ', 'ff')
    return re.sub(r'[^a-z0-9]', '', s.lower())
def get(url):
    return subprocess.run(['curl', '-s', '-m', '60', '-x', 'http://127.0.0.1:1081', url], capture_output=True, text=True).stdout
fails, rows = [], []
xml = get('https://export.arxiv.org/api/query?max_results=50&id_list=' + ','.join(EXPECT))
(SP / 'refs/arxiv_api.xml').write_text(xml)
ns = {'a': 'http://www.w3.org/2005/Atom', 'x': 'http://arxiv.org/schemas/atom'}
got = {}
for e in ET.fromstring(xml).findall('a:entry', ns):
    i = re.sub(r'v\d+$', '', e.find('a:id', ns).text.rsplit('/abs/', 1)[1])
    got[i] = dict(title=' '.join(e.find('a:title', ns).text.split()),
                  authors=[a.find('a:name', ns).text for a in e.findall('a:author', ns)],
                  published=e.find('a:published', ns).text[:10],
                  comment=(e.find('x:comment', ns).text if e.find('x:comment', ns) is not None else ''),
                  journal_ref=(e.find('x:journal_ref', ns).text if e.find('x:journal_ref', ns) is not None else ''),
                  doi=(e.find('x:doi', ns).text if e.find('x:doi', ns) is not None else ''))
(SP / 'refs/arxiv_meta.json').write_text(json.dumps(got, indent=1))
for i, (t, fa) in EXPECT.items():
    g = got.get(i)
    if not g: fails.append(f'{i}: not returned'); continue
    ok_t = norm(g['title']) == norm(t); ok_a = fa == '?' or g['authors'][0].split()[-1] == fa
    rows.append(f"{i}\t{'ok' if ok_t else 'TITLE MISMATCH'}\t{'ok' if ok_a else 'AUTHOR MISMATCH'}\tAPI: {g['title']} | {g['authors'][0]}")
    if not ok_t: fails.append(f'{i}: title expected {t!r}, arXiv {g["title"]!r}')
    if not ok_a: fails.append(f'{i}: first author expected {fa}, arXiv {g["authors"][0]}')
for i, f in PDF.items():
    head = norm((SP / 'txt' / f'{f}.txt').read_text()[:600])
    ok = norm(EXPECT[i][0]) in head
    rows.append(f"{i}\tPDF text title {'ok' if ok else 'MISMATCH'}")
    if not ok: fails.append(f'{i}: title not in PDF text {f}.txt')
for line in pathlib.Path('/home/arisa/go2-rl-locomotion/site/claims/formulation_refs.tsv').read_text().splitlines()[1:]:
    k, cit, idf, _ = line.split('\t'); i = idf.replace('arXiv:', '')
    ok = norm(EXPECT[i][0]) in norm(cit)
    rows.append(f"{i}\tformulation_refs.tsv title {'ok' if ok else 'MISMATCH'}")
    if not ok: fails.append(f'{i}: title not in formulation_refs.tsv citation')
for d, (t, fa) in DOIS.items():
    j = get('https://api.crossref.org/works/' + d)
    try:
        m = json.loads(j)['message']; title = m['title'][0]; a0 = m['author'][0]['family']
    except Exception as ex:
        fails.append(f'{d}: Crossref lookup failed ({ex})'); continue
    (SP / f"refs/crossref_{d.replace('/', '_')}.json").write_text(j)
    ok = norm(title) == norm(t) and a0 == fa
    rows.append(f"{d}\tCrossref {'ok' if ok else 'MISMATCH'}\t{title} | {a0}")
    if not ok: fails.append(f'{d}: expected {t!r}/{fa}, Crossref {title!r}/{a0}')
print('\n'.join(rows))
print(f'\n{len(EXPECT)} arXiv ids, {len(PDF)} PDF texts, 4 formulation rows, {len(DOIS)} DOIs; {len(fails)} failures')
print('\n'.join(fails))
print('SMOKE', 'PASS' if not fails else 'FAIL')
sys.exit(1 if fails else 0)

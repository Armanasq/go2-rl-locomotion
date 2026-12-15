# Authoring the research site

The site is a reference for researchers who want to understand, check and reproduce this work. Each page has its own
job, and its structure follows from that job. A derivation page reads differently from a failure analysis or an install
guide. Keep the shared vocabulary below; do not impose a common page template.

Build and check: `python3 site/build.py` writes `_site/` and lists errors (missing files or anchors, list items ending
in a full stop, inflated wording, unbalanced math). A page is finished only when the build reports no errors for it.
Preview: `python3 -m http.server -d _site 8000`.

## Page source

`site/pages/<slug>.html`, an article fragment. The shell (header, navigation, contents column, footer) is added by the
build. The contents column is generated from every `h2` and `h3`, which must carry an `id`.

```html
<!-- title: Problem formulation -->
<!-- description: One factual sentence about the page. -->
<article>
<h1>Problem formulation</h1>
<p class="lede">The page's main point in one or two sentences, stated, not announced.</p>
<h2 id="observation"><span class="n">1</span>Observation</h2>
...
</article>
```

Section numbers (`<span class="n">`) are optional; use them on pages that are read in order and cross-referenced.

## Components (use only where they carry information)

| Need | Markup |
|---|---|
| Figure | `<figure><img src="figures/dynamics/Cd_gait.svg" alt="what the plot shows"><figcaption>What is plotted, from which file, and what to read from it.</figcaption></figure>` Numbered automatically. `class="wide"` spans into the margin column; use it for figures with dense x-axes |
| Several panels | `<figure class="wide"><div class="row" style="--cols:3"><div><img ...><p class="sub">(a) ...</p></div>...</div><figcaption>...</figcaption></figure>` |
| Video | `<figure><video src="media/dynamics/Cd_grid.mp4" controls muted loop playsinline preload="metadata"></video><figcaption>...</figcaption></figure>` |
| Table | `<figure class="table"><figcaption>Caption above the table.</figcaption><table><thead>...</thead><tbody>...</tbody></table></figure>`. Numbers right-aligned with `class="r"`; units in `<span class="unit">`; a highlighted row `class="hl"`; a group separator `class="sep"` |
| Display equation | `<div class="eq">\[ r_t = \sum_i w_i\, r_i(s_t, a_t) \tag{1} \]</div>` (KaTeX; `\(` `\)` inline). Macros: `\E`, `\R`, `\clip` |
| Symbol list after an equation | `<dl class="symbols"><dt>\(\sigma\)</dt><dd>tracking width, 0.25 (m/s)² ...</dd></dl>` |
| Code excerpt | `<pre class="code"><code>...</code></pre><p class="src"><a href="https://github.com/Armanasq/go2-rl-locomotion/blob/main/go2_env.py">go2_env.py</a>, <code>r_tracking_lin_vel</code></p>` Excerpts must be copied verbatim from the file (HTML-escaped). Cite the function name, not line numbers. Omitted lines are shown as `...` on their own line |
| Shell commands | `<pre class="code"><code>...</code></pre>` with real, tested commands only |
| Margin note | `<aside class="note">...</aside>` placed just before the paragraph it annotates. For a qualification, a source or a cross-reference that would interrupt the argument |
| Remark | `<div class="remark"><p><span class="label">Known miss</span>...</p></div>`; `class="remark error"` for self-reported errors |
| Status | `<span class="pass">PASS</span>`, `<span class="fail">FAIL</span>`, `<span class="miss">KNOWN MISS</span>`. Colour is always paired with the word |
| Key numbers | `<div class="facts"><div><div class="v">0.0120 m/s</div><div class="k">mean speed error, run C</div></div>...</div>`. At most one per page, and only for numbers the page is about |
| Diagram | inline `<svg>` written by hand, using the site fonts (`font-family: var(--sans)` via `style`) and `#1a1a1a`, `#555`, `#1757ac`, `#dcdcd6` only |

Paths in `src` and `href` are relative to the repository root (e.g. `figures/step5_C_tracking.png`,
`media/step4_C_checkpoints.mp4`, `runs/C/extend.json`). The build copies what is referenced. Links to other pages:
`formulation.html#reward`. External references: full URL, and the reference also appears on `references.html`.

New figures go in `figures/site/<slug>_<name>.svg` (and `.png`), made with a script under `site/figscripts/<slug>.py` run in
`.venv-eval` and using `dynamics/style.py` (its palette, fonts and `save`). One axis per plot. Never two y-scales.
Run colours are fixed in `style.RUN_COLOR`. The script is kept, so the figure can be rebuilt.

## Writing

Read the full writing rules first: `/home/arisa/.claude/projects/-home-arisa-go2-nav-sim/memory/writing-rules-full.md`.
They are binding. In short:
- The structure of each section follows its content. Lengths follow the information. No balanced triads, no
  section-closing summaries, and no "key takeaway" lines
- Every sentence adds a claim, mechanism, qualification or connection. State findings directly
- Claim strength matches the evidence. One seed is one seed, and a sim-to-sim result is not a real-robot result. Say
  "we observed" or "the data suggest" where that is all the evidence allows
- Plain verbs. Define any adjective that names a property ("survives pushes up to 40 N s", not "robust")
- Consistent terms: use the repository's names (run A3, run C, the course, the battery, P1 to P4, PREREG)
- No full stops at the end of list items. Use em dashes, semicolons and bold sparingly
- Voice: first person plural ("we") for the work's decisions, as in a paper. The author is Arman Asgharpoor Golroudbari

## Facts

Every number, claim and quotation must come from a file in this repository: `REPORT.md`, `DECISIONS.md`, `PREREG.md`,
`GPU_LEDGER.md`, `results.json`, `runs/*/...json`, the code itself. Do not use memory or the other pages. For each
number on your page, add a row to `site/claims/<slug>.tsv`:

    claim<TAB>value on page<TAB>source file<TAB>how it was checked (field path, line, or command)

A separate verifier checks these rows against the files. Anything you cannot verify does not go on the page. Weaknesses
and failures are reported in full and in the same register as successes.

References: only works you have opened (arXiv abstract page or paper) or that the repository already cites. Give the
arXiv identifier or DOI.

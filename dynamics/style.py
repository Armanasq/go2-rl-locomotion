"""Shared figure style and data loading for the learning-dynamics figures.
Colours: the categorical palette of the dataviz reference instance (validated order), assigned to runs once, here, so a
run keeps its colour in every figure. Sequential: one blue ramp. Hairline solid grid, 2 px lines."""
import json, pathlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG = ROOT / 'figures' / 'dynamics'

SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
RUN_COLOR = {'C': SERIES[0], 'Cd': SERIES[0], 'D': SERIES[1], 'A3': SERIES[2], 'B': SERIES[3], 'A': SERIES[4],
             'A2': SERIES[5], 'B1': SERIES[6], 'B2': SERIES[7], 'B3': '#666666'}
SEQ = ['#cce3fd', '#b6d5f8', '#9dc8f7', '#84b9f3', '#6aabf1', '#519ced', '#338ced', '#257de0', '#2370cd', '#1b64be',
       '#1757ac', '#0f4a96', '#0e3d7e']
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
FOOT_COLOR = {'FL': SERIES[0], 'FR': SERIES[1], 'RL': SERIES[2], 'RR': SERIES[6]}
SELECTED = (0, 1, 2, 3, 5, 8, 13, 20, 45, 90)          # PREREG addendum 5, fixed before results

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 9.5, 'axes.titleweight': 'bold',
    'axes.titlelocation': 'left', 'axes.labelsize': 9, 'axes.labelcolor': INK2, 'axes.edgecolor': GRID,
    'axes.linewidth': 0.8, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'grid.linestyle': '-',
    'xtick.color': INK2, 'ytick.color': INK2, 'xtick.major.size': 0, 'ytick.major.size': 0, 'axes.spines.top': False,
    'axes.spines.right': False, 'lines.linewidth': 1.6, 'lines.solid_capstyle': 'round', 'legend.frameon': False,
    'legend.fontsize': 8.5, 'figure.dpi': 110, 'savefig.dpi': 200, 'savefig.bbox': 'tight', 'text.color': INK,
    'svg.fonttype': 'none', 'figure.facecolor': '#ffffff', 'axes.facecolor': '#ffffff', 'savefig.facecolor': '#ffffff'})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f'{name}.png'); fig.savefig(FIG / f'{name}.svg'); plt.close(fig)
    return FIG / f'{name}.png'


def battery(run):
    """[(step, summary dict, path to checkpoint battery dir)] sorted by step."""
    out = []
    for p in sorted((ROOT / 'runs' / run / 'battery').glob('ckpt_*/summary.json')):
        s = json.loads(p.read_text()); out.append((s['step'], s, p.parent))
    return sorted(out, key=lambda x: x[0])


def progress(run):
    """Evaluation rows of the training log: list of dicts with 'step' and eval/* keys."""
    with open(ROOT / 'runs' / run / 'progress.jsonl') as f:
        rows = [json.loads(l) for l in f]
    return [r for r in rows if 'eval/episode_reward' in r]


def training_rows(run):
    with open(ROOT / 'runs' / run / 'progress.jsonl') as f:
        rows = [json.loads(l) for l in f]
    return [r for r in rows if any(k.startswith('training/') for k in r)]


def push_threshold(s):
    """Largest impulse (N s) survived in both directions with all smaller ones also survived; 0 if 10 N s fails."""
    ok = {}
    for p in s['B2']:
        ok.setdefault(abs(p['J']), True); ok[abs(p['J'])] &= p['fell_t'] is None
    th = 0.0
    for J in sorted(ok):
        if not ok[J]:
            break
        th = J
    return th


def terrain_survival(s, kinds=None):
    rows = [x for x in s['B4'] if kinds is None or x['kind'] in kinds]
    return float(np.mean([x['fell_t'] is None for x in rows]))


def seg(s, i):
    return s['B1']['segments'][i]


COURSE_NAMES = ['stand', 'forward 0.5', 'forward 1.0', 'turn 0.8', 'lateral 0.4', 'backward 0.5', 'walk + turn', 'stand']


def gait_label(g):
    """Gait label recomputed from the stored phases with battery.label (so summaries written by any version agree)."""
    import battery
    if g is None:
        return 'fell'
    return battery.label(g['phase']) if g.get('phase') else g['gait']

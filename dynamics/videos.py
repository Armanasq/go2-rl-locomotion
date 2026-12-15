"""Learning-dynamics videos from the battery's recorded rollouts (B1 traces) or from deterministic re-simulation of a
battery rollout (pushes, terrain), rendered with MuJoCo's offscreen renderer on the repository model (EGL, GPU1 guard).
Every clip plays at real time. Same camera for every checkpoint: tracking the base, azimuth 135°, elevation -18°.

  grid      the registered checkpoints side by side on the full 26 s course (synchronised)
  timelapse every checkpoint of a run in training order, 1.2 s each for the first 31 checkpoints and 0.4 s each after,
            next to the learning curve with the current checkpoint marked
  clips     one 2 s clip per checkpoint (forward 0.5 m/s, t 3-5 s) for the website's checkpoint explorer
  methods   the final checkpoints of runs A, A2, A3, B, C, D on the course
  failures  per PREREG addendum 5: for each test, the earliest and the latest checkpoint at which it fails
  terrain   the final checkpoint on the hardest setting of each terrain kind, and the earliest checkpoint that fails there
usage: .venv-rl/bin/python dynamics/videos.py <what> [run=Cd]"""
import json, os, pathlib, sys
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np
import mujoco
import imageio.v2 as imageio
from PIL import Image, ImageDraw
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import go2_model, egl_guard  # noqa: E402
import style as S  # noqa: E402
import battery as B, terrain as TR  # noqa: E402

MEDIA = HERE.parent / 'media' / 'dynamics'
FPS = 30


class Tile:
    def __init__(self, m, w, h, distance=1.5):
        self.m, self.d = m, mujoco.MjData(m)
        self.r = mujoco.Renderer(m, h, w); self.r.update_scene(self.d); self.r.render(); egl_guard.check()
        self.cam = mujoco.MjvCamera(); self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.cam.trackbodyid = m.body('base').id; self.cam.distance, self.cam.azimuth, self.cam.elevation = distance, 135.0, -18.0

    def __call__(self, qpos):
        self.d.qpos[:] = qpos; mujoco.mj_forward(self.m, self.d); self.r.update_scene(self.d, camera=self.cam)
        return self.r.render().copy()


def text(img, lines, xy=(6, 4), fill=(255, 255, 255), bg=True):
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    if bg:
        w = max(dr.textlength(l) for l in lines) + 8
        dr.rectangle((xy[0] - 3, xy[1] - 2, xy[0] + w, xy[1] + 13 * len(lines) + 2), fill=(0, 0, 0))
    for i, l in enumerate(lines):
        dr.text((xy[0], xy[1] + 13 * i), l, fill=fill)
    return np.array(im)


def frames_at(t_src, t_out):
    """Indices of the recorded samples nearest to each output time (frames chosen by time, not by stride)."""
    return np.clip(np.searchsorted(t_src, t_out), 0, len(t_src) - 1)


def write(name, frames, gif_width=None, gif_seconds=10.0):
    MEDIA.mkdir(parents=True, exist_ok=True); mp4 = MEDIA / f'{name}.mp4'
    imageio.mimwrite(mp4, frames, fps=FPS, codec='libx264', quality=7, pixelformat='yuv420p', macro_block_size=8)
    out = dict(mp4=str(mp4.relative_to(HERE.parent)), mb=round(mp4.stat().st_size / 1e6, 2), frames=len(frames),
               seconds=round(len(frames) / FPS, 2), size=list(frames[0].shape[:2]))
    if gif_width:
        g = frames[:int(gif_seconds * FPS):3]; h = int(gif_width * frames[0].shape[0] / frames[0].shape[1])
        ims = [Image.fromarray(f).resize((gif_width, h)) for f in g]
        ims[0].save(MEDIA / f'{name}.gif', save_all=True, append_images=ims[1:], duration=100, loop=0, optimize=True)
        out['gif_mb'] = round((MEDIA / f'{name}.gif').stat().st_size / 1e6, 2)
    assert abs(out['seconds'] - len(frames) / FPS) < 1e-9
    return out


def course_label(t):
    t0 = 0.0
    for (dur, c), name in zip(B.COURSE, S.COURSE_NAMES):
        if t < t0 + dur:
            return name, c
        t0 += dur
    return S.COURSE_NAMES[-1], B.COURSE[-1][1]


def grid(run='Cd', ks=S.SELECTED, cols=5, w=256, h=192):
    bat = S.battery(run); m = go2_model.model('repo'); tile = Tile(m, w, h)
    Z = [np.load(bat[k][2] / 'B1.npz') for k in ks]; T = sum(d for d, _ in B.COURSE)
    t_out = np.arange(int(T * FPS)) / FPS; rows = int(np.ceil(len(ks) / cols)); frames = []
    for t in t_out:
        canvas = np.zeros((rows * h + 24, cols * w, 3), np.uint8)
        name, c = course_label(t)
        canvas = text(canvas, [f't {t:4.1f} s   command: {name}  (vx {c[0]:+.1f}, vy {c[1]:+.1f}, wz {c[2]:+.1f})   same course for every checkpoint, real time'], bg=False)
        for i, (k, z) in enumerate(zip(ks, Z)):
            j = frames_at(z['h_t'], [t])[0]; img = tile(z['h_qpos'][j])
            fell = float(z['fell_t']) if not np.isnan(z['fell_t']) else None
            lab = [f'{bat[k][0] / 1e6:.1f} M steps'] + ([f'fell at {fell:.1f} s'] if fell is not None and t >= fell else [])
            img = text(img, lab)
            r, cc = divmod(i, cols); canvas[24 + r * h:24 + (r + 1) * h, cc * w:(cc + 1) * w] = img
        frames.append(canvas)
    return write(f'{run}_grid', frames, gif_width=480)


def curve_panel(run, k, w, h, cache={}):
    """Learning curve with checkpoint k marked (rendered with matplotlib once per checkpoint)."""
    import matplotlib.pyplot as plt
    if run not in cache:
        P = S.progress(run); bat = S.battery(run)
        e = [np.nan if S.seg(s, 1)['track'] is None else S.seg(s, 1)['track']['exy'] / 0.5 for _, s, _ in bat]
        cache[run] = (np.array([r['step'] for r in P]) / 1e6, [r['eval/episode_reward'] for r in P],
                      np.array([b[0] for b in bat]) / 1e6, e)
    st, ret, bst, e = cache[run]
    fig, ax = plt.subplots(2, 1, figsize=(w / 100, h / 100), dpi=100, sharex=True)
    ax[0].plot(st, ret, color=S.SERIES[0]); ax[0].axvline(bst[k], color=S.SERIES[1], lw=1.5)
    ax[0].set_title('Evaluation return (training, MJX)', fontsize=9)
    ax[1].semilogy(bst, e, color=S.SERIES[2], marker='o', ms=2); ax[1].axvline(bst[k], color=S.SERIES[1], lw=1.5)
    ax[1].set_title('Forward 0.5 m/s: |error| / command (CPU)', fontsize=9); ax[1].set_xlabel('environment steps (M)', fontsize=8)
    for a in ax:
        a.tick_params(labelsize=7)
    fig.tight_layout(); fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy(); plt.close(fig)
    return np.asarray(Image.fromarray(img).resize((w, h)))


def timelapse(run='Cd', w=640, h=480):
    bat = S.battery(run); m = go2_model.model('repo'); tile = Tile(m, w, h); frames = []
    for k, (step, s, d) in enumerate(bat):
        z = np.load(d / 'B1.npz'); dur = 1.2 if k <= 30 else 0.4
        panel = curve_panel(run, k, w, h)
        for t in 3.0 + np.arange(int(dur * FPS)) / FPS:
            j = frames_at(z['h_t'], [t])[0]
            img = text(tile(z['h_qpos'][j]), [f'checkpoint {k} of {len(bat) - 1}: {step / 1e6:.1f} M steps',
                                             'command vx 0.5 m/s, real time', 'fell' if not np.isnan(z['fell_t']) and t >= z['fell_t'] else ''])
            frames.append(np.concatenate([img, panel], 1))
    return write(f'{run}_timelapse', frames, gif_width=480)


def clips(run='Cd', w=320, h=240):
    bat = S.battery(run); m = go2_model.model('repo'); tile = Tile(m, w, h); out = []
    d = HERE.parent / 'media' / 'dynamics' / f'{run}_clips'; d.mkdir(parents=True, exist_ok=True)
    for k, (step, s, bd) in enumerate(bat):
        z = np.load(bd / 'B1.npz'); fr = []
        for t in 3.0 + np.arange(2 * FPS) / FPS:
            fr.append(tile(z['h_qpos'][frames_at(z['h_t'], [t])[0]]))
        p = d / f'k{k:02d}.mp4'
        imageio.mimwrite(p, fr, fps=FPS, codec='libx264', quality=6, pixelformat='yuv420p', macro_block_size=8)
        out.append(dict(k=k, step=step, mp4=str(p.relative_to(HERE.parent)), kb=round(p.stat().st_size / 1e3)))
    return dict(n=len(out), total_mb=round(sum(o['kb'] for o in out) / 1e3, 2))


def methods(runs=('A', 'A2', 'A3', 'B', 'C', 'D'), w=320, h=240, cols=3):
    m = go2_model.model('repo'); tile = Tile(m, w, h); Z = []
    for r in runs:
        bat = S.battery(r); Z.append((r, bat[-1][0], np.load(bat[-1][2] / 'B1.npz')))
    T = sum(d for d, _ in B.COURSE); frames = []
    for t in np.arange(int(T * FPS)) / FPS:
        rows = int(np.ceil(len(runs) / cols)); canvas = np.zeros((rows * h + 24, cols * w, 3), np.uint8)
        name, c = course_label(t)
        canvas = text(canvas, [f't {t:4.1f} s   command: {name}   final checkpoint of each run, same course, real time'], bg=False)
        for i, (r, step, z) in enumerate(Z):
            img = text(tile(z['h_qpos'][frames_at(z['h_t'], [t])[0]]), [f'run {r}, {step / 1e6:.0f} M steps'])
            rr, cc = divmod(i, cols); canvas[24 + rr * h:24 + (rr + 1) * h, cc * w:(cc + 1) * w] = img
        frames.append(canvas)
    return write('methods_final', frames, gif_width=480)


def resim(npz, test, **kw):
    """Re-run one battery rollout with the 250 Hz log (deterministic: identical to the battery's run)."""
    pi = B.Policy(npz)
    if test == 'B1':
        f, T = B.sched_fn(B.COURSE); m = go2_model.model('repo')
        return m, B.rollout(m, pi, f, T, hi=True)
    if test == 'B2':
        f, _ = B.sched_fn([(6.0, (0.5, 0, 0))]); m = go2_model.model('repo')
        return m, B.rollout(m, pi, f, 6.0, push=(2.0, abs(kw['J']), np.sign(kw['J'])), hi=True)
    if test == 'B3':
        f, _ = B.sched_fn([(6.0, tuple(kw['cmd']))]); m = go2_model.model('repo')
        return m, B.rollout(m, pi, f, 6.0, hi=True)
    if test == 'B4':
        m, ground = TR.model(kw['kind'], kw['level'], kw['seed']); f, _ = B.sched_fn([(1.0, (0, 0, 0)), (9.0, (0.5, 0, 0))])
        return m, B.rollout(m, pi, f, 10.0, hi=True, ground=ground)
    raise ValueError(test)


def failure_cases(run='Cd'):
    """PREREG rule: per test case, the earliest and latest checkpoint at which it fails. Returns a list of cases."""
    bat = S.battery(run); cases = {}
    for k, (step, s, d) in enumerate(bat):
        if s['B1']['fell_t'] is not None:
            cases.setdefault(('B1', 'course'), []).append((k, dict()))
        for p in s['B2']:
            if p['fell_t'] is not None:
                cases.setdefault(('B2', f'push {p["J"]:+.0f} N s'), []).append((k, dict(J=p['J'])))
        for x in s['B3']:
            if x['fell_t'] is not None:
                cases.setdefault(('B3', f'command {x["cmd"]}'), []).append((k, dict(cmd=x['cmd'])))
        for x in s['B4']:
            if x['fell_t'] is not None:
                cases.setdefault(('B4', f'{x["kind"]} {x["level"]} seed {x["seed"]}'), []).append(
                    (k, dict(kind=x['kind'], level=x['level'], seed=x['seed'])))
    out = []
    for (test, name), lst in cases.items():
        ks = sorted({lst[0][0], lst[-1][0]})
        for k in ks:
            out.append(dict(test=test, case=name, k=k, step=bat[k][0], kw=dict(lst[[x[0] for x in lst].index(k)][1]),
                            n_failing_ckpts=len(lst)))
    return out


def failures(run='Cd', w=320, h=240, cols=4, max_tiles=12):
    """Gallery: one tile per (test, earliest/latest failing checkpoint). Lists every case in failures.json; renders the
    B1 course failures and, per test, the cases that fail at the most checkpoints, up to max_tiles tiles."""
    bat = S.battery(run); cases = failure_cases(run)
    (MEDIA).mkdir(parents=True, exist_ok=True)
    (HERE.parent / 'runs' / run / 'failures.json').write_text(json.dumps(cases, indent=1, default=float))
    order = sorted(cases, key=lambda c: (c['test'] != 'B1', -c['n_failing_ckpts'], c['case'], c['k']))[:max_tiles]
    m0 = go2_model.model('repo'); tiles = {}; clipsets = []
    for c in order:
        npz = HERE.parent / 'runs' / run / 'np' / (bat[c['k']][2].name + '.npz')
        if c['test'] == 'B1':
            z = np.load(bat[c['k']][2] / 'B1.npz'); m = m0; ht, hq, fell = z['h_t'], z['h_qpos'], float(z['fell_t'])
        else:
            m, r = resim(npz, c['test'], **c['kw']); ht, hq, fell = r['h_t'], r['h_qpos'], r['fell_t']
        key = id(m)
        if key not in tiles:
            tiles[key] = Tile(m, w, h)
        t_end = min(ht[-1], (fell or ht[-1]) + 1.0); t0 = max(0.0, t_end - 6.0)
        fr = [text(tiles[key](hq[frames_at(ht, [t])[0]]), [f'{c["test"]} {c["case"]}', f'{c["step"] / 1e6:.1f} M steps'
                                                          + (f', fell at {fell:.1f} s' if fell else ''), f't {t:.1f} s'])
              for t in t0 + np.arange(int((t_end - t0) * FPS)) / FPS]
        clipsets.append(fr)
    n = max(len(f) for f in clipsets); rows = int(np.ceil(len(clipsets) / cols)); frames = []
    for i in range(n):
        canvas = np.zeros((rows * h, cols * w, 3), np.uint8)
        for j, fr in enumerate(clipsets):
            r, cc = divmod(j, cols); canvas[r * h:(r + 1) * h, cc * w:(cc + 1) * w] = fr[min(i, len(fr) - 1)]
        frames.append(canvas)
    return dict(video=write(f'{run}_failures', frames, gif_width=480), n_cases=len(cases), shown=len(clipsets))


def terrain(run='Cd', w=320, h=240):
    bat = S.battery(run); final = HERE.parent / 'runs' / run / 'np' / (bat[-1][2].name + '.npz')
    sets = [('rough', 0.04, 0), ('slope', 15, 0), ('slope', -15, 0), ('step', 0.09, 0)]
    clips_ = []
    for kind, lvl, seed in sets:
        m, r = resim(final, 'B4', kind=kind, level=lvl, seed=seed); t = Tile(m, w, h, distance=1.8)
        clips_.append([text(t(r['h_qpos'][frames_at(r['h_t'], [tt])[0]]), [f'{kind} {lvl}, seed {seed}', f'{bat[-1][0] / 1e6:.0f} M steps (final)']
                                                                         + (['fell'] if r['fell_t'] and tt >= r['fell_t'] else []))
                       for tt in np.arange(int(min(10.0, r['h_t'][-1]) * FPS)) / FPS])
    n = max(len(c) for c in clips_); frames = []
    for i in range(n):
        frames.append(np.concatenate([c[min(i, len(c) - 1)] for c in clips_], 1))
    return write(f'{run}_terrain_final', frames, gif_width=480)


if __name__ == '__main__':
    what = sys.argv[1]; run = sys.argv[2] if len(sys.argv) > 2 else 'Cd'
    fn = dict(grid=grid, timelapse=timelapse, clips=clips, failures=failures, terrain=terrain)
    print(json.dumps(methods() if what == 'methods' else fn[what](run), default=float))

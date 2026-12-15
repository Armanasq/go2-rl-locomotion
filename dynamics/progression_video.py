"""Evolution of a Locomotion Policy During Reinforcement Learning: one training run (Cd: run C's configuration with a
checkpoint every epoch), replayed checkpoint by checkpoint in CPU MuJoCo under identical conditions, next to its learning
curve. Every frame is a physics rollout of a saved policy checkpoint; nothing is interpolated or animated.

Test condition, identical for every checkpoint (battery test B2 at one impulse, dynamics/battery.py):
  start   the model's home keyframe, settled, policy observation history reset
  command forward 0.5 m/s for the whole rollout
  push    a lateral impulse of -30 N s on the base at t = 2.0 s. Chosen because, of the battery's push levels, it is the
          one at which the most Cd checkpoints fall (7 of 91: 0 to 5 and 31), so balance acquisition and a regression are
          both in the data. The choice was made from the battery summaries before this script rendered anything
  camera  tracking the base, azimuth 135 deg, elevation -18 deg, distance 1.9 m; real-time playback at 30 fps
  shown   simulated time 1.6 to 4.0 s of each rollout (0.4 s before the push, 2.0 s after)
Checkpoint selection, a fixed rule (not chosen by look):
  every second checkpoint from 0 to 4, then every checkpoint 5 to 12 (where the push response and walking emerge),
  then 15, 20, 30, 45, 60, 75 and 90; plus every later checkpoint that falls in this test (regressions), plus the
  checkpoint after 12 with the largest training-evaluation tracking error (the worst tracking regression)
Overlay per clip (training log, runs/Cd/progress.jsonl, the evaluation row at the checkpoint's step):
  PPO iteration = step / 163 840 (8192 environments x 20 unroll steps per iteration; 14 iterations per checkpoint)
  environment steps; episodic return (eval/episode_reward, mean over evaluation episodes, MJX, stochastic policy);
  tracking error = eval/episode_vel_err_xy / eval/avg_episode_length (m/s per step)

Smoke criteria, written before the first run (15 Dec, machine 17:45Z):
  P1  checkpoint k's step equals k x 2 293 760 and its PPO iteration equals 14 k (hand arithmetic, D16)
  P2  known answer, independent run: for every one of the 91 checkpoints, fall or no fall in this script's rollout equals
      the battery's stored B2 result at J = -30 (runs/Cd/battery/*/summary.json, computed earlier by battery.py)
  P3  known answer by hand: checkpoint 0's tracking error is 686.748 / 847.852 = 0.8100 m/s and its return 6.60
  P4  the MP4 decoded by imageio-ffmpeg (an independent reader) has the number of frames written; the full video lasts
      30 to 60 s
  P5  no warning of any kind (run with -W error)
usage: MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=1 .venv-rl/bin/python -W error dynamics/progression_video.py [--smoke]
outputs media/dynamics/Cd_progression.mp4 (smoke: Cd_progression_smoke.mp4) and a .json manifest next to it"""
import hashlib, json, os, pathlib, sys
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import go2_model  # noqa: E402
import style as S  # noqa: E402
import battery as B  # noqa: E402
from videos import Tile, FPS, MEDIA  # noqa: E402

RUN = 'Cd'
TITLE = 'Evolution of a Locomotion Policy During Reinforcement Learning'
J, T_PUSH, CMD = -30.0, 2.0, (0.5, 0.0, 0.0)
T0, T1, T_SIM = 1.6, 4.0, 4.2
STEP_PER_CKPT, STEP_PER_ITER = 2_293_760, 163_840
W_VID, W_PANEL, H = 800, 480, 720
XFADE = 6                                    # frames of cross-fade between clips (0.2 s)
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
FONT_B = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
BASE = [0, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 20, 30, 45, 60, 75, 90]


def font(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, size)


def ckpts():
    """[(k, step, npz path, battery summary)] for every checkpoint of the run, in training order."""
    out = []
    for k, (step, s, _) in enumerate(S.battery(RUN)):
        out.append((k, step, HERE.parent / 'runs' / RUN / 'np' / f'ckpt_{step:011d}.npz', s))
    return out


def metrics():
    """step -> (episodic return, tracking error m/s per step) from the training log's evaluation rows."""
    return {r['step']: (r['eval/episode_reward'], r['eval/episode_vel_err_xy'] / r['eval/avg_episode_length'])
            for r in S.progress(RUN)}


def run_test(npz):
    f, _ = B.sched_fn([(6.0, CMD)]); m = go2_model.model('repo')
    return m, B.rollout(m, B.Policy(str(npz)), f, T_SIM, push=(T_PUSH, abs(J), np.sign(J)), hi=True)


def select(C, falls, M):
    ks = set(BASE) | {k for k, f in falls.items() if f is not None and k > 12}
    after = [(M[C[k][1]][1], k) for k in range(13, len(C))]
    ks.add(max(after)[1])
    return sorted(ks)


def panel(C, M, shown, k):
    """Learning curve: episodic return and tracking error against environment steps, current checkpoint marked."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    st = np.array([c[1] for c in C]) / 1e6; R = np.array([M[c[1]][0] for c in C]); E = np.array([M[c[1]][1] for c in C])
    fig, ax = plt.subplots(2, 1, figsize=(W_PANEL / 100, H / 100), dpi=100, sharex=True)
    fig.patch.set_facecolor('white')
    for a, y, lab, col in ((ax[0], R, 'episodic return', S.SERIES[0]), (ax[1], E, 'tracking error (m/s)', S.SERIES[2])):
        a.plot(st, y, color=col, lw=1.6)
        a.scatter(st[shown], y[shown], s=14, color=col, zorder=3)
        a.axvline(st[k], color=S.SERIES[1], lw=1.4)
        a.scatter([st[k]], [y[k]], s=60, color=S.SERIES[1], zorder=4)
        a.set_title(lab, fontsize=11, loc='left'); a.tick_params(labelsize=9); a.grid(alpha=0.3)
        for sp in ('top', 'right'):
            a.spines[sp].set_visible(False)
    ax[1].set_xlabel('environment steps (millions)', fontsize=10)
    fig.text(0.02, 0.005, 'training evaluation in MJX, every checkpoint of the run', fontsize=8, color='#555555')
    fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy(); plt.close(fig)
    return np.asarray(Image.fromarray(img).resize((W_PANEL, H)))


def overlay(img, k, n, step, ret, err, t, fell_t):
    im = Image.fromarray(img).convert('RGBA'); lay = Image.new('RGBA', im.size, (0, 0, 0, 0)); dr = ImageDraw.Draw(lay)
    lines = [(f'Checkpoint {k} of {n}   ·   PPO iteration {step // STEP_PER_ITER}', font(22, True)),
             (f'{step / 1e6:.1f} M environment steps', font(19)),
             (f'Episodic return {ret:.1f}   ·   tracking error {err:.3f} m/s', font(19))]
    dr.rounded_rectangle((14, 14, 14 + 24 + max(dr.textlength(s, font=f) for s, f in lines), 14 + 16 + 30 * len(lines)),
                         radius=8, fill=(0, 0, 0, 150))
    for i, (s, f) in enumerate(lines):
        dr.text((26, 22 + 30 * i), s, font=f, fill=(255, 255, 255, 255))
    foot = 'forward 0.5 m/s  ·  lateral push -30 N s at 2.0 s  ·  real time'
    dr.rounded_rectangle((14, H - 50, 14 + 24 + dr.textlength(foot, font=font(16)), H - 16), radius=8, fill=(0, 0, 0, 130))
    dr.text((26, H - 44), foot, font=font(16), fill=(235, 235, 235, 255))
    if T_PUSH <= t < T_PUSH + 0.35:
        dr.text((W_VID - 120, 24), 'push', font=font(24, True), fill=(255, 196, 0, 255))
    if fell_t is not None and t >= fell_t:
        s = f'fell at {fell_t:.2f} s'; x = W_VID - 40 - dr.textlength(s, font=font(24, True))
        dr.rounded_rectangle((x - 12, 66, W_VID - 28, 104), radius=8, fill=(190, 30, 30, 220))
        dr.text((x, 70), s, font=font(24, True), fill=(255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(im, lay).convert('RGB'))


def title_card(n_frames, ks, C):
    im = Image.new('RGB', (W_VID + W_PANEL, H), (16, 24, 38)); dr = ImageDraw.Draw(im)
    W = W_VID + W_PANEL
    def centre(y, s, f, fill):
        dr.text(((W - dr.textlength(s, font=f)) / 2, y), s, font=f, fill=fill)
    size = 40
    while dr.textlength(TITLE, font=font(size, True)) > W - 120:      # the title fits the frame with 60 px margins
        size -= 1
    centre(250, TITLE, font(size, True), (255, 255, 255))
    centre(320, 'Unitree Go2  ·  PPO on MuJoCo MJX  ·  one training run, 91 checkpoints from random weights', font(22), (205, 215, 230))
    centre(358, f'{len(ks)} checkpoints replayed in CPU MuJoCo under identical conditions, selected by a fixed rule, '
                'failures included', font(20), (170, 185, 205))
    centre(420, 'Every frame is a physics rollout of a saved checkpoint', font(18), (150, 165, 185))
    f = np.asarray(im)
    return [f] * n_frames


def build(smoke=False):
    C = ckpts(); M = metrics(); n = len(C) - 1; res = dict(run=RUN, title=TITLE, test=dict(cmd=CMD, push_Ns=J, t_push=T_PUSH,
                                                                                            window_s=[T0, T1]))
    checks = {}
    # P1
    checks['P1'] = all(step == k * STEP_PER_CKPT and step // STEP_PER_ITER == 14 * k for k, step, _, _ in C) and n == 90
    # P3
    r0, e0 = M[0]
    checks['P3'] = abs(e0 - 686.748 / 847.852) < 5e-4 and abs(r0 - 6.60) < 0.01
    # pre-pass over every checkpoint (P2 and the selection rule)
    falls, rolls = {}, {}
    for k, step, npz, s in C:
        if smoke and k not in (0, 10, 32, 90):
            continue
        m, r = run_test(npz); falls[k] = r['fell_t']; rolls[k] = (m, r)
    stored = {k: next(x['fell_t'] for x in s['B2'] if x['J'] == J) for k, _, _, s in C}
    mism = [k for k in falls if (falls[k] is None) != (stored[k] is None)]
    checks['P2'] = not mism and len(falls) == (4 if smoke else 91)
    res['P2_mismatch'] = mism
    ks = [0, 10, 32, 90] if smoke else select(C, falls, M)
    res['checkpoints'] = [dict(k=k, step=C[k][1], iteration=C[k][1] // STEP_PER_ITER, episodic_return=M[C[k][1]][0],
                               tracking_error=M[C[k][1]][1], fell_t=falls[k],
                               npz_sha256=hashlib.sha256(C[k][2].read_bytes()).hexdigest()) for k in ks]
    # render
    m0 = rolls[ks[0]][0]
    m0.vis.global_.offwidth, m0.vis.global_.offheight = W_VID, H       # render buffer only; physics unchanged
    tile = Tile(m0, W_VID, H, distance=1.9); frames = []
    frames += title_card(int(3.0 * FPS), ks, C)
    t_out = T0 + np.arange(int(round((T1 - T0) * FPS))) / FPS
    for i, k in enumerate(ks):
        m, r = rolls[k]; step = C[k][1]; ret, err = M[step]; pan = panel(C, M, ks, k)
        j = np.clip(np.searchsorted(r['h_t'], t_out), 0, len(r['h_t']) - 1)
        clip = [np.concatenate([overlay(tile(r['h_qpos'][jj]), k, n, step, ret, err, t, r['fell_t']), pan], 1)
                for jj, t in zip(j, t_out)]
        if frames and XFADE:
            for a in range(XFADE):
                w = (a + 1) / (XFADE + 1)
                frames[-XFADE + a] = (frames[-XFADE + a] * (1 - w) + clip[a] * w).astype(np.uint8)
            clip = clip[XFADE:]
        frames += clip
    frames += [frames[-1]] * int(1.0 * FPS)
    MEDIA.mkdir(parents=True, exist_ok=True)
    name = f'{RUN}_progression' + ('_smoke' if smoke else '')
    mp4 = MEDIA / f'{name}.mp4'
    imageio.mimwrite(mp4, frames, fps=FPS, codec='libx264', quality=8, pixelformat='yuv420p', macro_block_size=8)
    rd = imageio.get_reader(mp4); n_dec = rd.count_frames(); rd.close()
    dur = len(frames) / FPS
    checks['P4'] = n_dec == len(frames) and (smoke or 30.0 <= dur <= 60.0)
    res.update(mp4=str(mp4.relative_to(HERE.parent)), frames=len(frames), frames_decoded=n_dec, seconds=round(dur, 2),
               size=[H, W_VID + W_PANEL], mb=round(mp4.stat().st_size / 1e6, 2), checks=checks,
               pass_=all(checks.values()))
    (MEDIA / f'{name}.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ('mp4', 'frames', 'frames_decoded', 'seconds', 'mb', 'checks', 'pass_', 'P2_mismatch')},
                     indent=1))
    print('checkpoints', ks)
    print('SMOKE' if smoke else 'RUN', 'PASS' if res['pass_'] else 'FAIL')
    return res


if __name__ == '__main__':
    build(smoke='--smoke' in sys.argv)

"""Data for the website's checkpoint explorer: one JSON per run, built only from the battery outputs and the training log.
Per checkpoint: step, evaluation return at that step (training log), course tracking per segment, fall time, gait
statistics, push threshold, terrain survival, exploit indicators, foot-contact intervals over 4-6 s of the course,
body velocity and command over the course at 10 Hz, and the path of the 2 s clip.
usage: .venv-eval/bin/python dynamics/site_data.py [run=Cd]"""
import json, sys
import numpy as np
import style as S
import battery as B


def r4(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), 4)


def build(run):
    bat = S.battery(run); P = {r['step']: r for r in S.progress(run)}; out = []
    for k, (step, s, d) in enumerate(bat):
        z = np.load(d / 'B1.npz'); t = z['h_t']; m = (t > 4.0) & (t <= 6.0); st = z['h_f'][m] > B.F_CONTACT; tt = t[m]
        feet = []
        for j in range(4):
            on = np.flatnonzero(np.diff(np.r_[0, st[:, j].astype(int), 0]))
            feet.append([[r4(tt[a]), r4(tt[min(b, len(tt)) - 1])] for a, b in zip(on[::2], on[1::2])])
        idx = np.arange(4, len(z['t']), 5)        # 50 Hz -> 10 Hz
        segs = []
        for (dur, c), name, sg in zip(B.COURSE, S.COURSE_NAMES, s['B1']['segments']):
            tr = sg['track']; g = sg['gait']
            segs.append(dict(name=name, cmd=c, exy=r4(tr and tr['exy']), ewz=r4(tr and tr['ewz']),
                             gait=None if g is None else S.gait_label(g), stride=r4(g and g.get('stride_hz'))))
        g1 = s['B1']['segments'][1]['gait']
        ev = P.get(step)
        out.append(dict(
            k=k, step=step, ret=r4(ev and ev['eval/episode_reward']), len=r4(ev and ev['eval/avg_episode_length']),
            fell=r4(s['B1']['fell_t']), segs=segs, push=S.push_threshold(s),
            terrain={kind: r4(S.terrain_survival(s, (kind,))) for kind in ('rough', 'slope', 'step')},
            grid_falls=int(sum(x['fell_t'] is not None for x in s['B3'])), grid_n=len(s['B3']),
            duty=None if g1 is None else [r4(x) for x in g1['duty']],
            standstill=r4(s['B1']['standstill']), other=r4(s['B1']['other_frac']), chatter=r4(s['B1']['chatter']),
            sat=r4(s['B1']['sat']), std=r4(s['B1']['std']), power=r4(s['B1']['power']),
            feet=feet, t=[r4(x) for x in z['t'][idx]], vx=[r4(x) for x in z['v'][idx, 0]], vy=[r4(x) for x in z['v'][idx, 1]],
            wz=[r4(x) for x in z['wz'][idx]], cmd=[[r4(c) for c in z['cmd'][i]] for i in idx],
            clip=f'media/dynamics/{run}_clips/k{k:02d}.mp4'))
    dst = S.ROOT / 'site' / 'data' / f'explorer_{run}.json'
    dst.write_text(json.dumps(dict(run=run, course=[[d, list(c)] for d, c in B.COURSE], names=S.COURSE_NAMES,
                                   ckpts=out), separators=(',', ':')))
    return dst, len(out), round(dst.stat().st_size / 1e3)


if __name__ == '__main__':
    print(build(sys.argv[1] if len(sys.argv) > 1 else 'Cd'))

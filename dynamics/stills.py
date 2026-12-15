"""Still images for the website, each a frame of a real rollout (deterministic re-simulation of a battery test):
  hero      run C's final policy on the battery course at the 1.0 m/s segment (flat repository scene), wide render
  posters   the first frame of each checkpoint clip, for the progression strip (media/dynamics/<run>_clips/kNN.jpg)
  failure   a frame shortly after a fall, for a given battery case
usage: .venv-rl/bin/python dynamics/stills.py hero | posters [run] | failure <run> <k> <test> <json kwargs> <name>"""
import json, os, pathlib, sys
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np
import mujoco
from PIL import Image
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import egl_guard, go2_model  # noqa: E402
import style as S, videos as V  # noqa: E402

OUT = HERE.parent / 'media' / 'stills'


def render(m, qpos, w, h, lookat, distance, azimuth, elevation):
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, w); m.vis.global_.offheight = max(m.vis.global_.offheight, h)
    m.vis.quality.shadowsize = 8192
    d = mujoco.MjData(m); r = mujoco.Renderer(m, h, w); r.update_scene(d); r.render(); egl_guard.check()
    d.qpos[:] = qpos; mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat; cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    r.update_scene(d, camera=cam); img = r.render().copy(); r.close()
    return img


def hero(run='C', t=8.47):
    """Run C's final checkpoint on the battery course (flat, the repository scene), forward 1.0 m/s segment."""
    import battery as B
    npz = HERE.parent / 'runs' / run / 'final.npz'; m = go2_model.model('repo')
    f, T = B.sched_fn(B.COURSE); r = B.rollout(m, B.Policy(npz), f, 9.0, hi=True)
    j = int(np.argmin(np.abs(r['h_t'] - t))); q = r['h_qpos'][j]
    az = np.deg2rad(104); right = np.array([np.sin(az), -np.cos(az), 0.0])     # camera's horizontal right axis
    img = render(m, q, 1700, 890, lookat=q[:3] + np.array([0.0, 0.0, -0.06]) - 0.62 * right, distance=1.3, azimuth=104,
                 elevation=-7)
    OUT.mkdir(parents=True, exist_ok=True); p = OUT / 'hero.jpg'; Image.fromarray(img).save(p, quality=88)
    info = dict(file=str(p.relative_to(HERE.parent)), run=run, test='B1 course, command vx 1.0 m/s', t=float(r['h_t'][j]),
                fell=r['fell_t'], vx_body=float(r['v'][min(len(r['v']) - 1, int(t / 0.02)), 0]))
    (OUT / 'hero.json').write_text(json.dumps(info, indent=1)); return info


def posters(run='Cd'):
    d = HERE.parent / 'media' / 'dynamics' / f'{run}_clips'; n = 0
    import imageio.v3 as iio
    for mp4 in sorted(d.glob('k*.mp4')):
        f = iio.imread(mp4, index=0); Image.fromarray(f).save(mp4.with_suffix('.jpg'), quality=85); n += 1
    return dict(posters=n)


def failure(run, k, test, kw, name, after=0.35):
    """A frame 0.25 s before the battery's fall time (fall: base below 0.15 m or tilt over 60 deg), or at kw['_t'] s for
    a case without a fall (run A standing while commanded to walk)."""
    bat = S.battery(run); npz = HERE.parent / 'runs' / run / 'np' / (bat[k][2].name + '.npz')
    kw = dict(kw); t_fixed = kw.pop('_t', None)
    m, r = V.resim(npz, test, **kw)
    t = t_fixed if t_fixed is not None else (r['fell_t'] or r['h_t'][-1]) - 0.6 + after
    j = int(np.argmin(np.abs(r['h_t'] - t))); q = r['h_qpos'][j]
    img = render(m, q, 640, 480, lookat=q[:3], distance=1.4, azimuth=135, elevation=-16)
    OUT.mkdir(parents=True, exist_ok=True); p = OUT / f'{name}.jpg'; Image.fromarray(img).save(p, quality=86)
    info = dict(file=str(p.relative_to(HERE.parent)), run=run, k=k, step=bat[k][0], test=test, kw=kw, t=float(r['h_t'][j]),
                fell_t=r['fell_t'])
    (OUT / f'{name}.json').write_text(json.dumps(info, indent=1, default=float)); return info


if __name__ == '__main__':
    w = sys.argv[1]
    if w == 'hero':
        print(hero())
    elif w == 'posters':
        print(posters(sys.argv[2] if len(sys.argv) > 2 else 'Cd'))
    else:
        print(failure(sys.argv[2], int(sys.argv[3]), sys.argv[4], json.loads(sys.argv[5]), sys.argv[6]))

"""Render a trajectory saved by analyse.py (profile_traj.npz: qpos at 2 ms, time, command) to MP4 + small GIF.
usage: .venv-rl/bin/python render_saved.py runs/<name>/profile_traj.npz"""
import json, os, pathlib, sys
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import go2_model, render  # noqa: E402

z = np.load(sys.argv[1]); t, c = z['t'], z['cmd']; title = str(z['title']); out = str(HERE / 'media' / pathlib.Path(str(z['out'])).name)   # stored path may be absolute and from another checkout
m = go2_model.model('repo')
ov = lambda k: (f'{title}   t {t[k]:.1f} s\ncommand vx {c[k][0]:+.2f} vy {c[k][1]:+.2f} wz {c[k][2]:+.2f}\n'
                'CPU MuJoCo, repo scene.xml (sim-to-sim)')
v = render.render_qpos(m, z['Q'], 1 / float(np.median(np.diff(t))), out + '.mp4', gif=out + '.gif', overlay=ov,
                       gif_width=256, gif_fps=6)
print(json.dumps(v))

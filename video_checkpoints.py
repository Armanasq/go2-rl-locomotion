"""Learning-progress video: several checkpoints of one run, each driven for 5 s on CPU MuJoCo (repo scene.xml, float64)
through the same observation and 4 ms torque hold as policy_np.HarnessController, segments joined into one MP4 + GIF.
Command schedule per segment: 0-1 s stand (0,0,0); 1-3.5 s forward 0.5 m/s; 3.5-5 s turn 0.8 rad/s.
Per segment it also records: fell (module 16 fall test), mean forward speed over 2-3.5 s, mean yaw rate over 4-5 s.
Runs on CPU only (JAX_PLATFORMS=cpu for the export unpickling).
usage: .venv-rl/bin/python video_checkpoints.py <run> [n_ckpts=5]"""
import json, os, pathlib, sys
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np
import mujoco
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import go2_model, policy_np, render  # noqa: E402

SCHED = [(1.0, (0.0, 0.0, 0.0)), (2.5, (0.5, 0.0, 0.0)), (1.5, (0.0, 0.0, 0.8))]


def cmd_at(t):
    t0 = 0.0
    for dur, c in SCHED:
        if t < t0 + dur:
            return np.array(c)
        t0 += dur
    return np.array(SCHED[-1][1])


def drive(m, npz, T=5.0):
    pi = policy_np.NumpyPolicy(npz); pi.reset_obs(); d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
    lo, hi = m.actuator_ctrlrange.T; a = np.zeros(12); Q, V, W = [], [], []; fell_t = None
    n_ctrl = round(pi.ctrl_dt / pi.pd_dt); n_hold = round(pi.pd_dt / m.opt.timestep)
    for k in range(round(T / pi.ctrl_dt)):
        a = pi(pi.obs(d, a, cmd_at(d.time))); tgt = policy_np.Q_HOME + pi.scale * a
        for _ in range(n_ctrl):
            d.ctrl[:] = np.clip(pi.kp * (tgt - d.qpos[7:]) - pi.kd * d.qvel[6:], lo, hi)
            for _ in range(n_hold):
                mujoco.mj_step(m, d)
            Q.append(d.qpos.copy())
        R = np.zeros(9); mujoco.mju_quat2Mat(R, d.qpos[3:7]); R = R.reshape(3, 3)
        V.append((R.T @ d.qvel[:3])[0]); W.append(d.qvel[5])
        if fell_t is None and (d.qpos[2] < 0.15 or R[2, 2] < np.cos(np.deg2rad(60))):
            fell_t = d.time
    V, W = np.array(V), np.array(W); t = (np.arange(len(V)) + 1) * pi.ctrl_dt
    return np.array(Q), dict(fell_t=fell_t, vx_2_3p5=float(V[(t > 2) & (t <= 3.5)].mean()),
                             wz_4_5=float(W[(t > 4) & (t <= 5)].mean()), step=int(np.load(npz)['step']))


def main():
    run = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    rd = HERE / 'runs' / run
    cks = sorted(rd.glob('ckpt_*.pkl'))
    pick = [cks[round(i)] for i in np.linspace(0, len(cks) - 1, min(n, len(cks)))]
    m = go2_model.model('repo'); Qs, labels, rows = [], [], []
    for p in pick:
        npz = p.with_suffix('.npz')
        if not npz.exists():   # export in a child process: unpickling imports JAX, and ffmpeg's fork after JAX is unsafe
            import subprocess
            subprocess.run([sys.executable, '-c', f'import sys; sys.path.insert(0, {str(HERE)!r}); import policy_np; '
                            f'policy_np.export({str(p)!r}, {str(npz)!r})'], check=True,
                           env=os.environ | dict(JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES=''))
        Q, info = drive(m, npz); rows.append(dict(ckpt=p.name, **info)); Qs.append(Q)
        labels += [f'{run}  checkpoint {info["step"] / 1e6:.0f} M steps'] * len(Q)
        print(rows[-1], flush=True)
    Q = np.concatenate(Qs); fps_in = 1.0 / (m.opt.timestep * 2)
    tt = lambda k: (k % len(Qs[0])) / fps_in

    def overlay(k):
        c = cmd_at(tt(k)); return f'{labels[k]}\ncommand vx {c[0]:.1f} m/s  wz {c[2]:.1f} rad/s   t {tt(k):.1f} s\nCPU MuJoCo, repo scene.xml'
    vid = render.render_qpos(m, Q, fps_in, HERE / 'media' / f'step4_{run}_checkpoints.mp4',
                             gif=HERE / 'media' / f'step4_{run}_checkpoints.gif', overlay=overlay,
                             gif_width=256, gif_fps=6)
    out = dict(rows=rows, video=vid, schedule=SCHED)
    (rd / 'checkpoint_video.json').write_text(json.dumps(out, indent=1)); print(json.dumps(vid))


if __name__ == '__main__':
    main()

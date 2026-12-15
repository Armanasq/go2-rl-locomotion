"""Is standing still a near-optimum of the registered reward? Known-answer comparison on CPU MuJoCo (repo scene.xml):
the env's own reward functions (go2_env.r_* / c_*, CPU JAX), evaluated with the env's bookkeeping (20 ms steps, finite-
difference foot velocity, contact = foot centre below 23 mm, air time, swing peak) along:
  W  module 09's expert trot (a walking gait that tracks 0.5 m/s to 0.016 m/s in module 16's harness)
  S  run A's last checkpoint (it stands and turns, does not translate)
  H  a pure PD hold of the home pose (no policy)
all three under the command (0.5, 0, 0), 6 s, statistics over 2 to 6 s. Action-rate is unknown for W and H and set to 0.
Criterion written before running: none (a measurement). Interpretation: if S or H scores within ~10 % of W per step, the
reward gives PPO little pull from standing to walking at this command.
usage: JAX_PLATFORMS=cpu .venv-rl/bin/python smoke/diag_step4_reward_landscape.py ['{"energy": -0.0002}']"""
import json, pathlib, sys
import numpy as np
import mujoco
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); from paths import MODULES; MOD = MODULES
for p in (HERE.parent, MOD, MOD / 'm16_learning', MOD / 'm09_locomotion'):
    sys.path.insert(0, str(p))
import go2_env as E, policy_np, learning as Lr, sim  # noqa: E402

import os
CMD = np.array([float(x) for x in os.environ.get('DIAG_CMD', '0.5 0 0').split()]); T = 6.0   # DIAG_CMD='0.2 0 0'
# DIAG_POLICY_CMD: the command given to the policy, when it differs from the command the reward scores (to hold the gait fixed
# and move only the speed: command A3 a little higher so that it walks at CMD)
PCMD = np.array([float(x) for x in os.environ.get('DIAG_POLICY_CMD', ' '.join(map(str, CMD))).split()])
SC = dict(E.DEFAULTS['scales'], **(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})); SIG = float(os.environ.get('DIAG_SIGMA', E.DEFAULTS['tracking_sigma'])); HMAX = E.DEFAULTS['max_foot_height']; SIGF = float(os.environ.get('DIAG_SIGMA_FINE', 'nan'))


def record(kind):
    """qpos, qvel, tau sampled every 20 ms (end of each 20 ms step), from module 16's settled stand."""
    m, d = sim.load(); feet = [m.geom(f).id for f in E.FEET]; rows = []; k = [0]

    def on_step(m_, d_):
        k[0] += 1
        if k[0] % 10 == 0:                     # 2 ms steps -> every 20 ms
            rows.append((d_.qpos.copy(), d_.qvel.copy(), d_.actuator_force[sim.index(m_).act].copy(),
                         d_.geom_xpos[feet].copy()))
    cmd_fn = lambda t: CMD
    if kind == 'W':
        Lr.rollout(m, d, None, cmd_fn, T, expert=Lr.Expert(m, 'm09'), on_step=on_step)
    elif kind == 'S':
        Lr.rollout(m, d, policy_np.HarnessController(HERE.parent / os.environ.get('DIAG_POLICY', 'runs/A/last.npz'), d), lambda t: PCMD, T, on_step=on_step)
    else:
        q0 = policy_np.Q_HOME
        Lr.rollout(m, d, lambda o: 35 * (q0 - d.qpos[7:19]) - 0.5 * d.qvel[6:18], cmd_fn, T, on_step=on_step)
    return rows


def score(rows):
    q_home = policy_np.Q_HOME; m = sim.load()[0]
    lo, hi = m.jnt_range[1:].T; mid = (lo + hi) / 2; half = (hi - lo) / 2 * E.DEFAULTS['soft_limit_factor']
    air = np.zeros(4); last_c = np.zeros(4, bool); peak = np.zeros(4); fp_prev = rows[0][3]; out = []
    for qpos, qvel, tau, fp in rows[1:]:
        fv = (fp[:, :2] - fp_prev[:, :2]) / 0.02; fp_prev = fp
        c = fp[:, 2] < E.CONTACT_Z; cf = c | last_c; first = (air > 0) * cf
        air = air + 0.02; peak = np.maximum(peak, fp[:, 2] - E.FOOT_R)
        quat = qpos[3:7]; vb = np.asarray(E.quat_rotate_inv(quat, qvel[:3])); wb = qvel[3:6]
        R = np.zeros(9); mujoco.mju_quat2Mat(R, quat); R = R.reshape(3, 3); up = R[:, 2]; ww = R @ wb
        q, dq = qpos[7:], qvel[6:]
        t = dict(tracking_lin_vel=E.r_tracking_lin_vel(CMD, vb, SIG), tracking_ang_vel=E.r_tracking_ang_vel(CMD, wb, SIG),
                 lin_vel_z=E.c_lin_vel_z(qvel[:3]), ang_vel_xy=E.c_ang_vel_xy(ww), orientation=E.c_orientation(up),
                 stand_still=E.c_stand_still(CMD, q, q_home), termination=0.0, pose=E.r_pose(q, q_home),
                 torques=E.c_torques(tau), action_rate=0.0, energy=E.c_energy(dq, tau),
                 feet_slip=E.c_feet_slip(CMD, fv, c), feet_clearance=E.c_feet_clearance(fv, fp[:, 2] - E.FOOT_R, HMAX),
                 feet_height=E.c_feet_height(CMD, peak, first, HMAX), feet_air_time=E.r_feet_air_time(CMD, air, first),
                 dof_pos_limits=E.c_dof_pos_limits(q, mid - half, mid + half))
        if 'tracking_lin_vel_fine' in SC:   # run C's narrow kernels (DECISIONS D14); weights from argv, sigma from DIAG_SIGMA_FINE
            t['tracking_lin_vel_fine'] = E.r_tracking_lin_vel(CMD, vb, SIGF); t['tracking_ang_vel_fine'] = E.r_tracking_ang_vel(CMD, wb, SIGF)
        out.append({k: float(v) * SC[k] for k, v in t.items()} | dict(vx=float(vb[0]), vy=float(vb[1])))
        air = air * ~c; last_c = c; peak = peak * ~c
    return out


res = {}
for kind in ('W', 'S', 'H'):
    s = score(record(kind))[100:]          # 2 to 6 s
    mean = {k: float(np.mean([r[k] for r in s])) for k in s[0]}
    mean['total_scaled_per_step'] = float(np.mean([max(sum(v for kk, v in r.items() if kk not in ('vx', 'vy')), 0) for r in s]))
    res[kind] = mean
    print(kind, round(mean['total_scaled_per_step'], 3), 'vx', round(mean['vx'], 3), 'vy', round(mean['vy'], 3),
          {k: round(v, 3) for k, v in mean.items() if k not in ('vx', 'vy', 'total_scaled_per_step') and abs(v) > 0.003})
tag = ('' if len(sys.argv) < 2 else '_' + '_'.join(f'{k}{v}' for k, v in json.loads(sys.argv[1]).items())) + ('' if CMD.tolist() == [0.5, 0, 0] else '_cmd' + '_'.join(f'{x:g}' for x in CMD)) + ('' if SIG == 0.25 else f'_sigma{SIG:g}') + ('' if np.array_equal(PCMD, CMD) else '_pcmd' + '_'.join(f'{x:g}' for x in PCMD))
res['scales'] = SC
(HERE / f'diag_step4_reward_landscape{tag}.json').write_text(json.dumps(res, indent=1))

"""Diagnosis of the S1b failure (PD hold of 'home' sinks 35.6 mm at Kp 35). Hypothesis H1: PD compliance under gravity.

Tests, with predictions written before running (2026-12-15, before machine 05:15Z):
  T1  at the keyframe, the static leg torques that carry the weight are tau = J^T f with f = (0, 0, m g / n_feet) per foot
      (statics, module 04: tau = J^T f). With PD alone the joint must deflect by dq = tau / Kp before the motor makes that
      torque, and the base sinks by dz ~ J_z dq. H1 predicts the first-order dz from this statics hand calculation to
      within 30 % of the measured 35.6 mm (Kp 35) and 75.5 mm (Kp 20) - geometry is nonlinear, so 30 %, not 1 %.
  T2  Kp scan 35, 70, 140, 280 (Kd scaled by sqrt(Kp/35)): H1 predicts dz roughly proportional to 1/Kp, i.e. Kp * dz within
      a factor 1.5 across the scan, and dz <= 10 mm from Kp >= 140.
  T3  Kp 35, Kd 0.5 plus feed-forward tau_ff = J^T f computed once at the keyframe: H1 predicts dz <= 10 mm.
  T4  the keyframe itself: foot sphere centres at z = 0.27 sit within 0 to 22 mm of the floor (else the start is a drop).
If T1-T3 hold, the model is not at fault; S1b stays FAIL as written (it named the training gains) and the cause is recorded.
"""
import json, pathlib, sys
import numpy as np
import mujoco
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); from paths import MODULES; sys.path.insert(0, str(MODULES))
from common import require_model  # noqa: E402

FEET = ('FL', 'FR', 'RL', 'RR')


def setup():
    m = mujoco.MjModel.from_xml_path(require_model(scene=True)); d = mujoco.MjData(m)
    k = m.key('home').id; mujoco.mj_resetDataKeyframe(m, d, k); mujoco.mj_forward(m, d)
    return m, d, k


def statics(m, d):
    """tau = J^T f per leg for f = m g / 4 upward on each foot sphere centre; returns tau (12,) and Jz rows."""
    mass = m.body_subtreemass[1]; g = -m.opt.gravity[2]
    tau = np.zeros(12); Jz = np.zeros((4, 12))
    for i, f in enumerate(FEET):
        gid = m.geom(f).id; jp = np.zeros((3, m.nv)); mujoco.mj_jacGeom(m, d, jp, None, gid)
        J = jp[:, 6:]                                          # foot velocity w.r.t. joint rates (base fixed)
        F = np.array([0, 0, mass * g / 4])
        # ground pushes up on the foot; the joint torque that balances it is -J^T F (motor holds the leg against the floor)
        tau += -J.T @ F
        Jz[i] = J[2]
    return tau, Jz


def hold(kp, kd, tau_ff=None, dur=5.0):
    m, d, k = setup(); q0 = m.key_qpos[k][7:].copy(); z0 = m.key_qpos[k][2]
    lo, hi = m.actuator_ctrlrange.T; z = []
    for _ in range(round(dur / m.opt.timestep)):
        tau = kp * (q0 - d.qpos[7:]) - kd * d.qvel[6:] + (0 if tau_ff is None else tau_ff)
        d.ctrl[:] = np.clip(tau, lo, hi); mujoco.mj_step(m, d); z.append(d.qpos[2])
    z = np.array(z)
    return dict(dz_max_mm=float(np.abs(z - z0).max() * 1e3), dz_end_mm=float((z0 - z[-1]) * 1e3),
                q_err_end=(q0 - d.qpos[7:]).tolist(), xy_mm=float(np.linalg.norm(d.qpos[:2]) * 1e3))


def main():
    m, d, k = setup()
    out = {}
    out['T4_foot_z_at_key_mm'] = (d.geom_xpos[[m.geom(f).id for f in FEET], 2] * 1e3).tolist()
    tau, Jz = statics(m, d)
    out['tau_static_Nm'] = tau.tolist()
    for kp, meas in ((35.0, 35.57), (20.0, 75.53)):
        dq = -tau / kp                                         # motor torque kp*(q0-q) must equal tau -> q - q0 = -tau/kp
        # FIX (found by T1 printing a negative sink): a foot that moves up relative to the base by Jz dq lowers the base by
        # the same amount, so the sink is +mean(Jz dq). The first run had a minus sign here (kept in the report).
        dz_pred = np.mean(Jz @ dq) * 1e3
        out[f'T1_kp{kp:g}'] = dict(dz_pred_mm=float(dz_pred), dz_meas_mm=meas, rel=float(abs(dz_pred - meas) / meas))
    scan = {}
    for kp in (35.0, 70.0, 140.0, 280.0):
        h = hold(kp, 0.5 * np.sqrt(kp / 35)); scan[kp] = h
    out['T2_scan'] = {str(k_): v for k_, v in scan.items()}
    out['T2_kp_times_dz'] = {str(k_): k_ * v['dz_end_mm'] for k_, v in scan.items()}
    out['T3_ff'] = hold(35.0, 0.5, tau_ff=tau)
    out['T1_pass'] = all(out[f'T1_kp{kp:g}']['rel'] <= 0.3 for kp in (35.0, 20.0))
    kd_ = list(out['T2_kp_times_dz'].values())
    # FIX: the first run let a negative product pass the ratio test (max/min < 0); require all positive.
    out['T2_pass'] = bool(min(kd_) > 0 and max(kd_) / min(kd_) <= 1.5 and all(scan[k_]['dz_max_mm'] <= 10 for k_ in (140.0, 280.0)))
    # POST-HOC tests, added after T2 failed (written before their run, 2026-12-15, before machine 05:15Z):
    # T2b joint level: Kp x mean knee error is the knee's static torque; H1 predicts it constant within 1.5x over the scan
    #     and within 30 % of the statics value |tau_knee| = 6.18 N m.
    # T1b base level: the sink is PD sag minus the rise of the base while the soft contact settles from the keyframe (feet
    #     at 3.6 mm) to its equilibrium; that rise is measured from the stiffest run (Kp 280, dz_end) as r = PD sag(280)
    #     - dz_end(280), and H1 predicts dz_end(Kp) = sag_lin(Kp) - r within 4 mm for every Kp in the scan.
    knee = [2, 5, 8, 11]
    kt = {k_: k_ * float(np.mean(np.array(v['q_err_end'])[knee])) for k_, v in scan.items()}
    out['T2b_kp_times_knee_err_Nm'] = {str(k_): v for k_, v in kt.items()}
    out['T2b_pass'] = bool(max(kt.values()) / min(kt.values()) <= 1.5 and
                           all(abs(v - abs(tau[2])) / abs(tau[2]) <= 0.3 for v in kt.values()))
    sag = {k_: out['T1_kp35']['dz_pred_mm'] * 35.0 / k_ for k_ in scan}
    r = sag[280.0] - scan[280.0]['dz_end_mm']
    out['T1b'] = {str(k_): dict(pred=sag[k_] - r, meas=scan[k_]['dz_end_mm']) for k_ in scan} | dict(rise_mm=r)
    out['T1b_pass'] = bool(all(abs(sag[k_] - r - scan[k_]['dz_end_mm']) <= 4 for k_ in scan))
    out['T3_pass'] = out['T3_ff']['dz_max_mm'] <= 10
    out['T4_pass'] = all(0 <= v <= 22 for v in out['T4_foot_z_at_key_mm'])
    print(json.dumps(out, indent=1))
    (HERE / 'diag_step1_sag.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()

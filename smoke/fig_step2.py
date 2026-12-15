"""Step 2 figures: the MDP block diagram (observation, policy, PD, physics, reward) and the reward-term unit-test table."""
import json, os, pathlib, subprocess, sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); from paths import MODULES; sys.path.insert(0, str(MODULES)); import figstyle as fs  # noqa: E402

C = fs.C
fig, ax = fs.diagram(12, 5.2, xlim=(0, 12), ylim=(0, 5.2), equal=False)
fs.box(ax, (0.2, 2.6), 2.6, 2.2, 'observation, 48\nv_body 3 · gyro 3 · gravity 3\nq − q_home 12 · dq 12\nlast action 12 · command 3\n'
       '(+ uniform noise, P)', color=C['est'])
fs.box(ax, (3.5, 3.1), 2.2, 1.3, 'policy MLP\n512-256-128, tanh-Gauss\n50 Hz', color=C['est'])
fs.box(ax, (6.4, 3.1), 2.2, 1.3, 'joint PD, 250 Hz\nτ = 35 (q_home + 0.5 a − q)\n− 0.5 dq, clipped', color=C['plan'])
fs.box(ax, (9.3, 3.1), 2.4, 1.3, "MuJoCo (Warp, GPU)\nrepo scene.xml, 2 ms\n2 steps per torque", color=C['gt'])
fs.arrow(ax, (2.8, 3.75), (3.5, 3.75)); fs.arrow(ax, (5.7, 3.75), (6.4, 3.75), 'a ∈ R¹²')
fs.arrow(ax, (8.6, 3.75), (9.3, 3.75), 'τ ∈ R¹²')
ax.plot([10.5, 10.5, 2.95], [3.1, 2.75, 2.75], color=C['ink'], lw=1.2); fs.arrow(ax, (3.0, 2.75), (2.8, 2.75))
ax.text(6.5, 2.82, 'state every 20 ms → observation, reward, termination', ha='center', fontsize=8)
fs.arrow(ax, (10.5, 2.75), (10.5, 2.35))
fs.box(ax, (4.0, 0.15), 7.7, 2.05, 'reward × dt, clipped at 0 (P)\n'
       '+1.0 exp(−|v_xy − c_xy|²/0.25)  +0.5 exp(−(ω_z − c_ω)²/0.25)  +0.5 pose  +0.1 air time\n'
       '−0.5 v_z²  −0.05 |ω_xy|²  −5 orientation  −1 joint limits  −1 termination  −1 stand still\n'
       '−2e−4 (|τ|₂+|τ|₁)  −1e−2 |Δa|²  −1e−3 |dq||τ|  −2 clearance  −0.2 swing height  −0.1 slip', color=C['good'])
fs.box(ax, (0.2, 0.15), 3.4, 2.05, 'termination (module 16)\nz < 0.15 m or tilt > 60°\n\ncommand: resample every\nExp(5 s), P sampler', color=C['bad'])
fs.save(fig, HERE.parent / 'figures/step2_mdp')

# unit-test table: rerun pytest to collect CASES, draw them
env = dict(os.environ, JAX_PLATFORMS='cpu')
code = ("import sys,json,pytest; sys.path.insert(0,'.'); import test_go2_env as T;"
        "r=pytest.main(['-q','test_go2_env.py','-p','no:cacheprovider']);"
        "json.dump(dict(rc=int(r),cases=T.CASES),open('smoke/step2_unit_cases.json','w'),indent=1)")
subprocess.run([sys.executable if 'venv-rl' in sys.executable else '.venv-rl/bin/python', '-c', code], env=env,
               cwd=HERE.parent, check=True, capture_output=True)
cases = json.loads((HERE / 'step2_unit_cases.json').read_text())
rows = [[n, f'{v:.6g}', f'{e:.6g}', c] for n, v, e, c in cases['cases']]
fig, ax = plt.subplots(figsize=(12, 0.32 * len(rows) + 0.8)); ax.axis('off')
t = ax.table(cellText=rows, colLabels=['term', 'code', 'hand value', 'hand calculation'], loc='center', cellLoc='left',
             colWidths=[0.2, 0.1, 0.1, 0.6])
t.auto_set_font_size(False); t.set_fontsize(8)
ax.set_title(f"Reward terms on hand-computed states: {len(rows)} cases, pytest exit code {cases['rc']}", fontsize=9)
fs.save(fig, HERE.parent / 'figures/step2_reward_unit_tests')
print('ok', len(rows), cases['rc'])

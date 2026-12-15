"""Unit tests of the MDP's pure functions on hand-computed states (step 2). Each expected value is worked out by hand in the
comment next to it; the frame rotation is checked against SciPy. Runs on the CPU backend in a few seconds:
  JAX_PLATFORMS=cpu .venv-rl/bin/python -m pytest -q test_go2_env.py"""
import math, os, pathlib, sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import numpy as np
import pytest
jp = pytest.importorskip('jax.numpy', reason='go2_env needs JAX (.venv-rl); .venv-eval runs test_m16b.py only')
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import go2_env as E  # noqa: E402

Q0 = jp.array([0.0, 0.9, -1.8] * 4)
CASES = []   # (name, value, expected, hand calculation) - also written to the report table by validate.py


def case(name, value, expected, calc):
    CASES.append((name, float(value), float(expected), calc))
    assert float(value) == pytest.approx(expected, rel=1e-6, abs=1e-9), (name, float(value), expected)


def test_tracking_lin_vel():
    case('tracking_lin_vel', E.r_tracking_lin_vel(jp.array([1., 0, 0]), jp.array([0.5, 0, 0]), 0.25), math.exp(-1),
         'e = 0.5 m/s, exp(-0.5^2 / 0.25) = e^-1')


def test_tracking_lin_vel_perfect():
    case('tracking_lin_vel, e = 0', E.r_tracking_lin_vel(jp.array([0.3, -0.2, 0]), jp.array([0.3, -0.2, 9.]), 0.25), 1.0,
         'xy error 0 (z ignored) -> 1')


def test_tracking_ang_vel():
    case('tracking_ang_vel', E.r_tracking_ang_vel(jp.array([0, 0, 1.]), jp.array([5., 5., 0.]), 0.25), math.exp(-4),
         'e = 1 rad/s, exp(-1 / 0.25) = e^-4 (roll, pitch rates ignored)')


def test_lin_vel_z():
    case('lin_vel_z', E.c_lin_vel_z(jp.array([1., 2., 0.3])), 0.09, '0.3^2')


def test_ang_vel_xy():
    case('ang_vel_xy', E.c_ang_vel_xy(jp.array([0.1, 0.2, 5.])), 0.05, '0.1^2 + 0.2^2')


def test_orientation():
    th = math.radians(10)
    case('orientation', E.c_orientation(jp.array([math.sin(th), 0., math.cos(th)])), math.sin(th) ** 2,
         'up axis tilted 10 deg: sin^2 10 deg = 0.030154')


def test_torques():
    case('torques', E.c_torques(jp.zeros(12).at[0].set(3.).at[1].set(-4.)), 12.0, '||(3,-4)||_2 + ||(3,-4)||_1 = 5 + 7')


def test_energy():
    case('energy', E.c_energy(jp.zeros(12).at[0].set(-2.).at[5].set(1.), jp.zeros(12).at[0].set(3.).at[5].set(10.)), 16.0,
         '|-2| 3 + |1| 10')


def test_action_rate():
    case('action_rate', E.c_action_rate(jp.ones(12), jp.zeros(12)), 12.0, '12 joints x 1^2')


def test_pose():
    case('pose', E.r_pose(Q0 + 0.1, Q0), math.exp(-0.084), '0.1^2 x (1 + 1 + 0.1) x 4 legs = 0.084; exp(-0.084)')


def test_stand_still():
    case('stand_still, cmd 0', E.c_stand_still(jp.zeros(3), Q0 + 0.1, Q0), 1.2, '12 x 0.1 when |cmd| < 0.01')
    case('stand_still, cmd 0.5', E.c_stand_still(jp.array([0.5, 0, 0]), Q0 + 0.1, Q0), 0.0, 'gated off when moving')


def test_dof_pos_limits():
    lo, hi = jp.full(12, -1.0), jp.full(12, 1.0)
    q = jp.zeros(12).at[3].set(1.2).at[7].set(-1.5)
    case('dof_pos_limits', E.c_dof_pos_limits(q, lo, hi), 0.7, '(1.2 - 1) + (-1 - -1.5) = 0.2 + 0.5')


def test_feet_slip():
    v = jp.array([[0.3, 0.4]] * 4); ct = jp.array([1., 1., 0., 0.])
    case('feet_slip', E.c_feet_slip(jp.array([0.5, 0, 0]), v, ct), 0.5, '2 stance feet x (0.3^2 + 0.4^2)')
    case('feet_slip, cmd 0', E.c_feet_slip(jp.zeros(3), v, ct), 0.0, 'gated off at zero command')


def test_feet_clearance():
    v = jp.array([[0.15, 0.2]] * 4); z = jp.full(4, 0.05)
    case('feet_clearance', E.c_feet_clearance(v, z, 0.1), 4 * 0.05 * 0.5, '4 x |0.05 - 0.1| x sqrt(0.25)')


def test_feet_height():
    peak = jp.array([0.05, 0.1, 0.2, 0.0]); fc = jp.array([1., 1., 0., 0.])
    case('feet_height', E.c_feet_height(jp.array([0.5, 0, 0]), peak, fc, 0.1), 0.25,
         'touchdown feet only: (0.5 - 1)^2 + (1 - 1)^2')


def test_feet_air_time():
    air = jp.array([0.3, 0.05, 0.4, 0.0]); fc = jp.array([1., 1., 0., 0.])
    case('feet_air_time', E.r_feet_air_time(jp.array([0, 0.3, 0]), air, fc), 0.15,
         'touchdown feet: (0.3 - 0.1) + (0.05 - 0.1)')


def test_fallen():
    up = lambda deg: math.cos(math.radians(deg))  # noqa: E731
    assert bool(E.fallen(0.14, 1.0, 0.15, 60.0)) and not bool(E.fallen(0.16, 1.0, 0.15, 60.0))
    assert bool(E.fallen(0.3, up(61), 0.15, 60.0)) and not bool(E.fallen(0.3, up(59), 0.15, 60.0))


def test_quat_rotate_inv_vs_scipy():
    from scipy.spatial.transform import Rotation
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.normal(size=4); q /= np.linalg.norm(q); v = rng.normal(size=3)
        ref = Rotation.from_quat([q[1], q[2], q[3], q[0]]).inv().apply(v)      # scipy uses (x, y, z, w)
        assert np.allclose(np.asarray(E.quat_rotate_inv(jp.array(q), jp.array(v))), ref, atol=1e-6)


def test_sample_command_keeps_or_resamples():
    import jax  # noqa: E401
    x = jp.array([0.7, -0.3, 0.2]); a = jp.array([1.5, 0.8, 1.2])
    out = np.array([np.asarray(E.sample_command(jax.random.PRNGKey(i), x, a, jp.array([0.9, 0.25, 0.5]))) for i in range(4000)])
    kept = np.isclose(out, np.asarray(x)).mean(0)
    # each component keeps its value with probability 1/2 (w_k = 0); P's sampler, read in joystick.py
    assert np.allclose(kept, 0.5, atol=0.03), kept
    zeroed = (out == 0).mean(0)
    # resampled (1/2) and zeroed with probability 1 - b: 0.05, 0.375, 0.25
    assert np.allclose(zeroed, 0.5 * (1 - np.array([0.9, 0.25, 0.5])), atol=0.03), zeroed
    assert (np.abs(out) <= np.asarray(a) + 1e-6).all()


def test_tracking_fine_kernel():   # run C (DECISIONS D14): the same kernel with sigma_f 0.01; 0.1 m/s error -> exp(-1)
    case('tracking_lin_vel_fine', E.r_tracking_lin_vel(jp.array([0.5, 0, 0]), jp.array([0.4, 0, 0]), 0.01), math.exp(-1),
         'hand: exp(-0.1^2 / 0.01)')
    case('tracking_ang_vel_fine', E.r_tracking_ang_vel(jp.array([0, 0, 0.8]), jp.array([0., 0., 0.6]), 0.01), math.exp(-4),
         'hand: exp(-0.2^2 / 0.01)')


def test_sample_command_turn_in_place_frequency():
    """D15. From x_k = (1, 1, 1), P's sampler gives vx = vy = 0 with probability (0.5 * 0.1) * (0.5 * 0.75) = 0.01875 (each
    component replaced w.p. 0.5, and the replacement zeroed w.p. 1 - b). With p_turn = 0.15 the in-place fraction is
    0.15 + 0.85 * 0.01875 = 0.1659 (hand). Monte Carlo over 200 000 keys: 3 standard errors are 0.0025."""
    import jax  # noqa: E401
    a, b = jp.array([1.5, 0.8, 1.2]), jp.array([0.9, 0.25, 0.5])
    keys = jax.random.split(jax.random.PRNGKey(0), 200_000)
    cmds = jax.vmap(lambda k: E.sample_command_turn(k, jp.ones(3), a, b, 0.15))(keys)
    frac = float(jp.mean((cmds[:, 0] == 0) & (cmds[:, 1] == 0)))
    assert abs(frac - (0.15 + 0.85 * 0.01875)) < 0.0025, frac
    assert float(jp.max(jp.abs(cmds[:, 2]))) <= 1.2


def test_obs_options_shapes_and_history():   # D17
    go2_env = E; import jax.numpy as jp
    """obs_linvel=False drops the 3 base-velocity numbers; obs_history=H stacks H frames newest first, zeros before the
    first step; the critic's input is unchanged. Hand values: 48 - 3 = 45; 45 x 3 = 135."""
    import jax  # noqa: E401
    for lin, H, size in ((True, 1, 48), (False, 1, 45), (False, 3, 135), (True, 2, 96)):
        env = go2_env.Go2Joystick(obs_linvel=lin, obs_history=H, noise_level=0.0)
        assert env.observation_size['state'] == size
        assert env.observation_size['privileged_state'] == go2_env.Go2Joystick().observation_size['privileged_state']
        s0 = jax.jit(env.reset)(jax.random.PRNGKey(0))
        assert s0.obs['state'].shape == (size,)
        if H > 1:
            F = size // H
            assert np.all(np.asarray(s0.obs['state'][F:]) == 0)                      # older frames zero at reset
            s1 = jax.jit(env.step)(s0, jp.zeros(12))
            np.testing.assert_array_equal(np.asarray(s1.obs['state'][F:2 * F]), np.asarray(s0.obs['state'][:F]))

"""Acceptance tests for module 16b that run in .venv-eval (numpy and MuJoCo only, < 60 s on one core).
- results.json (written by validate.py) meets PREREG's thresholds, except the misses named in KNOWN_MISSES.
- The numpy policy reproduces brax's own inference outputs (saved by export_check.py on the GPU) to 1e-5.
- The module 09 known answer reproduced inside validate.py.
- The adapter's observation matched the GPU env's first observation to 1e-5 in every saved sim-to-sim trace
  (smoke/smoke_sim2sim_trace.py makes the comparison and records A1_obs0_maxdiff; this test reads the records)."""
import json, pathlib, sys
import numpy as np
import pytest
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import policy_np  # noqa: E402

RES = HERE / 'results.json'
KNOWN_MISSES = {('B', 'P2')}   # (run, check) pairs that miss PREREG, with the cause in README (B: 0.0442 > 0.033, deadband edge at vy +0.25)


def _res():
    if not RES.exists():
        pytest.skip('results.json not written yet (run validate.py)')
    return json.loads(RES.read_text())


def test_known_answer_module09():
    assert _res()['known_answer_m09']['pass_']


def test_results_meet_prereg():
    r = _res(); failed = {(n, k) for n, row in r['runs'].items() for k in ('P1', 'P2', 'P3', 'P4') if not row[k]}
    assert failed == KNOWN_MISSES, failed ^ KNOWN_MISSES


@pytest.mark.parametrize('vec', sorted(HERE.glob('runs/*/export_check_vectors.npz')), ids=lambda p: p.parent.name)
def test_numpy_policy_matches_brax(vec):
    z = np.load(vec); pi = policy_np.NumpyPolicy(vec.parent / 'final.npz')
    assert np.abs(pi(z['obs']) - z['a_brax']).max() <= 1e-5


TRACES = sorted(p for p in (HERE / 'runs').glob('*/sim2sim_trace_*.json') if 'smoke' not in p.parent.name)


@pytest.mark.skipif(not TRACES, reason='no sim2sim trace records')
@pytest.mark.parametrize('tr', TRACES, ids=lambda p: f'{p.parent.name}/{p.stem}')
def test_observation_matches_gpu_env(tr):
    assert json.loads(tr.read_text())['A1_obs0_maxdiff'] <= 1e-5

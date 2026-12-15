"""Export every brax checkpoint of the given runs to float32 numpy (lossless, see policy_np.export) as
runs/<run>/np/ckpt_<step>.npz. Skips files already exported. Runs in .venv-rl on CPU.
usage: JAX_PLATFORMS=cpu .venv-rl/bin/python dynamics/export_all.py A A3 B C D Cd ..."""
import pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import policy_np  # noqa: E402

for run in sys.argv[1:]:
    rd = HERE.parent / 'runs' / run; (rd / 'np').mkdir(exist_ok=True); n = 0
    for p in sorted(rd.glob('ckpt_*.pkl')):
        out = rd / 'np' / (p.stem + '.npz')
        if not out.exists():
            policy_np.export(p, out, np.float32, True); n += 1
    print(run, 'exported', n, 'total', len(list((rd / 'np').glob('*.npz'))), flush=True)

"""Run the evaluation battery on every exported checkpoint of the given runs, in parallel worker processes (one BLAS
thread each). Output: runs/<run>/battery/<ckpt_stem>/summary.json (+ B1.npz traces). Skips finished checkpoints, and
reruns only B5 where it predates the friction fix (battery.py, B5).
usage: .venv-eval/bin/python dynamics/run_all.py <n_workers> A A3 B C D Cd ..."""
import json, os, pathlib, sys
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '1'
import multiprocessing as mp
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import terrain as TR  # noqa: E402


def job(a):
    import battery
    npz, tests = a; out = npz.parent.parent / 'battery' / npz.stem
    battery.run(npz, out, tests)
    return f'{out} {",".join(tests)}'


if __name__ == '__main__':
    n = int(sys.argv[1]); todo = []
    for run in sys.argv[2:]:
        for z in sorted((HERE.parent / 'runs' / run / 'np').glob('ckpt_*.npz')):
            sj = z.parent.parent / 'battery' / z.stem / 'summary.json'
            if not sj.exists():
                todo.append((z, ('B1', 'B2', 'B3', 'B4', 'B5')))
            else:
                done = json.loads(sj.read_text())
                redo = (('B4',) if done.get('B4_terrain_version') != TR.TERRAIN_VERSION else ()) + \
                       (('B5',) if 'B5_friction_set_on' not in done else ())   # tests from before a fix (battery.py)
                if redo:
                    todo.append((z, redo))
    print('checkpoints to evaluate', len(todo), flush=True)
    with mp.get_context('spawn').Pool(n) as pool:
        for i, o in enumerate(pool.imap_unordered(job, todo)):
            print(f'{i + 1}/{len(todo)} {o}', flush=True)

"""Unseen terrain for the evaluation battery (B4): the repository scene with its floor plane removed and a height field
in its place. The policy is blind (no height scan) and was trained on flat ground only.

Height function H(x, y) in metres, flat (H = 0) over the start zone x < 0.5 m:
  rough  RMS height h: white noise on the grid, Gaussian-smoothed (sigma 0.08 m), scaled to RMS h over x >= 1 m,
         blended in linearly over 0.5 <= x < 1 m; one field per seed
  slope  angle s degrees (negative = downhill): H = (x - x0) tan s for x > x0 = 0.5 + 0.3 * seed / 4. The first version
         had x0 = 0.5 for every seed, so its 5 slope seeds were 5 copies of one run (found 15 Dec by the results-page
         check); TERRAIN_VERSION 2 moves the foot of the slope like the step edge
  step   height h: H = h for x > 1.0 + 0.3 * seed / 4 (seed moves the edge so the gait meets it at different phases)
Grid 2 cm over x in [-2, 10] m, y in [-3, 3] m. MuJoCo interpolates the grid with triangles, so slopes are exact and a
step rises over one 2 cm cell.
Layout (checked by mj_ray in the smoke test): hfield value at row r, column c sits at
  x = cx + (2c / (ncol - 1) - 1) rx,  y = cy + (2r / (nrow - 1) - 1) ry."""
import numpy as np
import mujoco
import go2_model

X0, X1, Y0, Y1, DX = -2.0, 10.0, -3.0, 3.0, 0.02


TERRAIN_VERSION = 2


def height(kind, level, seed):
    xs = np.arange(X0, X1 + 1e-9, DX); ys = np.arange(Y0, Y1 + 1e-9, DX)
    X, Y = np.meshgrid(xs, ys)                                  # rows = y, columns = x
    if kind == 'rough':
        rng = np.random.default_rng(1000 + seed)
        z = rng.standard_normal(X.shape)
        k = np.exp(-0.5 * (np.arange(-12, 13) * DX / 0.08) ** 2); k /= k.sum()
        z = np.apply_along_axis(lambda r: np.convolve(r, k, 'same'), 1, z)
        z = np.apply_along_axis(lambda c: np.convolve(c, k, 'same'), 0, z)
        z *= level / z[:, xs >= 1.0].std()
        H = z * np.clip((X - 0.5) / 0.5, 0, 1)
    elif kind == 'slope':
        H = np.clip(X - (0.5 + 0.3 * seed / 4), 0, None) * np.tan(np.deg2rad(level))
    elif kind == 'step':
        H = np.where(X > 1.0 + 0.3 * seed / 4, level, 0.0)
    else:
        raise ValueError(kind)
    return xs, ys, H


def model(kind, level, seed, probe=False):
    """Returns (MjModel, ground(x, y) -> height by bilinear interpolation of the same grid). probe=True adds a free
    sphere (radius 0.01 m, body 'probe') for the smoke test's contact check."""
    xs, ys, H = height(kind, level, seed)
    lo, hi = float(H.min()), float(H.max()); span = max(hi - lo, 1e-4)
    s = go2_model.spec('repo')
    fl = s.geom('floor'); fric = list(fl.friction); s.delete(fl)
    s.add_hfield(name='terrain', size=[(X1 - X0) / 2, (Y1 - Y0) / 2, span, 0.1], nrow=len(ys), ncol=len(xs),
                 userdata=((H - lo) / span).ravel().tolist())
    g = s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname='terrain', name='terrain',
                             pos=[(X0 + X1) / 2, (Y0 + Y1) / 2, lo], rgba=[0.55, 0.55, 0.52, 1])
    g.friction = fric
    if probe:
        b = s.worldbody.add_body(name='probe', pos=[0, 0, 3]); b.add_freejoint(name='probe')
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0], name='probe')
    m = s.compile()

    def ground(x, y):
        i = np.clip((x - X0) / DX, 0, len(xs) - 1.000001); j = np.clip((y - Y0) / DX, 0, len(ys) - 1.000001)
        i0, j0 = int(i), int(j); a, b = i - i0, j - j0
        return float((1 - a) * (1 - b) * H[j0, i0] + a * (1 - b) * H[j0, i0 + 1] + (1 - a) * b * H[j0 + 1, i0]
                     + a * b * H[j0 + 1, i0 + 1])
    return m, ground

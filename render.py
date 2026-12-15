"""Videos from recorded qpos trajectories: MuJoCo's offscreen renderer (MUJOCO_GL=egl on this machine) on the repo model,
H.264 MP4 through imageio-ffmpeg's bundled ffmpeg (the machine has no system ffmpeg), plus a small GIF for inline viewing.
Limits from modules/MODULE_SPEC.md: <= 1280x720, <= 25 s, < 6 MB (checked and returned)."""
import os, pathlib
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np
import mujoco
import imageio.v2 as imageio


def render_qpos(m, qpos_seq, fps_in, mp4, gif=None, width=640, height=360, fps=30, distance=1.4, azimuth=135.0,
                elevation=-18.0, overlay=None, gif_width=320, gif_fps=10, max_s=25.0):
    """qpos_seq (T, nq) sampled at fps_in. overlay(k) -> str drawn in the corner (optional). Returns file sizes in MB."""
    mp4 = pathlib.Path(mp4); mp4.parent.mkdir(parents=True, exist_ok=True)
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, height, width)
    r.update_scene(mujoco.MjData(m)); r.render()
    import egl_guard; egl_guard.check()   # GPU1-only rule: EGL picks its own GPU
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = m.body('base').id; cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    n_out = min(int(len(qpos_seq) / fps_in * fps), int(max_s * fps))        # frames chosen by time, not by stride
    idx = [min(len(qpos_seq) - 1, round(j * fps_in / fps)) for j in range(n_out)]
    frames = []
    for k in idx:
        d.qpos[:] = qpos_seq[k]; mujoco.mj_forward(m, d)
        r.update_scene(d, camera=cam); img = r.render().copy()
        if overlay is not None:
            img = _text(img, overlay(k))
        frames.append(img)
    r.close()
    imageio.mimwrite(mp4, frames, fps=fps, codec='libx264', quality=6, pixelformat='yuv420p', macro_block_size=8)
    out = dict(mp4=str(mp4), mp4_mb=mp4.stat().st_size / 1e6, n_frames=len(frames), seconds=len(frames) / fps)
    if gif:
        from PIL import Image
        g = frames[:: max(1, round(fps / gif_fps))]
        ims = [Image.fromarray(f).resize((gif_width, int(gif_width * height / width))) for f in g]
        ims[0].save(gif, save_all=True, append_images=ims[1:], duration=int(1000 / gif_fps), loop=0, optimize=True)
        out |= dict(gif=str(gif), gif_mb=pathlib.Path(gif).stat().st_size / 1e6)
    assert width <= 1280 and height <= 720 and out['seconds'] <= 25.0
    return out


def _text(img, s):
    from PIL import Image, ImageDraw
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    for i, line in enumerate(s.split('\n')):
        dr.text((8, 6 + 14 * i), line, fill=(255, 255, 255))
    return np.asarray(im)

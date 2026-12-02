"""Side-by-side video of one LIBERO-Object demo as each policy sees it: no overlay, contact from motor current
(svc_point) and perfect simulator contact (oracle). Agent view on top, wrist camera below.

    python analysis/libero_overlay_video.py [--task alphabet_soup] [--demo demo_0] [--out report/media/libero_overlay.mp4]

Frames come straight from the training datasets (data/policy_datasets_v2/libero_object/<condition>/), so this is
exactly the policy's input (128 x 128, upscaled 3x with nearest neighbour for viewing).
"""
import argparse, glob
from pathlib import Path
import h5py, imageio.v2 as imageio, numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
CONDS = [("plain", "no overlay"), ("svc_point", "contact from motor current"), ("oracle", "perfect contact (simulator)")]

def frames(cond, task, demo):
    f = glob.glob(str(ROOT / f"data/policy_datasets_v2/libero_object/{cond}/libero_object/*{task}*_demo.hdf5"))[0]
    with h5py.File(f) as h:
        o = h["data"][demo]["obs"]
        return o["agentview_rgb"][()][:, ::-1], o["eye_in_hand_rgb"][()][:, ::-1]   # stored upside down

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="alphabet_soup"); ap.add_argument("--demo", default="demo_0")
    ap.add_argument("--out", default=str(ROOT / "report/media/libero_overlay.mp4")); ap.add_argument("--scale", type=int, default=3)
    a = ap.parse_args()
    data = [frames(c, a.task, a.demo) for c, _ in CONDS]
    T = min(len(d[0]) for d in data); s = 128 * a.scale; head = 34
    try: font = ImageFont.truetype("DejaVuSans.ttf", 18)
    except OSError: font = ImageFont.load_default()
    out = []
    for t in range(T):
        canvas = Image.new("RGB", (3 * s + 2 * 8, head + 2 * s + 8), "white")
        dr = ImageDraw.Draw(canvas)
        for j, (cond, label) in enumerate(CONDS):
            x = j * (s + 8)
            dr.text((x + 4, 8), label, fill="black", font=font)
            for r, img in enumerate((data[j][0][t], data[j][1][t])):
                canvas.paste(Image.fromarray(np.ascontiguousarray(img)).resize((s, s), Image.NEAREST), (x, head + r * (s + 8)))
        w, h = canvas.size
        out.append(np.asarray(canvas.crop((0, 0, w - w % 16, h - h % 16))))
    imageio.mimsave(a.out, out, fps=20, quality=6, macro_block_size=16)
    Image.fromarray(out[int(T * 0.45)]).save(Path(a.out).with_suffix(".jpg"), quality=92)
    print("wrote", a.out, T, "frames")

if __name__ == "__main__":
    main()

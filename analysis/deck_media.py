"""Collect the videos and posters used by the final presentation (report/slides/build_final_bw_deck.js) into
report/media/, each with a poster frame (.jpg) at the same aspect ratio as the video.

    python analysis/deck_media.py
"""
import shutil
from pathlib import Path
import imageio.v2 as iio
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "website/site/assets"
WS = ROOT / "data/rl_tasks/weight_sort/vx300s"
MEDIA = {   # name in report/media -> (source video, poster position in [0, 1])
    "ft_vx300s_steel_weight": (A / "showcase/vx300s/steel_weight.mp4", 0.55),
    "ft_ur5e_leap_water_bottle": (A / "showcase/ur5e_leap/water_bottle.mp4", 0.55),
    "ft_vx300s_leap_tea_box": (A / "showcase/vx300s_leap/tea_box.mp4", 0.55),
    "rl_grasp_vx300s_svc_placed": (A / "rl/vx300s/svc-residualgripperTrue_s0_ep10000_placed_camera.mp4", 0.6),
    "rl_grasp_ur5e_leap_current_placed": (A / "rl/ur5e_leap/current_s2_ep10000_placed_camera.mp4", 0.6),
    "rl_grasp_ur5e_leap_blind_timeout": (A / "rl/ur5e_leap/blind_s2_ep10000_timeout_camera.mp4", 0.6),
    "rl_grasp_ur5e_leap_current_force_masked": (A / "ablation/ur5e_leap_current_s0_ablate_ep10000.mp4", 0.6),
    "rl_grasp_vx300s_svc_force": (A / "rl/vx300s/svc-residualgripperTrue_s0_ep10000_placed_force.mp4", 0.6),
    "ws_vx300s_svc_placed": (WS / "svc-residualgripperTrue_s0/media/ep10000_placed/camera.mp4", 0.8),
    "ws_vx300s_svc_placed_force": (WS / "svc-residualgripperTrue_s0/media/ep10000_placed/force.mp4", 0.8),
    "ws_vx300s_blind_wrong_tray": (WS / "blind-residualgripperTrue_s0/media/ep10000_wrong_bin/camera.mp4", 0.8),
}

def main():
    out = ROOT / "report/media"; out.mkdir(parents=True, exist_ok=True)
    for name, (src, pos) in MEDIA.items():
        dst = out / f"{name}.mp4"
        shutil.copy(src, dst)
        r = iio.get_reader(dst); n = r.count_frames()
        Image.fromarray(r.get_data(min(n - 1, int(n * pos)))).save(out / f"{name}.jpg", quality=90)
        print(f"{name}: {n} frames, {dst.stat().st_size // 1024} KB")

if __name__ == "__main__":
    main()

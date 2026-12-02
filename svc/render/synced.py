"""Synced multi-stream episode videos: every camera view, every graph and the text readout is its own video file,
all at the same frame rate and frame count, so any subset can be laid over or next to each other in an editor by
starting them at 0:00. A combined layout can be composed from the same frames.

    vs = VideoSet(out_dir, fps=30)
    g = Graph("grip", t, "Grip force per jaw", "N", (0, 5))          # one graph = one figure = one stream
    g.line(y, "#d95926", "estimated"); g.line(y_true, TRUE_C, "true", true=True)
    g.finish()
    for i in range(len(t)):
        vs.write("graph_grip", g.frame(i)); vs.write("camera_main", img) ...
    vs.close()

Graphs are drawn once with matplotlib (dark theme); per frame only the elapsed trace, a marker and the cursor are
drawn with cv2 on a copy, so a 500-frame episode costs ~1 s per graph.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from PIL import ImageFont

BG = "#141417"
INK, MUTED, GRID = "#f0efec", "#a3a29a", "#2c2c31"
TRUE_C = "#c3c2b7"


def rgb(h: str) -> tuple[int, int, int]:
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def smooth(x: np.ndarray, n: int) -> np.ndarray:
    """Centred moving average along axis 0 (display only)."""
    if n <= 1:
        return x
    k = np.ones(n) / n
    pad = np.pad(x, ((n // 2, n - 1 - n // 2),) + ((0, 0),) * (x.ndim - 1), mode="edge")
    return np.apply_along_axis(lambda c: np.convolve(c, k, mode="valid"), 0, pad)


def font(size: int, bold: bool = False):
    path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal"))
    return ImageFont.truetype(path, size)


class Graph:
    """One time-series panel as its own image stream. size = output pixels; the layout is designed at 640x360 and
    scaled, so a 1280x720 graph looks like the 640x360 one at twice the resolution."""

    BASE = (640, 360)

    def __init__(self, name, t, title, unit, ylim, bands=(), size=(1280, 720)):
        self.name, self.t, self.size = name, t, size
        self.s = size[0] / self.BASE[0]
        w, h = self.BASE
        self.fig = plt.figure(figsize=(w / 100, h / 100), dpi=100 * self.s, facecolor=BG)
        ax = self.fig.add_axes([62 / w, 46 / h, (w - 80) / w, (h - 98) / h], facecolor=BG)
        ax.set_xlim(t[0], t[-1])
        ax.set_ylim(*ylim)
        for sp in ax.spines.values():
            sp.set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=10, length=3)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_xlabel("time [s]", color=MUTED, fontsize=10, labelpad=2)
        ax.set_title(title, color=INK, fontsize=13, loc="left", pad=26, fontweight="bold")
        ax.text(1.0, 1.02, unit, transform=ax.transAxes, color=MUTED, fontsize=10, ha="right", va="bottom")
        for t0, t1, lab, col in bands:
            ax.axvspan(t0, t1, color=col, alpha=0.13, lw=0)
            ax.text((t0 + t1) / 2, ylim[1], lab, color=MUTED, fontsize=9, ha="center", va="top")
        self.ax, self.series = ax, []

    def line(self, y, color, label=None, lw=2.0, true=False):
        """true=True: dashed reference (ground truth); the whole episode is drawn faint, the elapsed part bright."""
        self.ax.plot(self.t, y, color=color, lw=1.0 if true else lw, alpha=0.30, ls="--" if true else "-")
        if label:
            self.ax.plot([], [], color=color, lw=1.2 if true else lw, ls="--" if true else "-", label=label)
        self.series.append(dict(y=np.asarray(y, float), color=rgb(color), lw=1 if true else 2, dashed=true))

    def legend_only(self, color, label, true=False):
        self.ax.plot([], [], color=color, lw=1.2 if true else 2.0, ls="--" if true else "-", label=label)

    def hline(self, y, color, label):
        self.ax.axhline(y, color=color, lw=1.2, ls=":", alpha=0.9)
        self.ax.text(self.t[-1], y, f" {label}", color=color, fontsize=9, va="bottom", ha="right")

    def finish(self) -> None:
        if self.ax.get_legend_handles_labels()[0]:
            n = len(self.ax.get_legend_handles_labels()[0])
            self.ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=min(n, 6), frameon=False,
                           fontsize=10 if n <= 4 else 9,
                           labelcolor=INK, borderaxespad=0.1, handlelength=1.6, columnspacing=1.0)
        self.fig.canvas.draw()
        img = np.asarray(self.fig.canvas.buffer_rgba())[..., :3]
        self.static = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA) if img.shape[1::-1] != self.size \
            else img.copy()
        fx, fy = self.size[0] / img.shape[1], self.size[1] / img.shape[0]
        lo, hi = self.ax.get_ylim()
        for sr in self.series:
            xy = self.ax.transData.transform(np.c_[self.t, np.clip(sr["y"], lo, hi)])
            sr["px"] = np.c_[xy[:, 0] * fx, (img.shape[0] - xy[:, 1]) * fy].astype(np.int32)
        b = self.ax.get_window_extent()
        self.ybox = (int((img.shape[0] - b.y1) * fy), int((img.shape[0] - b.y0) * fy))
        plt.close(self.fig)

    def frame(self, k: int) -> np.ndarray:
        img = self.static.copy()
        lw = max(1, int(round(self.s)))
        for sr in self.series:
            p = sr["px"][:k + 1]
            if len(p) < 2:
                continue
            if sr["dashed"]:                      # dashes of 9 samples every 16
                for a in range(0, len(p) - 1, 16):
                    cv2.polylines(img, [p[a:a + 9]], False, sr["color"], lw, cv2.LINE_AA)
            else:
                cv2.polylines(img, [p], False, sr["color"], sr["lw"] * lw, cv2.LINE_AA)
            cv2.circle(img, tuple(int(v) for v in p[-1]), int(4 * self.s), sr["color"], -1, cv2.LINE_AA)
        x = int(self.series[0]["px"][k, 0]) if self.series else 0
        cv2.line(img, (x, self.ybox[0]), (x, self.ybox[1]), (235, 235, 235), lw, cv2.LINE_AA)
        return img


class VideoSet:
    """One H.264 writer per stream name, opened on first write: <out_dir>/<name>.mp4."""

    def __init__(self, out_dir: Path, fps: int = 30, only: set[str] | None = None):
        self.dir, self.fps, self.only = Path(out_dir), fps, only
        self.dir.mkdir(parents=True, exist_ok=True)
        self.writers, self.counts = {}, {}

    def wants(self, name: str) -> bool:
        return self.only is None or name in self.only

    def write(self, name: str, img: np.ndarray) -> None:
        if not self.wants(name):
            return
        if name not in self.writers:
            self.writers[name] = imageio.get_writer(
                self.dir / f"{name}.mp4", fps=self.fps, codec="libx264", quality=None, macro_block_size=8,
                pixelformat="yuv420p", ffmpeg_params=["-crf", "18", "-preset", "slow"])
            self.counts[name] = 0
        self.writers[name].append_data(np.ascontiguousarray(img))
        self.counts[name] += 1

    def close(self) -> dict[str, int]:
        for w in self.writers.values():
            w.close()
        n = set(self.counts.values())
        assert len(n) <= 1, f"streams out of sync: {self.counts}"
        return dict(self.counts)


def write_readme(out_dir: Path, title: str, streams: dict[str, str], n_frames: int, fps: int) -> None:
    lines = [f"# {title}", "", f"All videos: {fps} fps, {n_frames} frames ({n_frames / fps:.2f} s), frame i of every "
             "file is the same instant. Start them all at 0:00 to combine.", "", "| file | content |", "|---|---|"]
    lines += [f"| {k}.mp4 | {v} |" for k, v in streams.items()]
    (Path(out_dir) / "README.md").write_text("\n".join(lines) + "\n")

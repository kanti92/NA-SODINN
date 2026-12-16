"""Figure 3 of the README: the same observation processed with more and more principal components.

The simulated sequence of Fig. 2 (``make_adi_animation.py``) is processed by PCA with k = 1 to 16 principal
components, and every residual cube is rotated back and averaged into one post-processed frame. The animation
goes through k one value at a time, on a card with three parts, labelled (a) to (c) so that the text of the
README can refer to them.

(a) The post-processed frame for the current k, on one colour scale for every k so that the fading shows. The
    planet is marked with a circle and two bright speckles with squares.
(b) A small patch centred on the planet and on each speckle, one per value of k, filled in as k grows. These
    are the patch sequences that NA-SODINN classifies.
(c) The signal-to-noise ratio of the planet and of the speckles, the highest value of the S/N map of Fig. 2 in a
    box of 3 x 3 pixels around each. The planet keeps most of its S/N as k grows, while the S/N of the speckles
    drops, since every new component removes more of them, and their shape changes too.

    python docs/make_pca_k_animation.py --theme dark
"""

__author__ = 'Carles Cantero'

import argparse

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

import make_adi_animation as adi  # noqa: E402

K_MAX = 16  # the numbers of principal components, 1 to K_MAX, as in NA-SODINN
SPECKLES = ((-44.5, 11.5), (15.5, 27.5))  # (x, y) offsets from the star of two bright speckles of the frame for k = 1
PATCH = 7  # half width of the patches in pixels
STEP_MS, FIRST_MS, HOLD_MS = 700, 1600, 5000  # duration of one value of k, of the first picture and of the last one
DPI = 118
T = adi.T


def post_processed():
    """The post-processed frame for every k from 1 to K_MAX, the position of the planet in it, and the pixel
    grid centred on the star."""
    frames, _, angles, _ = adi.observe()
    turned = angles - angles[0]
    flat = frames.reshape(len(frames), -1)
    centred = flat - flat.mean(axis=0)
    components = np.linalg.svd(centred, full_matrices=False)[2]
    finals = []
    for k in range(1, K_MAX + 1):
        basis = components[:k]
        residuals = (centred - centred @ basis.T @ basis).reshape(frames.shape)
        finals.append(np.mean([adi.rotate_back(r, t) for r, t in zip(residuals, turned)], axis=0))
    return np.array(finals), np.array(adi.planet_position(angles[0]))


def main(out):
    finals, planet = post_processed()
    n = adi.N
    y, x = np.mgrid[:n, :n] - n / 2 + 0.5
    targets = [planet] + [np.array(s, float) for s in SPECKLES]  # offsets from the star
    colours = [adi.RED] + [T["mark"]] * len(SPECKLES)
    names = ["planet", "speckle 1", "speckle 2"]

    centre = [(int(round(n / 2 - 0.5 + at[1])), int(round(n / 2 - 0.5 + at[0]))) for at in targets]
    snr = [adi.snr_map(f) for f in finals]
    curves = np.array([[s[r - 1:r + 2, c - 1:c + 2].max() for s in snr] for r, c in centre])
    patches = np.array([[f[r - PATCH:r + PATCH + 1, c - PATCH:c + PATCH + 1] for f in finals] for r, c in centre])
    cut = slice(n // 2 - adi.HALF, n // 2 + adi.HALF)
    scale = np.percentile(np.abs(finals[0][cut, cut][np.hypot(x, y)[cut, cut] > 12]), 99.8)
    for i, (target, curve) in enumerate(zip(names, curves)):
        print(f"{target:10s}", " ".join(f"{v:.2f}" for v in curve))

    fig = plt.figure(figsize=(15.6, 5.3), dpi=DPI, facecolor=T["bg"])
    width, height = fig.get_size_inches()
    margin = 0.1
    fig.patches.append(FancyBboxPatch((margin, margin), width - 2 * margin, height - 2 * margin,
                                      boxstyle="round,pad=0,rounding_size=0.12", transform=fig.dpi_scale_trans,
                                      fc=T["card"], ec=T["border"], lw=1.2, zorder=-1))
    title = fig.add_axes((0, 0, 1, 1), zorder=-0.5)  # in inches, so that the badge is round
    title.set_xlim(0, width)
    title.set_ylim(0, height)
    title.axis("off")
    title.add_patch(Circle((0.5, height - 0.5), 0.16, color=T["accent"]))
    title.text(0.5, height - 0.5, "3", fontsize=17, fontweight="bold", ha="center", va="center", color="white")
    title.text(0.75, height - 0.5, "Number of principal components (k)", fontsize=21, fontweight="bold",
               ha="left", va="center", color=T["title"])

    def heading(xc, text):
        fig.text(xc, 0.78, text, fontsize=14, fontweight="bold", ha="center", va="bottom", color=T["title"])

    def caption(xc, text):
        fig.text(xc, 0.075, text, fontsize=12, ha="center", va="bottom", color=T["text"], linespacing=1.25)

    heading(0.17, "(a) Post-processed frame")
    heading(0.52, "(b) Patches along k")
    heading(0.865, "(c) S/N along k")
    caption(0.17, "the same observation, processed\nwith more and more components")
    caption(0.52, "one patch per value of k, the samples\nthat NA-SODINN classifies")
    caption(0.865, "the planet keeps its S/N,\nthe speckles lose theirs")

    frame_ax = fig.add_axes((0.085, 0.2, 0.17, 0.17 * width / height))
    frame_ax.axis("off")
    look = dict(cmap="inferno", vmin=-scale, vmax=scale, origin="lower", interpolation="nearest")
    shown = frame_ax.imshow(finals[0][cut, cut], extent=(-adi.HALF, adi.HALF, -adi.HALF, adi.HALF), **look)
    frame_ax.add_patch(Circle((0, 0), 9, color=T["card"], zorder=3))
    for at, colour in zip(targets, colours):
        if colour == adi.RED:
            frame_ax.add_patch(Circle(at, 7, fill=False, ec="white", lw=1.6, zorder=4))
        else:
            frame_ax.add_patch(Rectangle(at - 6, 12, 12, fill=False, ec=adi.TRACK, lw=1.4, zorder=4))
    for side in frame_ax.spines.values():
        side.set_visible(False)
    frame_ax.add_patch(Rectangle((-adi.HALF, -adi.HALF), 2 * adi.HALF, 2 * adi.HALF, fill=False, ec=T["line"],
                                 lw=0.8, zorder=5))
    label = frame_ax.text(0, adi.HALF + 6, "", fontsize=15, fontweight="bold", ha="center", va="bottom",
                          color=T["title"])

    rows = len(targets)
    left, right, top, gap = 0.335, 0.705, 0.7, 0.012
    size = (right - left - (K_MAX - 1) * gap / 3) / K_MAX
    tall = size * width / height
    cells = []
    for i in range(rows):
        row = []
        bottom = top - (i + 1) * tall - i * 0.05
        fig.text(left - 0.008, bottom + tall / 2, names[i], fontsize=12, ha="right", va="center",
                 color=adi.RED if i == 0 else T["mark"], fontweight="bold")
        peak = np.abs(patches[i, 0]).max()
        for k in range(K_MAX):
            ax = fig.add_axes((left + k * (size + gap / 3), bottom, size, tall))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_facecolor(T["card"])
            for side in ax.spines.values():
                side.set_color(T["border"])
            image = ax.imshow(patches[i, k], cmap="inferno", vmin=-peak, vmax=peak, origin="lower",
                              interpolation="nearest", visible=False)
            row.append(image)
            if i == rows - 1 and (k + 1) in (1, 4, 8, 12, 16):
                fig.text(left + k * (size + gap / 3) + size / 2, bottom - 0.012, f"k = {k + 1}", fontsize=10.5,
                         ha="center", va="top", color=T["sub"])
        cells.append(row)

    plot = fig.add_axes((0.765, 0.27, 0.205, 0.41))
    plot.set_facecolor(T["card"])
    plot.set_xlim(0.5, K_MAX + 0.5)
    plot.set_ylim(0, curves.max() * 1.12)
    plot.set_xticks([1, 4, 8, 12, 16])
    plot.set_xlabel("k", color=T["sub"], fontsize=12)
    plot.set_ylabel("S/N", color=T["sub"], fontsize=12)
    plot.tick_params(colors=T["sub"], labelsize=10.5)
    for name, side in plot.spines.items():
        side.set_visible(name in ("left", "bottom"))
        side.set_color(T["line"])
    ks = np.arange(1, K_MAX + 1)
    lines, dots = [], []
    for i, colour in enumerate(colours):
        lines.append(plot.plot([], [], color=colour, lw=2.6 if i == 0 else 1.8, ls="-" if i < 2 else "--")[0])
        dots.append(plot.plot([], [], "o", color=colour, ms=8, mec=T["card"], mew=2)[0])
    plot.legend(lines, names, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=10.5,
                labelcolor=T["text"], handlelength=1.8, columnspacing=1.0)

    def picture(k):
        shown.set_data(finals[k - 1][cut, cut])
        label.set_text(f"k = {k}")
        for i in range(rows):
            for j in range(K_MAX):
                cells[i][j].set_visible(j < k)
            lines[i].set_data(ks[:k], curves[i, :k])
            dots[i].set_data(ks[k - 1:k], curves[i, k - 1:k])
        fig.canvas.draw()
        return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])

    pictures = [picture(k) for k in range(1, K_MAX + 1)]
    durations = [FIRST_MS] + [STEP_MS] * (K_MAX - 2) + [HOLD_MS]
    palette = pictures[-1].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    pictures = [p.quantize(palette=palette, dither=Image.Dither.NONE) for p in pictures]
    pictures[0].save(out, save_all=True, append_images=pictures[1:], duration=durations, optimize=True)
    print(out, f"{len(pictures)} pictures, {sum(durations) / 1000:.0f} s, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--theme", default="light", choices=("light", "dark"))
    args = ap.parse_args()
    T.update(adi.THEMES[args.theme])
    dark = "_dark" if args.theme == "dark" else ""
    main(Path(__file__).parent / "figures" / f"pca_k{dark}.gif")

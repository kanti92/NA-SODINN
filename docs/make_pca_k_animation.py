"""Figure 3 of the README: the same observation processed with more and more principal components.

A simulation in the style of Fig. 2 (``make_adi_animation.py``, whose optics and helpers it reuses), with two
differences that bring out how a faint planet and the speckles respond to the number k of principal components.
The planet is fainter and closer to the star, and the sky turns less, so that a model with many components
starts to take the planet too. The speckles change slowly during the night, as a mix of a few aberration
patterns that drift, so that every new component removes a little more of them. The sequence is processed by
PCA with k = 1 to 30 principal components (the demonstration run of Figs. 4 to 6 uses 1 to 16, the figure goes further so that the
planet is seen to fade), and every residual cube is rotated back and averaged into one
post-processed frame. The animation goes through k one value at a time, on a card with three parts, labelled
(a) to (c) so that the text of the README can refer to them.

(a) The post-processed frame for the current k. The planet is marked with a circle and two speckles, the
    brightest of the S/N map for k = 1, with squares.
(b) A small patch centred on the planet and on each speckle, one every two values of k, filled in as k grows.
    These are the kind of patch sequences that NA-SODINN classifies.
(c) The signal-to-noise ratio of the planet and of the speckles, the highest value of the S/N map in a box of
    3 x 3 pixels around each. The S/N of the planet first rises, as the speckles around it are removed, and
    then falls, as the model starts to take the planet too. The S/N of the speckles mostly falls.

Once k has gone through, the sequences of part (b) are sorted into the training set, the planet, a fake planet
injected into the cube, in the class C+ (label 1) and the speckles, pixels of the noise, in the class C- (label 0).
Every sample is the patch sequence together with the S/N curve of its pixel, drawn next to its stack.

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

K_MAX = 30  # the numbers of principal components, 1 to K_MAX
PATCH_EVERY = 2  # one patch every PATCH_EVERY values of k in part (b)
N_FRAMES, ROTATION = 40, 45.0  # exposures and total rotation of the sky (degrees)
RADIUS, PLANET = 40.0, 3e-5  # planet: separation (pixels) and brightness, about a third of the planet of Fig. 2
DRIFT, MODES, DECAY, CHANGING = 0.25, 10, 0.5, 0.03  # slowly drifting aberrations (rms, patterns, fall-off of
#                                                      their strength) and the part that changes every exposure
SEED = 5
SPECKLES = ((-28.5, -39.5), (10.5, 24.5))  # (x, y) offsets from the star of two speckles, bright in the S/N map for k = 1
PATCH = 7  # half width of the patches in pixels
STEP_MS, FIRST_MS, HOLD_MS = 450, 1600, 5000  # duration of one value of k, of the first picture and of the last one
DPI = 118
T = adi.T


def post_processed():
    """The post-processed frame for every k from 1 to K_MAX, the position of the planet in it, and the pixel
    grid centred on the star."""
    frames, angles = observe()
    turned = angles - angles[0]
    flat = frames.reshape(len(frames), -1)
    centred = flat - flat.mean(axis=0)
    components = np.linalg.svd(centred, full_matrices=False)[2]
    finals = []
    for k in range(1, K_MAX + 1):
        basis = components[:k]
        residuals = (centred - centred @ basis.T @ basis).reshape(frames.shape)
        finals.append(np.mean([adi.rotate_back(r, t) for r, t in zip(residuals, turned)], axis=0))
    return np.array(finals), planet_position(angles[0])


def planet_position(angle):
    """(x, y) offset from the star for a sky angle in degrees, counted from the top towards the left."""
    return np.array([-RADIUS * np.sin(np.radians(angle)), RADIUS * np.cos(np.radians(angle))])


def observe():
    """The simulated sequence and the orientation of the sky in every exposure. The phase aberrations are a
    static part, a few patterns whose strength drifts as a random walk over the night, and a small part that
    changes in every exposure, behind a perfect coronagraph, as in ``make_adi_animation.observe``."""
    n = adi.N
    rng = np.random.default_rng(SEED)
    y, x = np.mgrid[:n, :n] - n / 2 + 0.5
    pupil = ((np.hypot(x, y) <= adi.NPUP / 2) & (np.hypot(x, y) >= adi.NPUP * 0.07)).astype(float)
    inside = pupil > 0
    star = adi.image(pupil)
    peak = star.max()
    star /= peak
    static = adi.STATIC_RMS * adi.screen(rng, 1.3)
    patterns = [adi.screen(rng, 1.3) for _ in range(MODES)]
    walks = [np.cumsum(rng.normal(size=N_FRAMES)) for _ in range(MODES)]
    walks = [(w - w.mean()) / w.std() for w in walks]
    angles = adi.START_ANGLE + np.linspace(0, ROTATION, N_FRAMES)
    frames = []
    for j, angle in enumerate(angles):
        drift = sum(w[j] * p * (i + 1) ** -DECAY for i, (w, p) in enumerate(zip(walks, patterns))) / np.sqrt(MODES)
        wave = pupil * np.exp(1j * (static + DRIFT * drift + CHANGING * adi.screen(rng, 1.3)))
        speckles = adi.image(wave - wave[inside].mean() * pupil) / peak
        dx, dy = planet_position(angle)
        frames.append(speckles + PLANET * adi.shift(star, (dy, dx), order=1))
    return np.array(frames), angles


def main(out):
    finals, planet = post_processed()
    n = adi.N
    y, x = np.mgrid[:n, :n] - n / 2 + 0.5
    targets = [planet] + [np.array(s, float) for s in SPECKLES]  # offsets from the star
    colours = [adi.RED] + [T["mark"]] * len(SPECKLES)
    names = ["fake planet", "speckle 1", "speckle 2"]

    centre = [(int(round(n / 2 - 0.5 + at[1])), int(round(n / 2 - 0.5 + at[0]))) for at in targets]
    snr = [adi.snr_map(f) for f in finals]
    curves = np.array([[s[r - 1:r + 2, c - 1:c + 2].max() for s in snr] for r, c in centre])
    patches = np.array([[f[r - PATCH:r + PATCH + 1, c - PATCH:c + PATCH + 1] for f in finals] for r, c in centre])
    cut = slice(n // 2 - adi.HALF, n // 2 + adi.HALF)
    outside = np.hypot(x, y)[cut, cut] > 12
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
    title.text(0.75, height - 0.5, "Training set", fontsize=21, fontweight="bold",
               ha="left", va="center", color=T["title"])

    def heading(xc, text):
        fig.text(xc, 0.78, text, fontsize=14, fontweight="bold", ha="center", va="bottom", color=T["title"])

    def caption(xc, text):
        fig.text(xc, 0.075, text, fontsize=12, ha="center", va="bottom", color=T["text"], linespacing=1.25)

    heading(0.17, "(a) Post-processed frame")
    heading(0.52, "(b) Patches along k")
    heading(0.865, "(c) S/N along k")
    caption(0.17, "the same observation, processed\nwith more and more components")
    caption(0.52, "one patch every two values of k, each sequence\nis one training sample of its class")
    caption(0.865, "the planet rises and then falls,\nthe speckles fade")

    frame_ax = fig.add_axes((0.085, 0.2, 0.17, 0.17 * width / height))
    frame_ax.axis("off")
    shown = frame_ax.imshow(finals[0][cut, cut], extent=(-adi.HALF, adi.HALF, -adi.HALF, adi.HALF), cmap="inferno",
                            origin="lower", interpolation="nearest")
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
    ks = np.arange(1, K_MAX + 1)
    left, right, top, gap = 0.335, 0.705, 0.7, 0.012
    patch_ks = np.arange(1, K_MAX + 1, PATCH_EVERY)  # the values of k that get a patch
    size = (right - left - (len(patch_ks) - 1) * gap / 3) / len(patch_ks)
    tall = size * width / height
    cells = []
    for i in range(rows):
        row = []
        bottom = top - (i + 1) * tall - i * 0.05
        fig.text(left - 0.008, bottom + tall / 2, names[i], fontsize=11.5, ha="right", va="center",
                 color=adi.RED if i == 0 else T["mark"], fontweight="bold")
        for j, k in enumerate(patch_ks - 1):
            ax = fig.add_axes((left + j * (size + gap / 3), bottom, size, tall))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_facecolor(T["card"])
            for side in ax.spines.values():
                side.set_color(T["border"])
            peak = np.abs(patches[i, k]).max()  # every patch on its own scale
            image = ax.imshow(patches[i, k], cmap="inferno", vmin=-peak, vmax=peak, origin="lower",
                              interpolation="nearest", visible=False)
            row.append(image)
            if i == rows - 1 and j % 4 == 0 or i == rows - 1 and j == len(patch_ks) - 1:
                fig.text(left + j * (size + gap / 3) + size / 2, bottom - 0.012, f"k = {k + 1}", fontsize=10.5,
                         ha="center", va="top", color=T["sub"])
        cells.append(row)

    # the training set, the sequences of part (b) sorted into the two classes, shown once k has gone through
    stack_ks = [patch_ks[j] - 1 for j in np.linspace(0, len(patch_ks) - 1, 4).round().astype(int)]
    set_title = fig.text(0.52, 0.325, "training set, each sample is a patch sequence and its S/N curve", fontsize=12,
                         fontweight="bold", ha="center", va="bottom", color=T["title"])
    classes = [("C+", "label 1", adi.RED, [0], "+ many more fake planets", 0.40),
               ("C\u2212", "label 0", T["mark"], [1, 2], "+ many more noise pixels", 0.56)]
    shown_set = [[set_title]]
    base, step, spark = 0.215, 0.075, 0.034  # bottom of the stacks, from one sample to the next, width of a curve
    low, high = curves.min(), curves.max()
    for tag, lab, colour, members, more, x0 in classes:
        group = [fig.text(x0 - 0.006, base + 0.055, tag, fontsize=14, fontweight="bold", ha="right", va="center",
                          color=colour),
                 fig.text(x0 - 0.006, base + 0.02, lab, fontsize=10.5, ha="right", va="center", color=T["sub"])]
        for m, i in enumerate(members):
            for d, k in enumerate(stack_ks):  # a stack of patches, the first value of k in front
                ax = fig.add_axes((x0 + m * step + (3 - d) * 0.004, base + (3 - d) * 0.008, size, tall),
                                  zorder=10 - d)
                ax.set_xticks([])
                ax.set_yticks([])
                for side in ax.spines.values():
                    side.set_color(colour)
                    side.set_linewidth(1.2)
                peak = np.abs(patches[i, k]).max()
                ax.imshow(patches[i, k], cmap="inferno", vmin=-peak, vmax=peak, origin="lower",
                          interpolation="nearest")
                group.append(ax)
            curve = fig.add_axes((x0 + m * step + size + 0.016, base + 0.004, spark, tall + 0.02))
            curve.plot(ks, curves[i], color=colour, lw=1.4)
            curve.set_ylim(low - 0.3, high + 0.3)
            curve.set_xticks([])
            curve.set_yticks([])
            curve.set_facecolor(T["card"])
            for name, side in curve.spines.items():
                side.set_visible(name in ("left", "bottom"))
                side.set_color(T["line"])
            group.append(curve)
        width_group = len(members) * step - 0.008
        group.append(fig.text(x0 + width_group / 2, base - 0.02, more, fontsize=10.5, ha="center", va="top",
                              color=T["sub"]))
        shown_set.append(group)

    plot = fig.add_axes((0.765, 0.27, 0.205, 0.41))
    plot.set_facecolor(T["card"])
    plot.set_xlim(0.5, K_MAX + 0.5)
    plot.set_ylim(min(0.0, curves.min() * 1.3), curves.max() * 1.12)
    plot.axhline(0, color=T["dash"], lw=0.8, ls="--", zorder=0)
    plot.set_xticks([1, 10, 20, 30])
    plot.set_xlabel("k", color=T["sub"], fontsize=12)
    plot.set_ylabel("S/N", color=T["sub"], fontsize=12)
    plot.tick_params(colors=T["sub"], labelsize=10.5)
    for name, side in plot.spines.items():
        side.set_visible(name in ("left", "bottom"))
        side.set_color(T["line"])
    lines, dots = [], []
    for i, colour in enumerate(colours):
        lines.append(plot.plot([], [], color=colour, lw=2.6 if i == 0 else 1.8, ls="-" if i < 2 else "--")[0])
        dots.append(plot.plot([], [], "o", color=colour, ms=8, mec=T["card"], mew=2)[0])
    plot.legend(lines, names, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=10.5,
                labelcolor=T["text"], handlelength=1.8, columnspacing=1.0)

    def picture(k, classes_shown=0):
        for g, group in enumerate(shown_set):
            for item in group:
                item.set_visible(classes_shown > 0 and g <= classes_shown)
        shown.set_data(finals[k - 1][cut, cut])
        scale = np.percentile(np.abs(finals[k - 1][cut, cut][outside]), 99.8)  # the scale of every frame
        shown.set_clim(-scale, scale)
        label.set_text(f"k = {k}")
        for i in range(rows):
            for j, patch_k in enumerate(patch_ks):
                cells[i][j].set_visible(patch_k <= k)
            lines[i].set_data(ks[:k], curves[i, :k])
            dots[i].set_data(ks[k - 1:k], curves[i, k - 1:k])
        fig.canvas.draw()
        return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])

    pictures = [picture(k) for k in range(1, K_MAX + 1)] + [picture(K_MAX, 1), picture(K_MAX, 2)]
    durations = [FIRST_MS] + [STEP_MS] * (K_MAX - 2) + [2000, 1800, HOLD_MS]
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
    main(Path(__file__).parent / "figures" / f"training_set{dark}.gif")

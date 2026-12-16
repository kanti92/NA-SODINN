"""Figures 1 and 2 of the README: one exposure of an ADI observation, and its processing from the cube as recorded
to the post-processed frame.

A small simulation, meant as an illustration, of a sequence of 40 exposures at one wavelength. The
speckle field comes from static aberrations of the optics, plus a small part that changes from one exposure to
the next, behind a perfect coronagraph, and a faint planet rotates around the star with the sky. The frames are
drawn as sheets seen at an angle and stacked in time, as in ``make_adi_sdi_figure.py``. There are two figures,
on cards as in the README figures of SpeckleNet. The first, 1 Data, is a short animation (GIF) in which a large telescope
points at a star and one image comes out, with the star, the speckle noise and the planet pointed at. The second, 2 Angular differential imaging,
is an animation (GIF) in six parts, labelled (a) to (f) in the headings so that the text of the README can refer to them.

1. The cube as recorded builds up, four of its 40 frames. Three speckles are followed with a square, they do not
   move, and the planet lies at a different place in each frame.
2. The model of the speckles is built by principal component analysis (PCA). The first K_PCA principal
   components of the 40 frames capture what the frames share, the speckles, and every frame is projected on them.
   The planet moves from one frame to the next, so little of it is in the model.
3. The model is subtracted from every frame, which gives the cube of residuals.
4. Every residual frame is rotated back by the angle the sky has turned since the first exposure. The planet
   lines up through the cube.
5. The frames of that cube come together into the post-processed frame, the mean of the 40 frames, shown flat.
6. The post-processed frame is turned into a map of signal-to-noise ratio. The image is smoothed over one resolution
   element and every pixel is compared with the pixels at the same distance from the star, their median taken
   away and the result divided by their spread.

The same animation as in SpeckleNet-core, drawn for the light and the dark themes of GitHub.

    python docs/make_adi_animation.py --theme dark
"""

__author__ = 'Carles Cantero'

import argparse

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter, shift  # noqa: E402

N, NPUP = 256, 64  # array and pupil diameter in pixels, so one resolution element is N / NPUP = 4 pixels
N_FRAMES, ROTATION = 40, 90.0  # exposures and total rotation of the sky (degrees)
STATIC_RMS, CHANGING_RMS = 0.35, 0.10  # phase aberrations in radians, fixed and changing between exposures
RADIUS, START_ANGLE, PLANET = 50.0, 195.0, 2.8e-5  # planet: separation (pixels), first angle, brightness
HALF = 80  # half width of the images in pixels
SHEAR, SQUASH, GAP = 0.42, 0.6, 122.0  # how an image is laid down in the drawing, and the step between two images
SHOWN = (0, 13, 26, 39)  # the frames of the cube that are drawn
TURN_STEPS, MERGE_STEPS, FADE_STEPS = 12, 10, 6  # pictures of the rotation, of the merging and of a fade
SLOW_MS, PAUSE_MS, HOLD_MS = 190, 1800, 4000  # duration of the pictures of the animation
RED, TRACK = "#d1495b", "#7fe3ff"
K_PCA = 5  # principal components of the model of the speckles
BIG = 1.5  # the final image and its map are drawn larger than the frames of the cubes
THEMES = {  # light for the light theme of GitHub, dark for its dark theme (background #0d1117)
    "light": dict(bg="white", title="black", text="0.15", line="0.2", off="0.75", dim="0.8", dash="0.78", sub="#59636e", mark="#0b7fa6",
                  card="#f6f8fa", border="#d0d7de", accent="#1f6feb", arrow="#1f6feb", ray="#c99a06"),
    "dark": dict(bg="#0d1117", title="#e6edf3", text="#e6edf3", line="#8b949e", off="#484f58", dim="#484f58",
                 dash="#484f58", sub="#8b949e", mark=TRACK,
                 card="#161b22", border="#30363d", accent="#1f6feb", arrow="#e6edf3", ray="#fcffa4"),
}
T = dict(THEMES["light"])


def screen(rng, slope):
    """Random phase screen with a power-law spectrum, unit rms."""
    k = np.fft.fftfreq(N)
    k = np.hypot(*np.meshgrid(k, k))
    k[0, 0] = 1.0
    noise = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    phase = np.real(np.fft.fft2(noise * k ** (-slope / 2)))
    return phase / phase.std()


def image(field):
    return np.abs(np.fft.fftshift(np.fft.fft2(field))) ** 2


def planet_position(angle):
    """(x, y) offset from the star for a sky angle in degrees, counted from the top towards the left."""
    return -RADIUS * np.sin(np.radians(angle)), RADIUS * np.cos(np.radians(angle))


def rotate_back(img, angle):
    """The image turned about the star so that a point at sky angle ``angle`` more than the first comes back to it."""
    y, x = np.mgrid[:N, :N] - N / 2
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    return map_coordinates(img, [x * s + y * c + N / 2, x * c - y * s + N / 2], order=1)


def bright_speckles(img, directions=(75.0, 160.0, 232.0), width=22.0):
    """(x, y) offsets from the star of the brightest speckle around each direction (degrees from the x axis)."""
    peaks = (img == maximum_filter(img, size=9)).nonzero()
    found = []
    for direction in directions:
        best = None
        for iy, ix in zip(*peaks):
            px, py = ix - N / 2, iy - N / 2
            off = abs((np.degrees(np.arctan2(py, px)) - direction + 180) % 360 - 180)
            if 26 < np.hypot(px, py) < 42 and off < width and (best is None or img[iy, ix] > img[best]):
                best = (iy, ix)
        found.append(np.array([best[1] - N / 2, best[0] - N / 2]))
    return found


def snr_map(img):
    """Signal-to-noise ratio of every pixel against the pixels at the same distance from the star."""
    smooth = gaussian_filter(img, N / NPUP / 2.355)
    y, x = np.mgrid[: img.shape[0], : img.shape[1]] - img.shape[0] / 2 + 0.5
    ring = np.hypot(x, y).astype(int)
    out = np.zeros_like(smooth)
    for r in np.unique(ring):
        here = ring == r
        centre = np.median(smooth[here])
        spread = 1.4826 * np.median(np.abs(smooth[here] - centre))
        out[here] = (smooth[here] - centre) / spread if spread > 0 else 0.0
    return out


def observe():
    """The simulated sequence, its residuals, the orientation of the sky in every exposure and the PCA model of
    every frame."""
    rng = np.random.default_rng(11)
    y, x = np.mgrid[:N, :N] - N / 2 + 0.5
    pupil = ((np.hypot(x, y) <= NPUP / 2) & (np.hypot(x, y) >= NPUP * 0.07)).astype(float)
    inside = pupil > 0
    star = image(pupil)
    peak = star.max()
    star /= peak
    static = STATIC_RMS * screen(rng, 1.3)
    angles = START_ANGLE + np.linspace(0, ROTATION, N_FRAMES)
    frames = []
    for angle in angles:
        wave = pupil * np.exp(1j * (static + CHANGING_RMS * screen(rng, 1.3)))
        speckles = image(wave - wave[inside].mean() * pupil) / peak  # perfect coronagraph
        dx, dy = planet_position(angle)
        frames.append(speckles + PLANET * shift(star, (dy, dx), order=1))
    frames = np.array(frames)
    flat = frames.reshape(N_FRAMES, -1)
    mean = flat.mean(axis=0)
    components = np.linalg.svd(flat - mean, full_matrices=False)[2][:K_PCA]
    models = (mean + (flat - mean) @ components.T @ components).reshape(frames.shape)  # every frame on the components
    return frames, frames - models, angles, models


def main(out, data_out):
    frames, residuals, angles, models = observe()
    turned = angles - angles[0]  # how far the sky has rotated in every exposure
    cut = slice(N // 2 - HALF, N // 2 + HALF)
    back = np.array([rotate_back(r, t) for r, t in zip(residuals, turned)])
    final = back.mean(axis=0)[cut, cut]
    snr = snr_map(final)
    radius = np.hypot(*np.mgrid[-HALF:HALF, -HALF:HALF] + 0.5)
    snr[radius < 12] = 0.0  # nothing is measured under the mask and right next to it
    faint = np.percentile(np.abs(final[radius > 9]), 99.8)  # the final image is much fainter than one residual
    bright = np.percentile(frames[0][cut, cut], 99.7)
    scale = np.percentile(np.abs(residuals[SHOWN[1]][cut, cut]), 99.7)
    tracked = bright_speckles(models.mean(axis=0))
    places = [np.array(planet_position(angles[k])) for k in SHOWN]  # the planet in the frames that are drawn
    levels = np.arange(len(SHOWN))
    model_x, centre_x, rot_x, right_x, snr_x = 335.0, 690.0, 1050.0, 1440.0, 1765.0  # every column of the figure
    top_y = levels[-1] * GAP
    middle = top_y / 2

    # two figures of the same scale, 1 Data (still) and 2 Angular differential imaging (animated), each on a card
    margin, inch = 0.1, 15.6 / 1870  # inches, and inches per unit of the drawing
    xlim, low_ylim, top_ylim = (-275, snr_x + BIG * HALF + 50), (-150, top_y + 232), (-25, 445)
    width = inch * (xlim[1] - xlim[0])
    figures = []
    for lim in (low_ylim, top_ylim):
        h = inch * (lim[1] - lim[0])
        f = plt.figure(figsize=(width, h), facecolor=T["bg"])
        axis = f.add_axes((0, 0, 1, 1))
        axis.set_aspect("equal")
        axis.axis("off")
        axis.set_xlim(*xlim)
        axis.set_ylim(*lim)
        f.patches.append(FancyBboxPatch((margin, margin), width - 2 * margin, h - 2 * margin,
                                        boxstyle="round,pad=0,rounding_size=0.12", transform=f.dpi_scale_trans,
                                        fc=T["card"], ec=T["border"], lw=1.2, zorder=-1))
        figures.append((f, axis))
    (fig, ax), (data_fig, top) = figures

    def card_title(axis, y, number, text):
        axis.add_patch(plt.Circle((-215, y), 19, color=T["accent"], zorder=400))
        axis.text(-215, y, number, fontsize=17, fontweight="bold", ha="center", va="center", color="white", zorder=401)
        axis.text(-180, y, text, fontsize=21, fontweight="bold", ha="left", va="center", color=T["title"])

    def project(u, v, level, x0):
        """Drawing coordinates of the point (u, v) of the image lying at ``level`` in the stack standing at x0."""
        u, v, level = np.broadcast_arrays(u, v, level)
        return x0 + u + SHEAR * v, level * GAP + SQUASH * v

    def lay(img, level, x0, angle=0.0, planet=None, order=0, flat=0.0, alpha=1.0, size=1.0, squares=(), axis=None,
            **colours):
        """Draw one image of a stack, turned by ``angle`` in its own plane, with a circle at ``planet`` and squares
        at ``squares``. ``flat`` goes from 0, the image lying in the stack, to 1, the image seen from the front,
        and ``size`` enlarges it. ``axis`` is the row, the lower one by default."""
        on = axis or ax
        shear, squash = SHEAR * (1 - flat), SQUASH + (1 - SQUASH) * flat
        sheet = (Affine2D().rotate_deg(-angle).scale(size) + Affine2D.from_values(1, 0, shear, squash, x0, level * GAP)
                 + on.transData)
        z = 10 * order
        look = dict(cmap="inferno", vmin=-scale, vmax=scale) | colours
        on.imshow(img, origin="lower", extent=[-HALF, HALF, -HALF, HALF], transform=sheet, zorder=z, alpha=alpha, **look)
        on.add_patch(plt.Rectangle((-HALF, -HALF), 2 * HALF, 2 * HALF, fill=False, ec=T["line"], lw=1.0, transform=sheet,
                                   zorder=z + 1, alpha=alpha))
        on.add_patch(plt.Circle((0, 0), 7, color="#3a3a3a", transform=sheet, zorder=z + 1, alpha=alpha))
        if planet is not None:
            on.add_patch(plt.Circle(planet, 9, fill=False, ec="white", lw=1.6, transform=sheet, zorder=z + 1, alpha=alpha))
        for at in squares:
            on.add_patch(plt.Rectangle(at - 6, 12, 12, fill=False, ec=TRACK, lw=1.4, transform=sheet, zorder=z + 1))

    def placeholder(level, x0, flat=False):
        u, v = np.array([-1, 1, 1, -1, -1]) * HALF, np.array([-1, -1, 1, 1, -1]) * HALF
        corners = (x0 + BIG * u, level * GAP + BIG * v) if flat else project(u, v, level, x0)
        ax.plot(*corners, color=T["dash"], lw=1.1, ls=(0, (4, 3)))

    def heading(x, text, on=True):
        ax.text(x, top_y + 98, text, fontsize=14, fontweight="bold", ha="center", va="bottom", color=T["title"] if on else T["off"])

    def state(x, text):
        ax.text(x, -SQUASH * HALF - 22, text, fontsize=12, ha="center", va="top", color=T["text"], linespacing=1.25)

    def sign(x, text, on):
        ax.text(x, middle, text, fontsize=34, ha="center", va="center", color=T["text"] if on else T["dim"])

    def between(x, text, on):
        colour = T["text"] if on else T["dim"]
        ax.add_patch(FancyArrowPatch((x - 32, middle), (x + 32, middle), arrowstyle="-|>", mutation_scale=22, lw=2.2,
                                     color=colour))
        ax.text(x, middle + 14, text, fontsize=12.5, ha="center", va="bottom", color=colour, linespacing=1.2)

    def colourbar(x, cmap, low, high, ticks, label, alpha=1.0):
        """A horizontal colour bar under the flat image standing at x, with its ticks, its label and a note."""
        left, width, y = x - BIG * HALF, 2 * BIG * HALF, middle - BIG * HALF - 20
        ax.imshow(np.linspace(0, 1, 256)[None], cmap=cmap, extent=[left, left + width, y, y + 10], alpha=alpha, zorder=5)
        ax.add_patch(plt.Rectangle((left, y), width, 10, fill=False, ec=T["line"], lw=0.8, alpha=alpha, zorder=6))
        for value, text in ticks:
            at = left + width * (value - low) / (high - low)
            ax.plot([at, at], [y - 4, y], color=T["line"], lw=0.8, alpha=alpha)
            ax.text(at, y - 6, text, fontsize=10.5, ha="center", va="top", color=T["text"], alpha=alpha)
        ax.text(x, y - 27, label, fontsize=12, ha="center", va="top", color=T["text"], alpha=alpha)

    def through(points, x0, colour="white"):
        """A dotted line that joins the same object through a cube, ``points`` being its place in every frame."""
        points = np.array(points)
        fine = np.linspace(0, len(points) - 1, 100)
        ax.plot(*project(np.interp(fine, levels[: len(points)], points[:, 0]),
                         np.interp(fine, levels[: len(points)], points[:, 1]), fine, x0),
                color=colour, lw=1.1, ls=":", zorder=200)

    def planet_path(sheets, x0, step=0.0):
        """The dotted line of the planet through a cube whose frames are rotated back by the fraction ``step``."""
        fine = np.linspace(0, sheets - 1, 100)
        sky = np.interp(fine, levels, angles[list(SHOWN)] - turned[list(SHOWN)] * step)
        ax.plot(*project(*planet_position(sky), fine, x0), color="white", lw=1.1, ls=":", zorder=200)

    def picture(part, sheets=len(SHOWN), step=0.0, merge=1.0, fade=1.0):
        """One picture of part 1 to 6. ``sheets`` frames are laid in the first cube. The residual frames are rotated
        back by the fraction ``step`` of their angles, they are a fraction ``merge`` of the way to the final image,
        and the image of the part, model, residuals, final image or map, is faded in by ``fade``."""
        for artist in ax.images + ax.patches + ax.lines + ax.texts:
            artist.remove()
        card_title(ax, top_y + 183, "2", "Angular differential imaging (ADI)")
        # the cube as recorded
        heading(0, "(a) ADI cube")
        for level, k in list(zip(levels, SHOWN))[:sheets]:
            lay(np.sqrt(np.clip(frames[k][cut, cut], 0, None)), level, 0, planet=places[level], order=level,
                squares=tracked, cmap="inferno", vmin=0, vmax=bright**0.5)
            ax.text(*project(-HALF - 8, -HALF, level, 0), f"Exposure {k + 1}", ha="right", va="bottom", fontsize=11.5,
                    color=T["text"])
        if sheets > 1:
            planet_path(sheets, 0)
            for s in tracked:
                through([s] * sheets, 0, TRACK)
        state(0, "the speckles (squares) stay in place,\nthe planet (circle) moves")
        # the model of the speckles, every frame projected on the principal components
        out = part > 2 or (part == 2 and fade == 1)  # the model is fully there
        heading(model_x, "(b) PCA speckle model", part > 2 or (part == 2 and fade > 0))
        if part == 2:
            between(model_x / 2, "model", True)
        else:
            sign(model_x / 2, "\N{MINUS SIGN}", part >= 3)
        for level, k in zip(levels, SHOWN):
            if part < 2:
                placeholder(level, model_x)
                continue
            lay(np.sqrt(np.clip(models[k][cut, cut], 0, None)), level, model_x, order=level, squares=tracked if out else (), cmap="inferno",
                vmin=0, vmax=bright**0.5, alpha=fade if part == 2 else 1.0)
        if out:
            for s in tracked:
                through([s] * len(SHOWN), model_x, TRACK)
            state(model_x, f"each frame on the first {K_PCA}\nprincipal components")
        # the cube of residuals, as subtracted
        heading(centre_x, "(c) Residuals", part >= 3)
        sign((model_x + centre_x) / 2 + 5, "=", part >= 3)
        for level, k in zip(levels, SHOWN):
            if part < 3:
                placeholder(level, centre_x)
                continue
            lay(residuals[k][cut, cut], level, centre_x, planet=places[level], order=level, alpha=fade if part == 3 else 1.0)
        if part >= 3:
            planet_path(len(SHOWN), centre_x)
            state(centre_x, "most of the speckles are gone, the\nplanet is still lost in what remains")
        # the same residuals, rotated back
        heading(rot_x, "(d) Rotated residuals", part >= 4)
        between((centre_x + rot_x) / 2 + 5, "rotate", part >= 4)
        for level, k in zip(levels, SHOWN):
            if part < 4:
                placeholder(level, rot_x)
                continue
            lay(residuals[k][cut, cut], level, rot_x, turned[k] * step, planet=places[level], order=level)
            ax.text(*project(HALF + 62, -HALF, level, rot_x), f"{turned[k] * step:.0f}\N{DEGREE SIGN}", ha="right",
                    va="bottom", fontsize=12, color=RED, fontweight="bold")
        if part >= 4:
            planet_path(len(SHOWN), rot_x, step)
            state(rot_x, "every frame rotated back,\nthe planet lines up (circles)")
        # the mean of the rotated frames, seen from the front
        mid = levels.mean()
        heading(right_x, "(e) Post-processed frame", part >= 5)
        between((rot_x + right_x) / 2 + 22, "average", part >= 5 and merge == 1)
        if part == 5 and merge < 1:  # the frames of the cube leave it and come together
            ease = merge * merge * (3 - 2 * merge)
            for level, k in zip(levels, SHOWN):
                lay(back[k][cut, cut], level + (mid - level) * ease, rot_x + (right_x - rot_x) * ease, flat=ease,
                    order=20 + level, size=1 + (BIG - 1) * ease)
        elif part >= 5:
            if fade < 1 and part == 5:  # the frames have met, their mean takes over
                lay(back[SHOWN[-1]][cut, cut], mid, right_x, flat=1.0, order=20, size=BIG)
            lay(final, mid, right_x, planet=places[0], flat=1.0, order=21, size=BIG, alpha=fade if part == 5 else 1.0,
                vmin=-faint, vmax=faint)
            colourbar(right_x, "inferno", -faint, faint, [(-faint, f"\N{MINUS SIGN}{faint * 1e5:.1f}"), (0, "0"),
                                                          (faint, f"{faint * 1e5:.1f}")],
                      "Residual flux intensity\n(1e-5 of the star)", alpha=fade if part == 5 else 1.0)
        if part < 5 or merge < 1:
            placeholder(mid, right_x, flat=True)
        # its map of signal-to-noise ratio
        heading(snr_x, "(f) S/N map", part == 6)
        between((right_x + snr_x) / 2, "to S/N", part == 6)
        if part == 6:
            lay(final, mid, snr_x, flat=1.0, order=20, size=BIG, vmin=-faint, vmax=faint)
            lay(snr, mid, snr_x, planet=places[0], flat=1.0, order=21, size=BIG, alpha=fade, cmap="viridis",
                vmin=0, vmax=snr.max())
            colourbar(snr_x, "viridis", 0, snr.max(), [(v, f"{v:.0f}") for v in np.arange(0, snr.max(), 2)], "S/N", alpha=fade)
        else:
            placeholder(mid, snr_x, flat=True)
        fig.canvas.draw()
        return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())

    def telescope(x, y, star):
        """A large telescope on an alt-azimuth fork mount standing at (x, y), its open tube pointed at ``star``.
        Returns the two ends of its top ring, where the light of the star comes in."""
        line, fill = dict(color=T["sub"], lw=1.6, zorder=50), dict(fc=T["card"], ec=T["sub"], lw=1.6, zorder=47)
        top.plot([x - 150, x + 150], [y, y], **line)  # the ground
        top.add_patch(plt.Polygon([(x - 50, y), (x + 50, y), (x + 34, y + 55), (x - 34, y + 55)], **fill))  # the pier
        top.add_patch(plt.Rectangle((x - 60, y + 55), 120, 12, **fill))  # the turntable
        pivot = np.array([x, y + 135.0])
        u = np.subtract(star, pivot) / np.hypot(*np.subtract(star, pivot))
        n = np.array([-u[1], u[0]])
        bottom, ring, half = pivot - 50 * u, pivot + 165 * u, 44.0
        for side in (-1, 1):  # the arms of the fork
            top.add_patch(plt.Polygon([(x + side * 50 - 7, y + 67), (x + side * 50 + 7, y + 67),
                                       (x + side * 50 + 5, y + 142), (x + side * 50 - 5, y + 142)], **fill))
        corners = [bottom - half * n, bottom + half * n, ring + half * n, ring - half * n]
        top.add_patch(plt.Polygon(corners, fc=T["card"], ec="none", zorder=48))  # the tube hides the fork behind it
        for side in (-1, 1):  # the rails of the tube and its truss
            top.plot(*zip(bottom + side * half * n, ring + side * half * n), **line)
        for t0, t1 in ((0.0, 0.33), (0.33, 0.66), (0.66, 1.0)):
            a0, a1 = bottom + (ring - bottom) * t0, bottom + (ring - bottom) * t1
            top.plot(*zip(a0 - half * n, a1 + half * n), color=T["sub"], lw=0.9, zorder=50)
            top.plot(*zip(a0 + half * n, a1 - half * n), color=T["sub"], lw=0.9, zorder=50)
        top.plot(*zip(bottom - (half + 6) * n, bottom + (half + 6) * n), color=T["title"], lw=4.5, zorder=51)  # mirror
        top.plot(*zip(ring - (half + 5) * n, ring + (half + 5) * n), color=T["sub"], lw=3.5, zorder=51)  # top ring
        top.add_patch(plt.Circle(pivot, 7, **fill))
        return ring - half * n, ring + half * n

    def data_picture(ray=0.0, beam=0.0, show=0.0, labels=0):
        """One picture of the first figure. The light of the star comes down to the telescope (``ray``, 0 to 1), goes
        on to the camera (``beam``), the image appears (``show``) and ``labels`` of its three pointers are written."""
        for artist in top.images + top.patches + top.lines + top.texts:
            artist.remove()
        card_title(top, 405, "1", "Data")
        top.text(-180, 368, "one image of a star taken through a coronagraph", fontsize=13.5, ha="left",
                 va="center", color=T["sub"])
        star, x0, y, size = np.array([500.0, 340.0]), 760.0, 170.0, 1.5
        ends = telescope(220.0, 20.0, star)
        top.plot(*star, marker="*", markersize=22, color="#fcffa4", mec="#f8a53a", zorder=60)
        for end in ends:  # the light of the star, down to the telescope
            top.plot(*zip(star, star + (end - star) * ray), color=T["ray"], lw=1.3, ls=(0, (4, 3)), zorder=55)
        if beam > 0:  # from the telescope to the camera
            start, stop = np.array([300.0, 70.0]), np.array([x0 - size * HALF - 14, y - 40])
            top.add_patch(FancyArrowPatch(start, start + (stop - start) * beam, arrowstyle="-|>", mutation_scale=18,
                                          lw=2.0, color=T["title"], zorder=60, connectionstyle="arc3,rad=0.2"))
            if beam == 1:
                top.text((start[0] + stop[0]) / 2 + 20, (start[1] + stop[1]) / 2 - 40, "coronagraph\nand camera",
                         fontsize=12, ha="center", va="top", color=T["sub"], linespacing=1.2)
        if show > 0:
            lay(np.sqrt(np.clip(frames[0][cut, cut], 0, None)), y / GAP, x0, planet=places[0] if labels else None,
                flat=1.0, size=size, order=1, squares=tracked if labels else (), axis=top, alpha=show,
                cmap="inferno", vmin=0, vmax=bright**0.5)
        else:
            top.plot(*(np.array([[-1, 1, 1, -1, -1], [-1, -1, 1, 1, -1]]) * size * HALF + [[x0], [y]]),
                     color=T["dash"], lw=1.1, ls=(0, (4, 3)))
        at = dict(star=(x0, y), speckle=(x0 + size * tracked[0][0], y + size * tracked[0][1]),
                  planet=(x0 + size * places[0][0], y + size * places[0][1]))
        tx = x0 + size * HALF + 140
        rows = [("speckle", y + 105, "Speckle noise (squares)", "starlight scattered by the optics,\nsame size and shape as a planet",
                 T["mark"]),
                ("star", y, "The star", "at the centre, behind the coronagraph", T["title"]),
                ("planet", y - 95, "A planet (circle)", "faint, hidden in the noise", T["title"])]
        for key, ty, title, note, colour in rows[:labels]:
            top.add_patch(FancyArrowPatch((tx - 12, ty), at[key], arrowstyle="-|>", mutation_scale=16, lw=1.6,
                                          color=T["arrow"], shrinkB=10, zorder=300, connectionstyle="arc3,rad=0.15"))
            top.text(tx, ty, title, fontsize=15, fontweight="bold", ha="left", va="center", color=colour)
            top.text(tx, ty - 18, note, fontsize=12.5, ha="left", va="top", color=T["sub"], linespacing=1.2)
        data_fig.canvas.draw()
        return Image.fromarray(np.asarray(data_fig.canvas.buffer_rgba())[..., :3].copy())

    # one palette for both animations: both colour maps in full, greys for the text, and the colours of the marks
    colours = [plt.get_cmap(name)(np.linspace(0, 1, 100))[:, :3] for name in ("inferno", "viridis")]
    colours += [np.repeat(np.linspace(0, 1, 38)[:, None], 3, axis=1), matplotlib.colors.to_rgba_array([RED, TRACK])[:, :3],
                np.array([[0.99, 0.99, 0.99], [0.83, 0.29, 0.36]]),
                matplotlib.colors.to_rgba_array([T[k] for k in ("bg", "title", "line", "off", "sub", "mark", "card",
                                                                     "border", "accent", "arrow", "dash", "ray")])[:, :3]]
    palette = Image.new("P", (1, 1))
    palette.putpalette((np.concatenate(colours) * 255).round().astype(np.uint8).ravel().tolist())

    def save(path, pictures, durations):
        """Write a GIF played once, every picture on the common palette."""
        pictures = [p.quantize(palette=palette, dither=Image.Dither.NONE) for p in pictures]
        pictures[0].save(path, save_all=True, append_images=pictures[1:], duration=durations, optimize=True)
        print(path, f"{len(pictures)} pictures, {sum(durations) / 1000:.0f} s, {path.stat().st_size / 1e6:.1f} MB")

    steps = [(data_picture(), 1200)]  # the telescope and the star
    steps += [(data_picture(ray=r), SLOW_MS) for r in np.linspace(0, 1, 8)[1:]]
    steps += [(data_picture(ray=1, beam=b), SLOW_MS) for b in np.linspace(0, 1, 7)[1:]]
    steps += [(data_picture(ray=1, beam=1, show=f), SLOW_MS) for f in np.linspace(0, 1, FADE_STEPS)[1:]]
    steps[-1] = (steps[-1][0], PAUSE_MS)
    steps += [(data_picture(ray=1, beam=1, show=1, labels=k), PAUSE_MS) for k in (1, 2, 3)]
    save(data_out, *zip(*steps))

    pictures, durations = [], []

    def show(duration, *args, **kwargs):
        pictures.append(picture(*args, **kwargs))
        durations.append(duration)

    for sheets in range(1, len(SHOWN) + 1):  # part 1, the cube as recorded builds up
        show(900, 1, sheets)
        durations[-1] = PAUSE_MS * 2
    for fade in np.linspace(0, 1, FADE_STEPS)[1:]:  # part 2, the model of the speckles is built
        show(SLOW_MS, 2, fade=fade)
    durations[-1] = PAUSE_MS * 2
    for fade in np.linspace(0, 1, FADE_STEPS)[1:]:  # part 3, the model is subtracted
        show(SLOW_MS, 3, fade=fade)
    durations[-1] = PAUSE_MS * 2
    for step in np.linspace(0, 1, TURN_STEPS)[1:]:  # part 4, every residual frame is rotated back
        show(SLOW_MS, 4, step=step)
    durations[-1] = PAUSE_MS * 1.5
    for merge in np.linspace(0, 1, MERGE_STEPS)[1:-1]:  # part 5, the frames come together
        show(SLOW_MS, 5, step=1.0, merge=merge)
    for fade in np.linspace(0, 1, FADE_STEPS):  # ... and their mean appears
        show(SLOW_MS, 5, step=1.0, fade=fade)
    durations[-1] = PAUSE_MS * 1.5
    for fade in np.linspace(0, 1, FADE_STEPS):  # part 6, the map of signal-to-noise ratio
        show(SLOW_MS, 6, step=1.0, fade=fade)
    durations[-1] = HOLD_MS

    save(out, pictures, durations)
    at = np.unravel_index(snr.argmax(), snr.shape)
    print(f"highest S/N {snr.max():.1f} at {at[1] - HALF, at[0] - HALF}, planet at {np.round(places[0])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--theme", default="light", choices=("light", "dark"))
    args = ap.parse_args()
    T.update(THEMES[args.theme])
    dark = "_dark" if args.theme == "dark" else ""
    main(Path(__file__).parent / "figures" / f"adi_steps{dark}.gif",
         Path(__file__).parent / "figures" / f"telescope_view{dark}.gif")

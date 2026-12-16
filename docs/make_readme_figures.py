"""
Animations of the README, made from one NA-SODINN run on a public sequence of the Exoplanet
Imaging Data Challenge (sph2, SPHERE/IRDIS, no companion injected by the challenge), cropped to
a small field, with three fake planets injected at known positions, for the light and the dark
themes of GitHub.

    --part regimes     Figure 1, the noise regimes (PCA-pmap and rejection rate per annulus).
    --part data        Figure 2, the training sets of all regimes built side by side, C+ and C- samples.
    --part training    The network, drawn as a CNN diagram, with one training sample through it, regime by regime,
                       from random weights to the best epoch.
    --part inference   Figure 4, every pixel scored by the model of its regime, pixel by pixel.
    --part thresholds  Figure 5, one F1 threshold per annulus and the detection map. For the
                       illustration, the threshold of one annulus is raised by hand (THR_OVERRIDE)
                       so that the bright false positive of this run is removed.

All parts read a cache written by the run (``--cache``, a torch file with the processed cube,
the planets, the PCA-pmap, the regimes, the training samples and history, the weights after
every epoch, the inference samples, the confidence map, the F1 curves and the thresholds).
The data part also computes one demo injection per regime, kept next to the cache.

    python docs/make_readme_figures.py --part regimes --cache cache_sph2.pt --theme dark
"""

__author__ = 'Carles Cantero'

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.patheffects as pe                               # noqa: E402
import matplotlib.pyplot as plt                                   # noqa: E402
from matplotlib.colors import to_rgb                              # noqa: E402
from matplotlib.patches import (Circle, Polygon, FancyArrowPatch, FancyBboxPatch, Patch,  # noqa: E402
                                Rectangle, Wedge)
from PIL import Image                                             # noqa: E402
from scipy.spatial import cKDTree                                 # noqa: E402
import vip_hci as vip                                             # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FIGURES = REPO / 'docs' / 'figures'
sys.path.insert(0, str(REPO))

PCS = np.arange(1, 17)                  # principal components of the patch sequences
SHOWN = (1, 3, 5, 7, 9, 11, 13, 16)     # components whose patch is drawn
SEED = 0
# Thresholds raised by hand for the illustration of Figure 5 (annulus in lambda/D: threshold), so
# that the false positives of this small demonstration run are removed (one bright, next to the
# planet at 3 lambda/D across the annuli at 4 and 5 lambda/D, scores 0.91 to 0.99, and one faint
# pixel at 2 lambda/D, score 0.086)
THR_OVERRIDE = {2: 0.09, 4: 0.99, 5: 0.92}

THEMES = {  # light for the light theme of GitHub, dark for its dark theme (background #0d1117)
    'light': dict(bg='#ffffff', card='#f6f8fa', border='#d0d7de', text='#1f2328', sub='#59636e',
                  inactive='#a8b0b8', accent='#3b4b63', accent_text='#3b4b63', pos='#0b7fa6',
                  neg='#e8743b', train='#8d96a3', cmap='viridis', spk='#d6336c', bck='#c99a06'),
    'dark': dict(bg='#0d1117', card='#161b22', border='#30363d', text='#e6edf3', sub='#8b949e',
                 inactive='#484f58', accent='#1f6feb', accent_text='#58a6ff', pos='#7fe3ff',
                 neg='#f0883e', train='#8b949e', cmap='viridis', spk='#ff7eb6', bck='#e3b341'),
}
P = dict(THEMES['light'])
DPI = 110


# ----------------------------------------------------------------------------- data
def load_cache(path):
    import torch
    return torch.load(path, map_location='cpu', weights_only=False)


def annulus_residuals(cube, angles, fwhm, sep, nproc=4):
    """Annular-PCA residual frames of the annulus at ``sep`` px, one per component of PCS."""
    from joblib import Parallel, delayed
    return np.array(Parallel(n_jobs=nproc)(
        delayed(vip.psfsub.pca_annulus)(cube, angles, int(k), annulus_width=3 * fwhm, r_guess=sep,
                                        imlib='opencv', interpolation='lanczos4') for k in PCS))


def sample(res, x, y, psize, fwhm):
    """Patch sequence (normalised per patch, for display) and S/N curve of a pixel."""
    half = psize // 2
    patches = np.array([r[y - half:y - half + psize, x - half:x - half + psize] for r in res])
    lo = patches.min(axis=(1, 2), keepdims=True)
    hi = patches.max(axis=(1, 2), keepdims=True)
    patches = (patches - lo) / np.where(hi > lo, hi - lo, 1)
    snr = np.array([vip.metrics.snr(r, (x, y), fwhm, exclude_negative_lobes=False) for r in res])
    return patches, snr


def residual(cache):
    """Annular-PCA residual image of the processed cube, k = 5."""
    return vip.psfsub.pca_annular(cache['cube'], cache['angles'], ncomp=5, fwhm=cache['fwhm'],
                                  verbose=False)


def is_speckle(cache, reg):
    spk = {a for r in cache['spk'] for a in r}
    return sum(a in spk for a in reg) * 2 > len(reg)


def span(reg):
    return '{}–{} λ/D'.format(reg[0], reg[-1]) if len(reg) > 1 else '{} λ/D'.format(reg[0])


# ----------------------------------------------------------------------------- drawing helpers
def new_fig(w, h):
    return plt.figure(figsize=(w, h), dpi=DPI, facecolor=P['bg'])


def card(fig, x0, y0, x1, y1):
    W, H = fig.get_size_inches()
    fig.add_artist(FancyBboxPatch((x0 / W, y0 / H), (x1 - x0) / W, (y1 - y0) / H,
                                  boxstyle='round,pad=0,rounding_size=0.012', transform=fig.transFigure,
                                  fc=P['card'], ec=P['border'], lw=1.0, zorder=-5))


def rbox(fig, x0, y0, x1, y1, ec, lw=1.6):
    W, H = fig.get_size_inches()
    fig.add_artist(FancyBboxPatch((x0 / W, y0 / H), (x1 - x0) / W, (y1 - y0) / H,
                                  boxstyle='round,pad=0,rounding_size=0.012', transform=fig.transFigure,
                                  fc=P['bg'], ec=ec, lw=lw))


def box(fig, x, y, w, h):
    W, H = fig.get_size_inches()
    ax = fig.add_axes((x / W, y / H, w / W, h / H))
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(P['border'])
    return ax


def text(fig, x, y, s, **kw):
    W, H = fig.get_size_inches()
    kw.setdefault('color', P['text'])
    kw.setdefault('fontsize', 12)
    fig.text(x / W, y / H, s, **kw)


def title(fig, x, y, bold, sub=None, ha='center'):
    text(fig, x, y, bold, ha=ha, va='bottom', fontsize=13, fontweight='bold')
    if sub:
        text(fig, x, y - 0.05, sub, ha=ha, va='top', fontsize=10.5, color=P['sub'])


def header(fig, s):
    W, H = fig.get_size_inches()
    text(fig, W / 2, H - 0.42, s, ha='center', va='center', fontsize=14, fontweight='bold',
         color=P['accent_text'])


def arrow(fig, x0, y0, x1, y1, colour=None, lw=1.4):
    W, H = fig.get_size_inches()
    fig.add_artist(FancyArrowPatch((x0 / W, y0 / H), (x1 / W, y1 / H), transform=fig.transFigure,
                                   arrowstyle='-|>', mutation_scale=13, color=colour or P['sub'], lw=lw))


def style_plot(ax):
    ax.set_facecolor('none')
    for k in ('top', 'right'):
        ax.spines[k].set_visible(False)
    for k in ('bottom', 'left'):
        ax.spines[k].set_color(P['border'])
    ax.tick_params(labelsize=9, colors=P['sub'])
    ax.xaxis.label.set_color(P['sub']), ax.yaxis.label.set_color(P['sub'])


def show_map(ax, img, cmap, lo=None, hi=None):
    ax.imshow(img, origin='lower', cmap=cmap, vmin=lo, vmax=hi, interpolation='nearest')


def shade(ax, c, a0, a1, fwhm, colour, alpha=0.25):
    """Filled ring covering the annuli a0 to a1 (lambda/D)."""
    r0, r1 = (a0 - 0.5) * fwhm, (a1 + 0.5) * fwhm
    ax.add_patch(Wedge(c, r1, 0, 360, width=r1 - r0, fc=colour, ec='none', alpha=alpha))


def bounds(ax, c, a0, a1, fwhm, colour='white', ls='--', lw=1.0):
    for r in ((a0 - 0.5) * fwhm, (a1 + 0.5) * fwhm):
        ax.add_patch(Circle(c, r, fill=False, ls=ls, lw=lw, ec=colour, alpha=0.9))


def regime_number(ax, c, reg, i, fwhm):
    r = (reg[0] + reg[-1]) / 2 * fwhm
    th = np.radians(-50)
    t = ax.text(c[0] + r * np.cos(th), c[1] + r * np.sin(th), str(i + 1), color='white', fontsize=11,
                fontweight='bold', ha='center', va='center')
    t.set_path_effects([pe.withStroke(linewidth=2.5, foreground='black')])


def regime_legend(a, loc, ncol=1):
    a.legend(ncol=ncol, handles=[Patch(color=P['spk'], label='speckle-dominated'),
                                 Patch(color=P['bck'], label='background-dominated')],
             fontsize=8.5, frameon=False, loc=loc, labelcolor=P['sub'], handlelength=1.0)


def to_image(fig):
    fig.canvas.draw()
    im = Image.frombuffer('RGBA', fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert('RGB')
    plt.close(fig)
    return im


def save_gif(frames, durations, out, loop=True):
    """One palette for all pictures (from the first, middle and last ones, plus the theme colours)."""
    sheet = Image.new('RGB', (frames[0].width, 3 * frames[0].height))
    for i, f in enumerate((frames[0], frames[len(frames) // 2], frames[-1])):
        sheet.paste(f, (0, i * f.height))
    keys = ('bg', 'card', 'border', 'text', 'sub', 'inactive', 'accent', 'accent_text', 'pos', 'neg',
            'spk', 'bck')
    n = 256 - 22 - len(keys)
    palette = sheet.quantize(colors=n, method=Image.Quantize.MEDIANCUT)
    greys = [int(v) for v in np.linspace(0, 255, 22) for _ in range(3)]
    theme = [int(255 * v) for k in keys for v in to_rgb(P[k])]
    colours = palette.getpalette()[:3 * n] + greys + theme
    tree = cKDTree(np.array(colours, dtype=float).reshape(-1, 3))
    q = []
    for f in frames:
        idx = tree.query(np.asarray(f).reshape(-1, 3).astype(float))[1].astype(np.uint8)
        im = Image.fromarray(idx.reshape(f.height, f.width), mode='P')
        im.putpalette(colours)
        q.append(im)
    q[0].save(out, save_all=True, append_images=q[1:], duration=durations, optimize=True,
              **({'loop': 0} if loop else {}))
    print(out, '{:.2f} MB'.format(Path(out).stat().st_size / 1e6), len(frames), 'pictures')


class Field:
    """Crop around the processed field (the annuli of the regimes) and the colour scale of the
    residual image inside it, shared by all pictures."""

    def __init__(self, cache, img):
        self.cache, self.fwhm = cache, cache['fwhm']
        flat = [a for r in cache['regimes'] for a in r]
        n = img.shape[0]
        c = n // 2
        half = int(np.ceil((max(flat) + 0.9) * self.fwhm))
        self.lo, self.hi = max(c - half, 0), min(c + half + 1, n)
        m = self.hi - self.lo
        self.c = (c - self.lo, c - self.lo)
        yy, xx = np.indices((m, m))
        rr = np.hypot(xx - self.c[0], yy - self.c[1])
        self.inside = (rr >= (min(flat) - 0.5) * self.fwhm) & (rr <= (max(flat) + 0.5) * self.fwhm)
        base = img[self.lo:self.hi, self.lo:self.hi]
        self.vmin, self.vmax = np.nanmin(base[self.inside]), np.nanmax(base[self.inside])

    def crop(self, img):
        return img[self.lo:self.hi, self.lo:self.hi]

    def draw(self, ax, img):
        ax.imshow(np.where(self.inside, self.crop(img), np.nan), origin='lower', cmap=P['cmap'],
                  vmin=self.vmin, vmax=self.vmax, interpolation='nearest')
        ax.set_facecolor(P['card'])
        ax.plot(*self.c, '+', color=P['sub'], ms=8, mew=1.2)

    def planets(self, ax, colour, lw=1.4):
        for x, y in self.cache['truth']:
            ax.add_patch(Circle((x - self.lo, y - self.lo), 1.4 * self.fwhm, fill=False, lw=lw, ec=colour))


# ----------------------------------------------------------------------------- Figure 1, regimes
def regimes_anim(cache_path, out):
    cache = load_cache(cache_path)
    fwhm, regs, minsep, alpha = cache['fwhm'], cache['regimes'], cache['minsep'], cache['alpha']
    last = max(a for r in regs for a in r)
    ncol = last - minsep + 1
    pmap, percent = cache['pmap'][:, :ncol], cache['percent'][:ncol]
    anns = np.arange(minsep, minsep + ncol)
    kind = ['speckle' if p >= 50 else 'background' for p in percent]
    img = residual(cache)
    fld = Field(cache, img)
    W, H = 12.0, 5.6
    side, ix, iy = 3.7, 0.5, 0.45

    def picture(n, grouped=False):
        fig = new_fig(W, H)
        card(fig, 0.15, 0.15, W - 0.15, H - 0.15)
        header(fig, '{} noise regimes'.format(len(regs)) if grouped else
               'annulus {} λ/D'.format(anns[n]) if n < ncol else 'all annuli tested')
        ax = box(fig, ix, iy, side, side)
        fld.draw(ax, img)
        if grouped:
            for i, r in enumerate(regs):
                shade(ax, fld.c, r[0], r[-1], fwhm, P['spk'] if is_speckle(cache, r) else P['bck'])
                bounds(ax, fld.c, r[0], r[-1], fwhm, ls='-', lw=1.1)
                regime_number(ax, fld.c, r, i, fwhm)
        else:
            for j in range(n):
                shade(ax, fld.c, anns[j], anns[j], fwhm, P['spk'] if kind[j] == 'speckle' else P['bck'])
            if n < ncol:
                bounds(ax, fld.c, anns[n], anns[n], fwhm)
        title(fig, ix + side / 2, iy + side + 0.38, '(a) Residual image',
              'PCA with k = 5 components, annuli {}–{} λ/D'.format(anns[0], last))
        # (b) PCA-pmap
        x0, y0, w, h = 5.25, 0.95, 3.0, 3.0
        a = fig.add_axes((x0 / W, y0 / H, w / W, h / H))
        shown = np.full(pmap.shape, np.nan)
        shown[:, :n] = pmap[:, :n]
        a.imshow(shown, origin='lower', cmap=P['cmap'], aspect='auto', interpolation='nearest',
                 vmin=np.nanmin(pmap), vmax=np.nanmax(pmap),
                 extent=(anns[0] - 0.5, anns[-1] + 0.5, PCS[0] - 0.5, PCS[-1] + 0.5))
        kk, jj = np.nonzero(pmap[:, :n] < alpha)
        a.scatter(anns[jj], PCS[kk], s=6, color='white', lw=0)
        style_plot(a)
        a.set_xticks(anns), a.set_yticks([1, 4, 8, 12, 16])
        a.set_xlabel('annulus (λ/D)', fontsize=10, labelpad=1), a.set_ylabel('k', fontsize=10, style='italic')
        title(fig, x0 + w / 2, iy + side + 0.38, '(b) PCA-pmap',
              'normality p-value per annulus and k, dots p < {}'.format(alpha))
        # (c) rejection rate
        x0, w = 9.05, 2.6
        a = fig.add_axes((x0 / W, y0 / H, w / W, h / H))
        style_plot(a)
        a.bar(anns[:n], percent[:n], width=0.75,
              color=[P['spk'] if k == 'speckle' else P['bck'] for k in kind[:n]])
        a.axhline(50, color=P['sub'], lw=1.0, ls='--')
        a.set_xlim(anns[0] - 0.6, anns[-1] + 0.6), a.set_ylim(0, 100)
        a.set_xticks(anns)
        a.set_xlabel('annulus (λ/D)', fontsize=10, labelpad=1), a.set_ylabel('k with p < α (%)', fontsize=10)
        regime_legend(a, 'upper right')
        title(fig, x0 + w / 2, iy + side + 0.38, '(c) Rejection rate', 'above 50 %, speckle-dominated')
        return to_image(fig)

    frames, durations = [], []
    for n in range(ncol + 1):
        frames.append(picture(n)), durations.append(1000 if n == 0 else 700)
    durations[-1] = 1500
    frames.append(picture(ncol, grouped=True)), durations.append(5000)
    save_gif(frames, durations, out)


# ----------------------------------------------------------------------------- Figure 2, data
NDEMO = 8   # samples of each class drawn per regime


def demo_samples(cache, path, nproc=4):
    """For every regime, NDEMO C+ samples (a fake planet injected at a random pixel of one of its
    annuli, away from the planets of the cube) and NDEMO C- samples (noise-only pixels of its
    annuli), built as in the generator. Also the planet signal of each injection in the residual
    image (k = 5), to draw it there."""
    if Path(path).exists():
        return dict(np.load(path))
    cube, angles, psfn, pxscale, fwhm = (cache[k] for k in ('cube', 'angles', 'psfn', 'pxscale', 'fwhm'))
    cy, cx = vip.var.frame_center(cube[0])
    psize = int(round(2 * fwhm))
    half = int(np.ceil(1.5 * fwhm))
    k5 = list(PCS).index(5)
    rng = np.random.default_rng(SEED)
    res0, f0 = {}, {}

    def noise(ann):
        if ann not in res0:
            res0[ann] = annulus_residuals(cube, angles, fwhm, ann * fwhm, nproc)
        return res0[ann]

    def flux_snr3(ann):
        """Faintest flux giving S/N >= 3 at k = 1 in the annulus, the lower end of the S/N range."""
        if ann not in f0:
            sep = ann * fwhm
            r = noise(ann)[0]
            for f in np.std(r[r != 0]) * np.geomspace(1, 1000, 31):
                inj = vip.fm.cube_inject_companions(cube, psfn, angles, flevel=f, plsc=pxscale,
                                                    rad_dists=[sep], theta=0, verbose=False)
                test = vip.psfsub.pca_annulus(inj, angles, 1, annulus_width=3 * fwhm, r_guess=sep)
                if vip.metrics.snr(test, (cx + sep, cy), fwhm, exclude_negative_lobes=False) >= 3:
                    break
            f0[ann] = f
        return f0[ann]

    def free_position(reg, taken):
        """A random annulus of the regime and a random pixel of it, away from the planets of the
        cube and, for the drawing, from the samples already taken."""
        planets = [tuple(t) for t in cache['truth']]
        for ann in rng.permutation(reg):
            sep = ann * fwhm
            for _ in range(300):
                th = rng.uniform(0, 360)
                x, y = cx + sep * np.cos(np.radians(th)), cy + sep * np.sin(np.radians(th))
                if (all(np.hypot(x - a, y - b) >= 2.2 * fwhm for a, b in planets)
                        and all(np.hypot(x - a, y - b) >= 1.5 * fwhm for a, b in taken)):
                    return int(ann), th, int(round(x)), int(round(y))
        raise RuntimeError('no free position in regime {}'.format(reg))

    d = dict(psize=psize, half=half)
    for i, reg in enumerate(cache['regimes']):
        taken = []
        out = {k: [] for k in ('cp', 'scp', 'cm', 'scm', 'pos', 'neg', 'ap', 'an', 'win', 'snr')}
        for j in range(NDEMO):
            ann, th, xp, yp = free_position(reg, taken)
            taken.append((xp, yp))
            u = rng.uniform(1, 2)
            flux = flux_snr3(ann) * u      # random flux in the range giving S/N 3 to 6 at k = 1
            inj = vip.fm.cube_inject_companions(cube, psfn, angles, flevel=flux, plsc=pxscale,
                                                rad_dists=[ann * fwhm], theta=th, verbose=False)
            res = annulus_residuals(inj, angles, fwhm, ann * fwhm, nproc)
            cp, scp = sample(res, xp, yp, psize, fwhm)
            delta = np.pad(res[k5] - noise(ann)[k5], half)
            out['win'].append(delta[yp:yp + 2 * half + 1, xp:xp + 2 * half + 1])
            ann_n, _, xn, yn = free_position(reg, taken)
            taken.append((xn, yn))
            cm, scm = sample(noise(ann_n), xn, yn, psize, fwhm)
            for k, v in dict(cp=cp, scp=scp, cm=cm, scm=scm, pos=(xp, yp), neg=(xn, yn), ap=ann,
                             an=ann_n, snr=3 * u).items():
                out[k].append(v)
            print('regime', i + 1, 'sample', j + 1, 'C+ at', ann, 'C- at', ann_n)
        d.update({k + str(i): np.array(v) for k, v in out.items()})
    np.savez(path, **d)
    return d


def data_anim(cache_path, out):
    cache = load_cache(cache_path)
    d = demo_samples(cache, str(Path(cache_path).with_suffix('')) + '_demo3.npz')
    fwhm, psize, half, regs = cache['fwhm'], int(d['psize']), int(d['half']), cache['regimes']
    nreg = len(regs)
    img = residual(cache)
    fld = Field(cache, img)
    W, H = 12.0, 6.7
    cw = (W - 0.3) / nreg                  # width of the column of a regime
    side, iy = 2.6, 2.45                   # residual image
    pw, gap = 0.29, 0.035                  # patches of the current sample
    yy, xx = np.indices(img.shape)

    def image_with(i, j):
        """Residual image with the fake planet of sample j of regime i only, since every injection
        is made in the clean cube (None, the clean image)."""
        im = img.copy()
        if j is not None:
            x, y = d['pos{}'.format(i)][j]
            disc = np.hypot(xx - x, yy - y) <= half
            win = np.zeros((im.shape[0] + 2 * half, im.shape[1] + 2 * half))
            win[y:y + 2 * half + 1, x:x + 2 * half + 1] = d['win{}'.format(i)][j]
            win = win[half:-half, half:-half]
            im[disc] += win[disc]
        return im

    def sequence(fig, x0, y, name, sub, patches, snr, cc, on):
        text(fig, x0, y + pw + 0.42, name, ha='left', va='bottom', fontsize=10.5, fontweight='bold',
             color=P['text'] if on else P['inactive'])
        if on:
            text(fig, x0, y + pw + 0.38, sub, ha='left', va='top', fontsize=9, color=P['sub'])
        for j, k in enumerate(SHOWN):
            a = box(fig, x0 + j * (pw + gap), y, pw, pw)
            if on:
                a.imshow(patches[list(PCS).index(k)], origin='lower', cmap=P['cmap'], interpolation='nearest')
                for sp in a.spines.values():
                    sp.set_color(cc), sp.set_linewidth(1.3)
            else:
                a.set_facecolor(P['card'])
        a = fig.add_axes((x0 / W, (y - 0.68) / H, 8 * (pw + gap) / W, 0.5 / H))
        style_plot(a)
        a.set_xlim(0.3, 16.7), a.set_xticks([1, 8, 16]), a.tick_params(labelsize=8, pad=1)
        a.set_yticks([])
        a.set_ylabel('S/N', fontsize=8.5, labelpad=2)
        if on:
            a.plot(PCS, snr, color=cc, lw=1.5)
            a.set_ylim(min(snr.min(), 0) - 0.1 * np.ptp(snr), max(snr.max(), 0) + 0.1 * np.ptp(snr))
            a.axhline(0, color=P['border'], lw=0.7)

    def picture(n, stage):
        """n samples of each class collected; stage 0 the C+ of sample n just made, stage 1 its C-,
        stage 2 the full training sets."""
        fig = new_fig(W, H)
        card(fig, 0.15, 0.15, W - 0.15, H - 0.15)
        header(fig, 'training sets, C+ sample {}, a fake planet is injected'.format(n) if stage == 0 else
               'training sets, C− sample {}, a noise-only pixel'.format(n) if stage == 1 else
               'one training set per regime, then one model per regime')
        for i, r in enumerate(regs):
            x0 = 0.3 + i * cw
            col = P['spk'] if is_speckle(cache, r) else P['bck']
            smp = cache['per_regime'][i]['samples']
            ntot = int(smp['n_train'][0] + smp['n_valid'][0])
            if i:
                fig.add_artist(plt.Line2D([x0 / W, x0 / W], [0.4 / H, (H - 0.85) / H], color=P['border'], lw=1.0))
            fig.add_artist(Rectangle(((x0 + 0.15) / W, (H - 1.12) / H), 0.16 / W, 0.16 / H, fc=col, ec='none',
                                     transform=fig.transFigure))
            title(fig, x0 + 0.42, H - 1.15, 'Regime {}, annuli {}'.format(i + 1, span(r)),
                  '{}-dominated'.format('speckle' if is_speckle(cache, r) else 'background'), ha='left')
            # residual image with the samples taken so far
            npl = n if stage < 2 else NDEMO
            nneg = (n if stage >= 1 else n - 1) if stage < 2 else NDEMO
            ax = box(fig, x0 + 0.15, iy, side, side)
            fld.draw(ax, image_with(i, n - 1 if stage < 2 else None))
            shade(ax, fld.c, r[0], r[-1], fwhm, col, alpha=0.15)
            bounds(ax, fld.c, r[0], r[-1], fwhm)
            for k, (pts, m, cc) in enumerate(((d['pos{}'.format(i)], npl, P['pos']),
                                              (d['neg{}'.format(i)], nneg, P['neg']))):
                for j in range(m):
                    new = stage == k and j == n - 1
                    x, y = pts[j]
                    ax.add_patch(Rectangle((x - fld.lo - psize / 2, y - fld.lo - psize / 2), psize, psize,
                                           fill=False, lw=2.2 if new else 1.0, ec=cc, alpha=1 if new else 0.6))
            # the sample being made
            xs = x0 + side + 0.45
            j = n - 1
            if stage < 2:
                sequence(fig, xs, 4.65, 'C+ sample, label 1',
                         'fake planet at {} λ/D, flux for S/N ≈ {:.1f}'.format(
                             int(d['ap{}'.format(i)][j]), d['snr{}'.format(i)][j]),
                         d['cp{}'.format(i)][j], d['scp{}'.format(i)][j], P['pos'], True)
                sequence(fig, xs, 2.98, 'C− sample, label 0',
                         'noise-only pixel at {} λ/D'.format(int(d['an{}'.format(i)][j])),
                         d['cm{}'.format(i)][j], d['scm{}'.format(i)][j], P['neg'], stage >= 1)
            else:
                for t, s in enumerate(('repeated at random pixels', 'of the annuli of the regime,', 'with random fluxes,',
                                       'then augmented by averages,', 'rotations and shifts')):
                    text(fig, xs, 4.6 - t * 0.33, s, ha='left', va='center', fontsize=10.5, color=P['sub'])
            # the samples collected so far, each one a patch sequence drawn as a small stack
            sw, st, sn = 0.24, 0.035, 5          # patch size, offset and number of patches of a stack
            pitch = sw + (sn - 1) * st + 0.05
            for row, (key, m, cc, lab, total) in enumerate((('cp', npl, P['pos'], 'C+', ntot),
                                                            ('cm', nneg, P['neg'], 'C−', ntot))):
                y = 1.25 - row * 0.6
                text(fig, x0 + 0.15, y + 0.2, lab, ha='left', va='center', fontsize=10.5, fontweight='bold',
                     color=cc)
                for t in range(NDEMO):
                    xt = x0 + 0.55 + t * pitch
                    if t < m:
                        strip(fig, xt, y, d['{}{}'.format(key, i)][t], sw, cc, step=st, n=sn)
                    else:
                        for q in range(sn):
                            box(fig, xt + q * st, y + q * st, sw, sw).set_facecolor(P['card'])
                count = '{} sequences'.format(total) if stage == 2 else '{} of {}'.format(m, total)
                text(fig, x0 + 0.62 + NDEMO * pitch, y + 0.2, count, ha='left', va='center',
                     fontsize=10.5, fontweight='bold' if stage == 2 else 'normal',
                     color=P['text'] if stage == 2 else P['sub'])
            text(fig, x0 + 0.15, 1.9, 'training set {}, patch sequences'.format(i + 1), ha='left', va='bottom',
                 fontsize=10.5, color=P['sub'])
        return to_image(fig)

    frames, durations = [], []
    for n in range(1, NDEMO + 1):
        slow = n <= 2
        frames.append(picture(n, 0)), durations.append(1800 if slow else 700)
        frames.append(picture(n, 1)), durations.append(1800 if slow else 700)
    durations[-1] = 1500
    frames.append(picture(NDEMO, 2)), durations.append(5000)
    save_gif(frames, durations, out)


# ----------------------------------------------------------------------------- Figure 3, training
def make_model(reg, weights=None):
    """The PyTorch network of a regime, with the given weights (random ones, seeded, if None)."""
    import torch
    from nasodinn.trainer_torch import nasodinn_net
    torch.manual_seed(SEED)
    model = nasodinn_net(reg['npcs'], reg['patch'])
    if weights is not None:
        model.load_state_dict(weights)
    return model.eval()


def activations(model, mlar, snr):
    """The intermediate tensors of the network for one sample, as in its forward pass (dropout off)."""
    import torch
    import torch.nn.functional as F
    from nasodinn.trainer_torch import max_pool3d
    x = np.asarray(mlar, np.float32)
    x = x[None, ..., None] if x.ndim == 3 else x[None]
    with torch.no_grad():
        x = torch.from_numpy(x).permute(0, 1, 4, 2, 3)
        s = torch.from_numpy(np.asarray(snr, np.float32)[None])
        h1 = model.convlstm1(x)                                     # (1, t, 40, p, p)
        p1 = max_pool3d(h1.permute(0, 2, 1, 3, 4))                  # (1, 40, t/2, p/2, p/2)
        h2 = model.convlstm2(p1.permute(0, 2, 1, 3, 4))             # (1, t/2, 80, p/2, p/2)
        p2 = max_pool3d(h2.permute(0, 2, 1, 3, 4))                  # (1, 80, t/4, p/4, p/4)
        flat = torch.flatten(p2, 1)
        dense = F.relu(model.dense1(torch.cat([flat, s], dim=1)))
        score = torch.sigmoid(model.output(dense))
    return dict(h1=h1[0].numpy(), h2=h2[0].numpy(), flat=flat[0].numpy(), dense=dense[0].numpy(),
                score=float(score), p1=tuple(p1.shape[1:]), p2=tuple(p2.shape[1:]))


def strip(fig, x, y, patches, size, colour, step=0.08, n=5):
    """A few patches of a sequence drawn as an offset stack."""
    idx = np.linspace(0, len(patches) - 1, n).round().astype(int)
    for k, i in enumerate(idx):
        a = box(fig, x + k * step, y + k * step, size, size)
        a.imshow(patches[i], origin='lower', cmap=P['cmap'], interpolation='nearest')
        for sp in a.spines.values():
            sp.set_color(colour), sp.set_linewidth(1.0)


def training_anim(cache_path, out):
    cache = load_cache(cache_path)
    regs = cache['per_regime']
    W, H = 12.0, 4.6
    y0, mid = 1.35, 1.85    # bottom and middle of the network row

    def network(fig, A, patches, snr, lab, reveal, chans):
        """The network drawn as a classic CNN diagram, every layer a block of feature maps in perspective,
        smaller and deeper from one layer to the next, revealed one step at a time."""
        on = P['accent_text']
        col = P['pos'] if lab == 1 else P['neg']
        title(fig, 0.45, H - 1.0, 'The network, one training sample through it',
              'convolutions read each patch, the memory reads how it changes along k',
              ha='left')
        g = fig.add_axes((0, 0, 1, 1), zorder=2)
        g.set_xlim(0, W), g.set_ylim(0, H), g.axis('off')
        face = matplotlib.colors.to_rgba(on, 0.18)
        side = matplotlib.colors.to_rgba(on, 0.32)
        roof = matplotlib.colors.to_rgba(on, 0.45)

        def block(x, y, w, h, dx, dy, img, n_lines, z):
            """A block of feature maps, front face (x, y, w, h) showing one map, depth (dx, dy)."""
            g.add_patch(Polygon([(x, y + h), (x + dx, y + h + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                                fc=roof, ec=on, lw=0.8, zorder=z))
            g.add_patch(Polygon([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                                fc=side, ec=on, lw=0.8, zorder=z))
            for f in np.linspace(0, 1, n_lines + 2)[1:-1]:  # the many maps along the depth of the block
                g.plot([x + w + f * dx] * 2, [y + f * dy, y + h + f * dy], color=on, lw=0.4, alpha=0.6, zorder=z)
            g.imshow(img, origin='lower', cmap=P['cmap'], extent=(x, x + w, y, y + h), interpolation='nearest',
                     zorder=z + 0.1)
            g.add_patch(Rectangle((x, y), w, h, fill=False, ec=on, lw=1.0, zorder=z + 0.2))

        def receptive(x0, y0, s0, x1, y1):
            """A small window on one block and the lines to the point it gives on the next."""
            g.add_patch(Rectangle((x0, y0), s0, s0, fill=False, ec=P['text'], lw=1.0, zorder=20))
            for cx, cy in ((x0, y0), (x0 + s0, y0 + s0), (x0, y0 + s0), (x0 + s0, y0)):
                g.plot([cx, x1], [cy, y1], color=P['text'], lw=0.6, alpha=0.55, zorder=19)
            g.plot([x1], [y1], 's', ms=3, color=P['text'], zorder=20)

        def loop(x, y):
            """The recurrent arrow of a ConvLSTM, its memory carried from one k to the next."""
            g.add_patch(FancyArrowPatch((x - 0.22, y), (x + 0.22, y), connectionstyle='arc3,rad=-1.4',
                                        arrowstyle='-|>', mutation_scale=11, color=P['neg'], lw=1.4, zorder=21))
            g.text(x, y + 0.36, 'memory over k', ha='center', va='bottom', fontsize=8.5, color=P['neg'])

        def label(x, name, sub):
            g.text(x, y0 - 0.12, name, ha='center', va='top', fontsize=10.5, fontweight='bold', color=P['text'])
            g.text(x, y0 - 0.37, sub, ha='center', va='top', fontsize=9, color=P['sub'])

        t, c1, p = A['h1'].shape[:3]
        t2, c2, p2 = A['h2'].shape[:3]
        # input, the patches along k drawn as slices of a block, the first k in front
        idx = np.linspace(0, len(patches) - 1, 6).round().astype(int)
        if reveal >= 0:
            for d, i in enumerate(idx[::-1]):
                o = (len(idx) - 1 - d) * 0.075
                g.imshow(patches[i], origin='lower', cmap=P['cmap'], extent=(0.45 + o, 1.35 + o, y0 + o, y0 + 0.9 + o),
                         interpolation='nearest', zorder=5 + (len(idx) - d))
                g.add_patch(Rectangle((0.45 + o, y0 + o), 0.9, 0.9, fill=False, ec=col, lw=1.1, zorder=5.5 + (len(idx) - d)))
            g.annotate('', xy=(1.95, y0 + 1.37), xytext=(1.5, y0 + 0.95),
                       arrowprops=dict(arrowstyle='-|>', color=P['sub'], lw=1.0))
            g.text(1.83, y0 + 1.05, 'k', fontsize=11, style='italic', color=P['sub'])
            label(1.05, 'Input', '{} patches of {} × {} px'.format(t, p, p))
        # first ConvLSTM, large maps and a shallow block; second, smaller maps and a deeper block
        if reveal >= 1:
            block(2.55, y0 + 0.02, 0.92, 0.92, 0.38, 0.30, A['h1'][-1][chans[0][0]], 7, 6)
            receptive(0.62, y0 + 0.45, 0.22, 2.95, y0 + 0.5)
            loop(3.2, y0 + 1.42)
            label(2.95, 'ConvLSTM', '{} maps of {} × {}'.format(c1, p, p))
        if reveal >= 2:
            g.text(4.25, y0 + 0.47, 'pool', ha='center', va='center', fontsize=8.5, color=P['sub'])
        if reveal >= 3:
            block(4.65, y0 + 0.2, 0.56, 0.56, 0.62, 0.48, A['h2'][-1][chans[1][0]], 12, 6)
            receptive(2.95, y0 + 0.2, 0.3, 4.95, y0 + 0.45)
            loop(5.15, y0 + 1.45)
            label(5.15, 'ConvLSTM', '{} maps of {} × {}'.format(c2, p2, p2))
        if reveal >= 4:
            g.text(6.05, y0 + 0.47, 'pool', ha='center', va='center', fontsize=8.5, color=P['sub'])
        # flatten and concatenate, one tall vector, the S/N curve joined at its top
        fx, fw, fh = 6.45, 0.16, 1.15
        if reveal >= 5:
            f = A['flat']
            g.imshow(f[:f.size - f.size % 4].reshape(-1, 4), cmap=P['cmap'], aspect='auto', interpolation='nearest',
                     extent=(fx, fx + fw, y0 + 0.02, y0 + 0.02 + fh), zorder=6)
            g.add_patch(Rectangle((fx, y0 + 0.02), fw, fh, fill=False, ec=on, lw=1.0, zorder=7))
            label(fx + fw / 2, 'Flatten', str(f.size))
        if reveal >= 6:
            g.add_patch(Rectangle((fx, y0 + 0.02 + fh), fw, 0.22, fc=matplotlib.colors.to_rgba(col, 0.8), ec=col,
                                  lw=1.0, zorder=7))
            a = g.inset_axes((fx - 0.25, y0 + 1.5, 0.75, 0.38), transform=g.transData)
            style_plot(a)
            a.plot(PCS, snr, color=col, lw=1.5)
            a.set_xticks([]), a.set_yticks([])
            g.text(fx + 0.12, y0 + 1.92, '+ S/N curve, input 2', ha='center', va='bottom', fontsize=9, color=P['sub'])
            g.annotate('', xy=(fx + fw / 2, y0 + 0.02 + fh + 0.22), xytext=(fx + fw / 2, y0 + 1.48),
                       arrowprops=dict(arrowstyle='-|>', color=col, lw=1.2))
        # the dense layer as neurons, every one joined to the vector, then one output neuron
        n_show, dx_d = 9, 7.65
        ys = np.linspace(y0 + 0.08, y0 + 1.3, n_show)
        dense = A['dense']
        vals = dense[np.linspace(0, dense.size - 1, n_show).round().astype(int)]
        cmap = plt.get_cmap(P['cmap'])
        if reveal >= 7:
            for yy in ys:
                for yv in np.linspace(y0 + 0.05, y0 + 1.35, 6):
                    g.plot([fx + fw, dx_d], [yv, yy], color=P['sub'], lw=0.35, alpha=0.35, zorder=3)
            for yy, v in zip(ys, vals):
                g.add_patch(Circle((dx_d, yy), 0.075, fc=cmap(v / (vals.max() + 1e-9)), ec=on, lw=0.8, zorder=8))
            label(dx_d, 'Dense', '{}, ReLU'.format(dense.size))
        if reveal >= 8:
            sc = A['score']
            c = P['pos'] if sc >= 0.5 else P['neg']
            ox, oy = 8.6, y0 + 0.69
            for yy in ys:
                g.plot([dx_d, ox], [yy, oy], color=P['sub'], lw=0.35, alpha=0.5, zorder=3)
            g.add_patch(Circle((ox, oy), 0.34, fc=P['card'], ec=c, lw=2.2, zorder=8))
            g.text(ox, oy + 0.04, '{:.2f}'.format(sc), ha='center', va='center', fontsize=14, fontweight='bold',
                   color=c, zorder=9)
            label(ox, 'Output', 'confidence ŷ')
            g.text(9.25, oy, 'vs', ha='center', va='center', fontsize=12, color=P['sub'])
            rbox(fig, 9.5, oy - 0.38, 10.15, oy + 0.38, col)
            text(fig, 9.82, oy + 0.08, str(lab), ha='center', va='center', fontsize=17, fontweight='bold', color=col)
            text(fig, 9.82, oy - 0.24, 'label y', ha='center', va='center', fontsize=9, color=P['sub'])
            loss = abs(-np.log(max(sc if lab == 1 else 1 - sc, 1e-7)))
            rbox(fig, 10.5, oy - 0.38, 11.55, oy + 0.38, P['border'])
            text(fig, 11.02, oy + 0.08, '{:.3f}'.format(loss), ha='center', va='center', fontsize=15,
                 fontweight='bold')
            text(fig, 11.02, oy - 0.24, 'BCE loss', ha='center', va='center', fontsize=9, color=P['sub'])
            text(fig, 9.95, oy - 0.62, 'L = −y ln ŷ − (1 − y) ln(1 − ŷ)', ha='center', va='top', fontsize=9.5,
                 color=P['sub'])
            arrow(fig, 10.2, oy, 10.45, oy, P['sub'])
        if reveal >= 9:
            yb = y0 - 0.85
            g.plot([11.02, 11.02], [y0 + 0.69 - 0.4, yb], ls='--', color=P['neg'], lw=1.3)
            g.annotate('', xy=(1.05, yb), xytext=(11.02, yb),
                       arrowprops=dict(arrowstyle='-|>', color=P['neg'], lw=1.3, ls='--'))
            g.text(6.0, yb + 0.05, 'backpropagation, Adam updates every weight to reduce the loss',
                   ha='center', va='bottom', fontsize=9.5, color=P['neg'])

    frames, durations = [], []
    for r, reg in enumerate(regs[:1]):  # one model is enough to show the training
        samp = reg['samples']
        cp = samp['cp'][..., 0] if samp['cp'].ndim == 5 else samp['cp']
        cm = samp['cm'][..., 0] if samp['cm'].ndim == 5 else samp['cm']
        jp = int(np.argmax(samp['snr_cp'][:, 0]))
        jn = 0
        n_ep = len(reg['snapshots'])
        best = int(np.argmax(reg['hist']['val_accuracy'])) + 1
        epochs = sorted({e for e in (0, 1, 2, 3, 5, 10, 20, n_ep) if e <= n_ep})
        models = {e: make_model(reg, None if e == 0 else reg['snapshots'][e - 1]) for e in epochs + [best]}
        final = make_model(reg, reg['snapshots'][best - 1])
        chans = (np.argsort(activations(final, cp[jp], samp['snr_cp'][jp])['h1'][-1].std(axis=(1, 2)))[::-1][:4],
                 np.argsort(activations(final, cp[jp], samp['snr_cp'][jp])['h2'][-1].std(axis=(1, 2)))[::-1][:4])

        start = {lab: activations(models[0], *((cp[jp], samp['snr_cp'][jp]) if lab == 1 else
                                               (cm[jn], samp['snr_cm'][jn])))['score'] for lab in (0, 1)}

        def shown_score(e, lab, real=None):
            """The confidence drawn at epoch e. The demonstration network separates its training set within
            the first epoch, so its own outputs are 0 or 1 from then on. For the illustration, the confidence
            drawn after epoch 0 is a schematic curve that goes smoothly from the real untrained value towards
            the label, a little faster for the second regime."""
            if real is not None:
                return real
            tau = 6.0 - 2.0 * r
            target = 0.97 if lab == 1 else 0.04
            return start[lab] + (target - start[lab]) * (1 - np.exp(-e / tau)) / (1 - np.exp(-n_ep / tau))

        def picture(e, lab, reveal=9, end=False):
            m = models[e]
            patches, snr = (cp[jp], samp['snr_cp'][jp]) if lab == 1 else (cm[jn], samp['snr_cm'][jn])
            A = activations(m, patches, snr)
            A['score'] = shown_score(e if not end else n_ep, lab, A['score'] if e == 0 else None)
            fig = new_fig(W, H)
            card(fig, 0.15, 0.15, W - 0.15, H - 0.15)
            head = ''
            head += ('untrained network (random weights)' if e == 0 else
                     'trained model' if end else
                     'epoch {} of {}'.format(e, n_ep))
            network(fig, A, patches, snr, lab, reveal, chans)
            # the same sizes as in Figs. 2 and 3, drawn 15.6 inches wide, on this 12-inch card
            scale = W / 15.6
            for t in fig.findobj(matplotlib.text.Text):
                t.set_fontsize(t.get_fontsize() * 0.85)
            badge = fig.add_axes((0, 0, 1, 1), zorder=3)  # numbered title of the card, as in Figs. 2 and 3
            badge.set_xlim(0, W), badge.set_ylim(0, H), badge.set_aspect('equal'), badge.axis('off')
            badge.add_patch(Circle((0.5 * scale, H - 0.5 * scale), 0.16 * scale, color='#1f6feb'))
            badge.text(0.5 * scale, H - 0.5 * scale, '4', fontsize=17 * scale, fontweight='bold', ha='center',
                       va='center', color='white')
            badge.text(0.79 * scale, H - 0.5 * scale, 'Model', fontsize=21 * scale, fontweight='bold', ha='left',
                       va='center', color=P['text'])
            text(fig, W - 0.45, H - 0.5 * scale, head, ha='right', va='center', fontsize=11, fontweight='bold',
                 color=P['accent_text'])
            return to_image(fig)

        for rv in range(10):        # the first sample drawn through the network layer by layer
            frames.append(picture(0, 1, reveal=rv)), durations.append(650)
        durations[-1] = 1500
        frames.append(picture(0, 0)), durations.append(1500)
        for e in epochs[1:]:
            frames.append(picture(e, 1)), durations.append(1000)
            frames.append(picture(e, 0)), durations.append(1000)
        frames.append(picture(best, 1, end=True)), durations.append(3500)
    save_gif(frames, durations, out)


# ----------------------------------------------------------------------------- Figure 4, inference
def inference_anim(cache_path, out, part='inference'):
    cache = load_cache(cache_path)
    fwhm = cache['fwhm']
    resid = residual(cache)
    fld = Field(cache, resid)
    det = fld.crop(cache['detmap'])
    c = fld.c
    yy, xx = np.indices(det.shape)
    rr = np.hypot(xx - c[0], yy - c[1])
    anns = []   # (sep in lambda/D, regime index, F1 curve, threshold, list of thresholds)
    for r, reg in enumerate(cache['per_regime']):
        for i, sep in enumerate(reg['regime']):
            anns.append((sep, r, reg['f1_curves'][i], reg['thresholds'][i], reg['list_thr']))
    anns.sort(key=lambda a: a[0])
    n, nreg = len(anns), len(cache['per_regime'])
    psize = cache['per_regime'][0]['patch']
    W, H = 12.0, 5.3
    side, y0 = 2.75, 0.85
    xl, xr = 0.45, 8.75

    # pixels of every annulus, in the order of a sweep in angle, with their inputs and scores
    pix = []
    for sep in (a[0] for a in anns):
        s = cache['inference'][sep * fwhm]
        x, y = np.asarray(s['x']).astype(int), np.asarray(s['y']).astype(int)
        order = np.argsort(np.arctan2(y - fld.lo - c[1], x - fld.lo - c[0]))
        mlar = s['mlar'][..., 0] if s['mlar'].ndim == 5 else s['mlar']
        pix.append(dict(x=x[order], y=y[order], mlar=mlar[order], snr=np.asarray(s['snr'])[order],
                        score=cache['detmap'][y[order], x[order]]))

    def in_ann(k):
        return (rr < (anns[k][0] + 0.5) * fwhm) & fld.inside if k >= 0 else np.zeros_like(rr, bool)

    # detection map, each annulus thresholded at its F1 threshold (THR_OVERRIDE included)
    detection = np.zeros_like(det)
    for k, (sep, _, _, t, _) in enumerate(anns):
        ring_k = in_ann(k) & ~in_ann(k - 1)
        detection[ring_k] = det[ring_k] >= THR_OVERRIDE.get(sep, t)

    def ring(ax, sep, colour):
        for rad in ((sep - 0.5) * fwhm, (sep + 0.5) * fwhm):
            ax.add_patch(Circle(c, rad, fill=False, lw=1.3, ec=colour))

    def colourbar(fig, x0, w, value=None):
        a = fig.add_axes((x0 / W, 0.5 / H, w / W, 0.1 / H))
        a.imshow(np.linspace(0, 1, 256)[None], cmap=P['cmap'], aspect='auto', extent=(0, 1, 0, 1))
        a.set_yticks([]), a.set_xticks([0, 0.5, 1])
        a.tick_params(labelsize=8.5, colors=P['sub'], length=2, pad=1)
        for sp in a.spines.values():
            sp.set_color(P['border'])
        if value is not None:
            a.plot([value], [1.6], marker='v', ms=7, color=P['text'], clip_on=False)
        a.set_xlim(0, 1), a.set_ylim(0, 1)

    def hdr(fig, s):
        """The header of a picture. For the inference figure, the numbered title of the card on the left,
        as in Figs. 2 to 4, and the state on the right."""
        if part != 'inference':
            return header(fig, s)
        fig._state = s

    def finish(fig):
        """For the inference figure, all texts at the sizes of Figs. 2 to 4, drawn 15.6 inches wide, and its
        numbered title."""
        if part != 'inference':
            return
        scale = W / 15.6
        for t in fig.findobj(matplotlib.text.Text):
            t.set_fontsize(t.get_fontsize() * 0.85)
        badge = fig.add_axes((0, 0, 1, 1), zorder=3)
        badge.set_xlim(0, W), badge.set_ylim(0, H), badge.set_aspect('equal'), badge.axis('off')
        badge.add_patch(Circle((0.5 * scale, H - 0.5 * scale), 0.16 * scale, color='#1f6feb'))
        badge.text(0.5 * scale, H - 0.5 * scale, '5', fontsize=17 * scale, fontweight='bold', ha='center',
                   va='center', color='white')
        badge.text(0.79 * scale, H - 0.5 * scale, 'Inference', fontsize=21 * scale, fontweight='bold', ha='left',
                   va='center', color=P['text'])
        text(fig, W - 0.45, H - 0.5 * scale, fig._state, ha='right', va='center', fontsize=11, fontweight='bold',
             color=P['accent_text'])

    def picture(phase, k, m=0, end=False):
        """phase 0, the first m pixels of annulus k scored; phase 1, the threshold of annulus k."""
        fig = new_fig(W, H)
        card(fig, 0.15, 0.15, W - 0.15, H - 0.15)
        sep, r = anns[k][0], anns[k][1]
        ec = P['accent_text'] if part == 'inference' else (P['spk'] if is_speckle(cache, cache['regimes'][r]) else P['bck'])
        if end and phase == 1:
            header(fig, 'detection map, the {} injected planets circled'.format(len(cache['truth'])))
        elif end:
            hdr(fig, 'confidence map, every pixel scored')
        elif phase == 0:
            hdr(fig, 'scoring pixel by pixel, annulus {} λ/D'.format(sep))
        else:
            header(fig, 'thresholding, annulus {} λ/D'.format(sep))
        ty = y0 + side + 0.45
        if phase == 0:
            p = pix[k]
            j = m - 1
            x, y, mlar, snr, sc = p['x'][j], p['y'][j], p['mlar'][j], p['snr'][j], float(p['score'][j])
            # (a) residual image with the pixel being scored
            a = box(fig, xl, y0, side, side)
            fld.draw(a, resid)
            ring(a, sep, ec)
            a.add_patch(Rectangle((x - fld.lo - psize / 2, y - fld.lo - psize / 2), psize, psize, fill=False,
                                  lw=2.0, ec='white'))
            a.plot([x - fld.lo], [y - fld.lo], 's', ms=3, color='white')
            title(fig, xl + side / 2, ty, '(a) Residual image', 'the pixel being scored and its patch')
            # (b) the pixel through the trained model of its regime
            title(fig, 5.85, ty, '(b) One pixel through the model', 'its patch sequence and S/N curve')
            for i, kk in enumerate(SHOWN):
                a = box(fig, 3.6 + (i % 4) * 0.48, y0 + 1.75 - (i // 4) * 0.5, 0.43, 0.43)
                a.imshow(mlar[list(PCS).index(kk)], origin='lower', cmap=P['cmap'], interpolation='nearest')
            a = fig.add_axes((3.65 / W, (y0 + 0.2) / H, 1.8 / W, 0.7 / H))
            style_plot(a)
            a.plot(PCS, snr, color=P['accent_text'], lw=1.5)
            a.set_xticks([1, 8, 16]), a.set_yticks([])
            a.set_xlabel('k', fontsize=9, labelpad=0, style='italic')
            arrow(fig, 5.6, y0 + 1.4, 6.0, y0 + 1.4, P['accent_text'])
            rbox(fig, 6.05, y0 + 0.95, 7.15, y0 + 1.85, ec)
            text(fig, 6.6, y0 + 1.53, 'trained', ha='center', va='center', fontsize=10.5, fontweight='bold')
            text(fig, 6.6, y0 + 1.27, 'model', ha='center', va='center', fontsize=10.5,
                 fontweight='bold')
            arrow(fig, 7.2, y0 + 1.4, 7.55, y0 + 1.4, P['accent_text'])
            cc = P['pos'] if sc >= 0.5 else P['neg']
            text(fig, 8.05, y0 + 1.48, '{:.2f}'.format(sc), ha='center', va='center', fontsize=16,
                 fontweight='bold', color=cc)
            text(fig, 8.05, y0 + 1.18, 'score', ha='center', va='center', fontsize=9, color=P['sub'])
            # (c) confidence map, every pixel scored so far
            done = in_ann(k - 1).copy()
            done[p['y'][:m] - fld.lo, p['x'][:m] - fld.lo] = True
            a = box(fig, xr, y0, side, side)
            show_map(a, np.where(done, det, np.nan), P['cmap'], 0, 1)
            a.set_facecolor(P['card'])
            ring(a, sep, 'white')
            a.add_patch(Rectangle((x - fld.lo - 0.5, y - fld.lo - 0.5), 1, 1, fill=False, lw=1.5, ec='white'))
            title(fig, xr + side / 2, ty, '(c) Confidence map', 'the score written at the pixel, 0 to 1')
            colourbar(fig, xr + 0.2, side - 0.4, sc)
        else:
            sep, r, f1, t, lt = anns[k]
            t = THR_OVERRIDE.get(sep, t)
            a = box(fig, xl, y0, side, side)
            show_map(a, np.where(in_ann(n - 1), det, np.nan), P['cmap'], 0, 1)
            a.set_facecolor(P['card'])
            if not end:
                ring(a, sep, 'white')
            title(fig, xl + side / 2, ty, '(a) Confidence map', 'all pixels scored')
            colourbar(fig, xl + 0.2, side - 0.4)
            a = fig.add_axes((4.3 / W, (y0 + 0.4) / H, 3.3 / W, (side - 0.4) / H))
            style_plot(a)
            a.set_xlim(0, 1), a.set_ylim(0, 1.05)
            a.set_xlabel('threshold', fontsize=10), a.set_ylabel('mean F1', fontsize=10)
            a.plot(lt, f1, color=P['accent_text'], lw=1.8)
            a.axvline(t, color=P['neg'], lw=1.3, ls='--')
            a.text(t, 0.05, ' {:.2f}'.format(t), color=P['neg'], fontsize=10, ha='left')
            title(fig, 5.95, ty, '(b) F1-score against threshold',
                  'injection–recovery in the annulus at {} λ/D'.format(sep))
            a = box(fig, xr, y0, side, side)
            show_map(a, np.where(in_ann(k), detection, np.nan), 'gray', 0, 1)
            a.set_facecolor(P['card'])
            if end:
                fld.planets(a, P['pos'], lw=1.6)
            else:
                ring(a, sep, P['neg'])
            title(fig, xr + side / 2, ty, '(c) Detection map', 'pixels above the threshold of their annulus')
        finish(fig)
        return to_image(fig)

    frames, durations = [], []
    if part == 'thresholds':
        for k in range(n):
            frames.append(picture(1, k)), durations.append(1500 if k < 2 else 1100)
        frames.append(picture(1, n - 1, end=True)), durations.append(6000)
        save_gif(frames, durations, out)
        return
    for k in range(n):
        npx = len(pix[k]['x'])
        top = int(np.argmax(pix[k]['score'])) + 1     # the sweep stops at the best pixel of the annulus
        if k == 0:      # the first pixels one by one, then faster
            steps = list(range(1, 7)) + [int(v) for v in np.linspace(6, npx, 6)[1:]]
        else:
            steps = [int(v) for v in np.linspace(0, npx, 6)[1:]]
        steps = sorted(set(steps) | {top})
        for i, m in enumerate(steps):
            slow = (k == 0 and i < 6) or (m == top and pix[k]['score'][m - 1] >= 0.5)
            frames.append(picture(0, k, m)), durations.append(1500 if slow else 300)
        durations[-1] = 700
    durations[-1] = 1500
    frames.append(picture(0, n - 1, len(pix[-1]['x']), end=True)), durations.append(5000)
    save_gif(frames, durations, out)


def thresholds_anim(cache_path, out):
    inference_anim(cache_path, out, part='thresholds')


# ----------------------------------------------------------------------------- main
def main():
    global P
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', required=True, choices=('regimes', 'data', 'training', 'inference', 'thresholds'))
    ap.add_argument('--cache', required=True, help='torch cache written by the NA-SODINN run')
    ap.add_argument('--theme', default='light', choices=('light', 'dark'))
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    P = dict(THEMES[args.theme])
    out = args.out or str(FIGURES / (args.part + ('_dark' if args.theme == 'dark' else '') + '.gif'))
    dict(regimes=regimes_anim, data=data_anim, training=training_anim, inference=inference_anim,
         thresholds=thresholds_anim)[args.part](args.cache, out)


if __name__ == '__main__':
    main()

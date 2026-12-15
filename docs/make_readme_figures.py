"""
Animations of the README, made from one NA-SODINN run on a public sequence of the Exoplanet
Imaging Data Challenge (sph2, SPHERE/IRDIS, no companion injected by the challenge), cropped to
a small field, with three fake planets injected at known positions, for the light and the dark
themes of GitHub.

    --part regimes     Figure 1, the noise regimes (PCA-pmap and rejection rate per annulus).
    --part data        Figure 2, one training set per regime (a C+ and a C- sample of each).
    --part training    Figure 3, the network and its training, epoch by epoch.
    --part inference   Figure 4, the confidence map annulus by annulus, then the F1 thresholds.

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
from matplotlib.patches import (Circle, FancyArrowPatch, FancyBboxPatch, Patch,  # noqa: E402
                                Rectangle, Wedge)
from matplotlib.ticker import MaxNLocator                         # noqa: E402
from PIL import Image                                             # noqa: E402
from scipy.spatial import cKDTree                                 # noqa: E402
import vip_hci as vip                                             # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FIGURES = REPO / 'docs' / 'figures'
sys.path.insert(0, str(REPO))

PCS = np.arange(1, 17)                  # principal components of the patch sequences
SHOWN = (1, 3, 5, 7, 9, 11, 13, 16)     # components whose patch is drawn
SEED = 0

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
def demo_samples(cache, path, nproc=4):
    """For every regime, a fake planet injected in one of its annuli (away from the planets of
    the cube), giving a C+ sample, and a noise-only pixel of the same annulus, a C- sample."""
    if Path(path).exists():
        return dict(np.load(path))
    cube, angles, psfn, pxscale, fwhm = (cache[k] for k in ('cube', 'angles', 'psfn', 'pxscale', 'fwhm'))
    cy, cx = vip.var.frame_center(cube[0])
    psize = int(round(2 * fwhm))
    tseps = [np.hypot(x - cx, y - cy) / fwhm for x, y in cache['truth']]
    grid = np.arange(0, 360, 5)
    img = residual(cache)
    yy, xx = np.indices(img.shape)
    rr = np.hypot(xx - cx, yy - cy)
    d = dict(psize=psize)
    for i, r in enumerate(cache['regimes']):
        mid = (r[0] + r[-1]) / 2
        cands = sorted(r, key=lambda a: abs(a - mid))
        ann = next((a for a in cands if min(abs(a - t) for t in tseps) >= 0.55), cands[0])
        sep = ann * fwhm

        def point(th):
            return cx + sep * np.cos(np.radians(th)), cy + sep * np.sin(np.radians(th))

        def dist(th, pts):
            return min(np.hypot(*np.subtract(point(th), p)) for p in pts)

        thp = max(grid, key=lambda th: dist(th, cache['truth']))
        thn = max(grid, key=lambda th: min(dist(th, cache['truth']), dist(th, [point(thp)])))
        xp, yp = (int(round(v)) for v in point(thp))
        xn, yn = (int(round(v)) for v in point(thn))
        res0 = annulus_residuals(cube, angles, fwhm, sep, nproc)
        std = np.std(res0[0][res0[0] != 0])
        for flux in std * np.geomspace(1, 1000, 31):   # faintest flux with S/N >= 3 at k = 1
            inj = vip.fm.cube_inject_companions(cube, psfn, angles, flevel=flux, plsc=pxscale,
                                                rad_dists=[sep], theta=thp, verbose=False)
            test = vip.psfsub.pca_annulus(inj, angles, 1, annulus_width=3 * fwhm, r_guess=sep)
            if vip.metrics.snr(test, (xp, yp), fwhm, exclude_negative_lobes=False) >= 3:
                break
        res = annulus_residuals(inj, angles, fwhm, sep, nproc)
        cp, scp = sample(res, xp, yp, psize, fwhm)
        cm, scm = sample(res0, xn, yn, psize, fwhm)
        # residual image with the demo planet in its annulus (k = 5)
        im = img.copy()
        on = np.abs(rr - sep) <= 0.5 * fwhm
        im[on] = res[list(PCS).index(5)][on]
        d.update({k + str(i): v for k, v in dict(img=im, cp=cp, scp=scp, cm=cm, scm=scm, ann=ann,
                                                  pos=np.array([xp, yp]), neg=np.array([xn, yn])).items()})
        print('regime', r, 'demo annulus', ann, 'flux {:.1f}'.format(flux))
    np.savez(path, **d)
    return d


def data_anim(cache_path, out):
    cache = load_cache(cache_path)
    d = demo_samples(cache, str(Path(cache_path).with_suffix('')) + '_demo.npz')
    fwhm, psize, regs = cache['fwhm'], int(d['psize']), cache['regimes']
    nreg = len(regs)
    img = residual(cache)
    fld = Field(cache, img)
    W, H = 12.0, 5.6
    side, ix, iy = 3.7, 0.5, 0.45

    def image_panel(fig, im, sub):
        ax = box(fig, ix, iy, side, side)
        fld.draw(ax, im)
        title(fig, ix + side / 2, iy + side + 0.38, '(a) Residual image', sub)
        return ax

    def training_set(i, s):
        fig = new_fig(W, H)
        card(fig, 0.15, 0.15, W - 0.15, H - 0.15)
        header(fig, 'training set {} of {}'.format(i + 1, nreg))
        r = regs[i]
        col = P['spk'] if is_speckle(cache, r) else P['bck']
        ax = image_panel(fig, d['img{}'.format(i)], 'PCA with k = 5 components, regime {}'.format(i + 1))
        shade(ax, fld.c, r[0], r[-1], fwhm, col, alpha=0.18)
        bounds(ax, fld.c, r[0], r[-1], fwhm)
        for (x, y), cc in ((d['pos{}'.format(i)], P['pos']), (d['neg{}'.format(i)], P['neg'])):
            ax.add_patch(Rectangle((x - fld.lo - psize / 2, y - fld.lo - psize / 2), psize, psize,
                                   fill=False, lw=2.0, ec=cc))
        x0, pw, gap = 4.9, 0.5, 0.06
        smp = cache['per_regime'][i]['samples']
        ncp = int(smp['n_train'][0] + smp['n_valid'][0])
        title(fig, x0, iy + side + 0.38, '(b) Training set of regime {}'.format(i + 1),
              '{}-dominated, annuli {}, {} C+ and {} C− samples'.format(
                  'speckle' if is_speckle(cache, r) else 'background', span(r), ncp, ncp), ha='left')
        fig.add_artist(Rectangle(((x0 - 0.28) / W, (iy + side + 0.47) / H), 0.16 / W, 0.16 / H, fc=col,
                                 ec='none', transform=fig.transFigure))
        nshow = 2 * s
        kmax = SHOWN[nshow - 1]
        ann = int(d['ann{}'.format(i)])
        for row, (name, sub, patches, snr, cc) in enumerate((
                ('C+ sample, label 1', 'fake planet injected at {} λ/D'.format(ann), d['cp{}'.format(i)],
                 d['scp{}'.format(i)], P['pos']),
                ('C− sample, label 0', 'noise-only pixel of the same annulus', d['cm{}'.format(i)],
                 d['scm{}'.format(i)], P['neg']))):
            y = 2.45 - row * 1.95
            title(fig, x0, y + pw + 0.5, name, sub, ha='left')
            for j, k in enumerate(SHOWN):
                a = box(fig, x0 + j * (pw + gap), y, pw, pw)
                if j < nshow:
                    a.imshow(patches[list(PCS).index(k)], origin='lower', cmap=P['cmap'], interpolation='nearest')
                    for sp in a.spines.values():
                        sp.set_color(cc), sp.set_linewidth(1.4)
                else:
                    a.set_facecolor(P['card'])
                text(fig, x0 + j * (pw + gap) + pw / 2, y - 0.07, str(k), ha='center', va='top',
                     fontsize=9.5, color=P['sub'])
            text(fig, x0 - 0.12, y - 0.07, 'k', ha='right', va='top', fontsize=9.5, color=P['sub'],
                 style='italic')
            a = fig.add_axes(((x0 + 8 * (pw + gap) + 0.55) / W, (y - 0.02) / H, 1.85 / W, (pw + 0.45) / H))
            style_plot(a)
            m = PCS <= kmax
            a.plot(PCS[m], snr[m], color=cc, lw=1.8, marker='o', ms=3)
            a.axhline(0, color=P['border'], lw=0.8)
            a.set_xlim(0.3, 16.7)
            a.set_ylim(min(snr.min(), 0) - 0.08 * np.ptp(snr), max(snr.max(), 0) + 0.08 * np.ptp(snr))
            a.set_xticks([1, 8, 16]), a.set_xlabel('k', fontsize=9.5, labelpad=0, style='italic')
            a.set_ylabel('S/N', fontsize=9.5, labelpad=2)
        return to_image(fig)

    def models():
        fig = new_fig(W, H)
        card(fig, 0.15, 0.15, W - 0.15, H - 0.15)
        header(fig, 'one training set and one model per regime')
        ax = image_panel(fig, img, 'PCA with k = 5 components')
        for i, r in enumerate(regs):
            shade(ax, fld.c, r[0], r[-1], fwhm, P['spk'] if is_speckle(cache, r) else P['bck'])
            bounds(ax, fld.c, r[0], r[-1], fwhm, ls='-', lw=1.1)
            regime_number(ax, fld.c, r, i, fwhm)
        title(fig, 7.9, iy + side + 0.38, '(b) One network per regime',
              'trained only on the samples of its annuli, and applied only there')
        top, step = iy + side - 0.6, min(1.0, 3.3 / max(nreg, 1))
        for i, r in enumerate(regs):
            y = top - i * step
            ec = P['spk'] if is_speckle(cache, r) else P['bck']
            for x0, x1, s in ((5.0, 8.1, 'training set {}, annuli {}'.format(i + 1, span(r))),
                              (9.0, 11.4, 'model {}'.format(i + 1))):
                rbox(fig, x0, y - 0.27, x1, y + 0.27, ec)
                text(fig, (x0 + x1) / 2, y, s, ha='center', va='center', fontsize=11)
            arrow(fig, 8.2, y, 8.9, y)
        a = fig.add_axes((5.0 / W, 0.3 / H, 6.4 / W, 0.4 / H))
        a.axis('off')
        regime_legend(a, 'center', ncol=2)
        return to_image(fig)

    frames, durations = [], []
    for i in range(nreg):
        for s in range(1, len(SHOWN) // 2 + 1):
            frames.append(training_set(i, s)), durations.append(800 if s == 1 else 350)
        durations[-1] = 3500
    frames.append(models()), durations.append(5000)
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


def scores(model, mlar, snr):
    return model.predict([mlar, snr], batch_size=1024).ravel()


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


def confidence_map(cache, models):
    """Confidence map of the observation, each annulus scored by the model of its regime."""
    fwhm = cache['fwhm']
    det = np.full(cache['detmap'].shape, np.nan)
    for reg, model in zip(cache['per_regime'], models):
        for sep in reg['regime']:
            s = cache['inference'][sep * fwhm]
            det[s['y'], s['x']] = scores(model, s['mlar'], s['snr'])
    return det


def training_anim(cache_path, out):
    cache = load_cache(cache_path)
    regs = cache['per_regime']
    # the regime shown, the one whose first epoch is the furthest from a perfect validation accuracy
    main = min(range(len(regs)), key=lambda i: regs[i]['hist']['val_accuracy'][0])
    reg = regs[main]
    n_ep = max(len(r['snapshots']) for r in regs)
    fld = Field(cache, residual(cache))
    samp = reg['samples']
    cp = samp['cp'][..., 0] if samp['cp'].ndim == 5 else samp['cp']
    j0 = int(np.argmax(samp['snr_cp'][:, 0]))     # C+ sample followed through the network
    sc_p, sc_n, maps, acts = [], [], [], []
    for e in range(n_ep + 1):
        models = [make_model(r, None if e == 0 else r['snapshots'][min(e, len(r['snapshots'])) - 1]) for r in regs]
        m = models[main]
        sc_p.append(scores(m, samp['cp'], samp['snr_cp']))
        sc_n.append(scores(m, samp['cm'], samp['snr_cm']))
        maps.append(confidence_map(cache, models))
        acts.append(activations(m, cp[j0], samp['snr_cp'][j0]))
    hist = reg['hist']
    best = int(np.argmax(hist['val_accuracy'])) + 1
    final = np.where(np.isnan(maps[-1]), np.nan, cache['detmap'])
    rng = np.random.default_rng(SEED)
    jit_p = rng.uniform(-0.28, 0.28, len(sc_p[0]))
    jit_n = rng.uniform(-0.28, 0.28, len(sc_n[0]))
    # feature maps shown, the most active channels of the trained network for this sample (last step)
    ch1 = np.argsort(acts[best]['h1'][-1].std(axis=(1, 2)))[::-1][:4]
    ch2 = np.argsort(acts[best]['h2'][-1].std(axis=(1, 2)))[::-1][:4]
    t1, c1, p1 = acts[0]['h1'].shape[:3]
    t2, c2, p2 = acts[0]['h2'].shape[:3]
    pool1, pool2 = acts[0]['p1'], acts[0]['p2']
    x_in, s_in = cp[j0], samp['snr_cp'][j0]
    W, H = 12.0, 8.7

    def stack(fig, x, y, imgs, size, colour, step=0.08):
        for k, im in enumerate(imgs):
            a = box(fig, x + k * step, y + k * step, size, size)
            a.imshow(im, origin='lower', cmap=P['cmap'], interpolation='nearest')
            for sp in a.spines.values():
                sp.set_color(colour), sp.set_linewidth(1.0)

    def label(x, y0, name, sub, fig):
        text(fig, x, y0 - 0.05, name, ha='center', va='top', fontsize=10.5, fontweight='bold')
        text(fig, x, y0 - 0.3, sub, ha='center', va='top', fontsize=9, color=P['sub'])

    def network(fig, e, reveal):
        A = acts[e]
        y0, mid = 5.15, 5.95
        on = P['accent_text']
        title(fig, 0.45, H - 1.15, '(a) The network, one C+ sample through it',
              'the patch sequence is read as a short video with k as time, '
              'feature maps after the last step', ha='left')
        if reveal >= 0:
            stack(fig, 0.45, y0 + 0.3, [x_in[k] for k in (0, 3, 7, 11, 15)], 0.8, P['pos'], step=0.1)
            label(1.05, y0, 'input', '{} patches of {} × {} px'.format(t1, p1, p1), fig)
        for b, (x, nf, ks, t, c, p, imgs, pool) in enumerate((
                (2.35, c1, '3×3', t1, c1, p1, [A['h1'][-1][i] for i in ch1], pool1),
                (4.55, c2, '2×2', t2, c2, p2, [A['h2'][-1][i] for i in ch2], pool2))):
            if reveal >= 1 + 2 * b:
                arrow(fig, x - 0.5, mid, x - 0.1, mid, on)
                stack(fig, x, y0 + 0.35, imgs, 0.75, P['border'])
                label(x + 0.5, y0, 'ConvLSTM', '{} filters {}'.format(nf, ks), fig)
                text(fig, x + 0.5, y0 + 1.5, '{} × {} × {} × {}'.format(t, p, p, c), ha='center', va='bottom',
                     fontsize=8.5, color=P['sub'])
            if reveal >= 2 + 2 * b:
                xp = x + 1.3
                arrow(fig, xp, mid, xp + 0.6, mid, on)
                text(fig, xp + 0.3, mid + 0.1, 'max-pool', ha='center', va='bottom', fontsize=8.5, color=P['sub'])
                text(fig, xp + 0.3, mid - 0.08, '{} × {} × {} × {}'.format(pool[1], pool[2], pool[3], pool[0]),
                     ha='center', va='top', fontsize=8, color=P['sub'])
        if reveal >= 5:
            x = 6.85
            f = A['flat']
            a = box(fig, x, y0 + 0.3, 0.3, 1.1)
            a.imshow(f[:f.size - f.size % 8].reshape(-1, 8), cmap=P['cmap'], aspect='auto',
                     interpolation='nearest')
            text(fig, x + 0.45, mid, '+', ha='center', va='center', fontsize=13, color=P['sub'])
            a2 = fig.add_axes(((x + 0.62) / W, (y0 + 0.3) / H, 0.45 / W, 1.1 / H))
            style_plot(a2)
            a2.plot(s_in, PCS, color=P['pos'], lw=1.4)
            a2.set_xticks([]), a2.set_yticks([])
            label(x + 0.55, y0, 'flatten + S/N', '{} + {} values'.format(f.size, len(s_in)), fig)
        if reveal >= 6:
            x = 8.4
            arrow(fig, x - 0.4, mid, x - 0.06, mid, on)
            a = box(fig, x, y0 + 0.3, 0.3, 1.1)
            a.imshow(A['dense'].reshape(-1, 4), cmap=P['cmap'], aspect='auto', interpolation='nearest')
            label(x + 0.15, y0, 'dense', '{} units'.format(A['dense'].size), fig)
        if reveal >= 7:
            x = 9.15
            arrow(fig, x - 0.4, mid, x - 0.02, mid, on)
            col = P['pos'] if A['score'] >= 0.5 else P['neg']
            rbox(fig, x, mid - 0.42, x + 1.2, mid + 0.42, col, lw=2.0)
            text(fig, x + 0.6, mid + 0.08, '{:.2f}'.format(A['score']), ha='center', va='center', fontsize=17,
                 fontweight='bold', color=col)
            text(fig, x + 0.6, mid - 0.24, 'score', ha='center', va='center', fontsize=9, color=P['sub'])
            label(x + 0.6, y0, 'sigmoid', 'probability of C+', fig)
            text(fig, 10.7, mid, 'vs', ha='center', va='center', fontsize=12, color=P['sub'])
            rbox(fig, 11.0, mid - 0.42, 11.7, mid + 0.42, P['border'])
            text(fig, 11.35, mid + 0.08, '1', ha='center', va='center', fontsize=17, fontweight='bold')
            text(fig, 11.35, mid - 0.24, 'label', ha='center', va='center', fontsize=9, color=P['sub'])

    def picture(e, reveal=7, end=False):
        fig = new_fig(W, H)
        card(fig, 0.15, 0.15, W - 0.15, H - 0.15)
        header(fig, 'untrained network (random weights)' if e == 0 else
               'best epoch ({}) restored, the model kept'.format(best) if end else
               'epoch {} of {}'.format(e, n_ep))
        network(fig, best if end else e, reveal)
        fig.add_artist(plt.Line2D([0.4 / W, (W - 0.4) / W], [4.25 / H, 4.25 / H], color=P['border'], lw=0.8))
        ep = np.arange(1, len(hist['loss']) + 1)
        y0, h = 0.7, 2.55
        # (b) loss and accuracy
        for i, (key, name) in enumerate((('loss', 'Loss'), ('accuracy', 'Accuracy'))):
            a = fig.add_axes((0.75 / W, (y0 + i * 1.4) / H, 3.0 / W, 1.0 / H))
            style_plot(a)
            k = min(e, len(ep))
            a.plot(ep[:k], hist[key][:k], color=P['train'], lw=1.6, label='training')
            a.plot(ep[:k], hist['val_' + key][:k], color=P['neg'], lw=1.8, label='validation')
            a.set_xlim(0.5, n_ep + 0.5)
            a.xaxis.set_major_locator(MaxNLocator(integer=True))
            vals = np.r_[hist[key], hist['val_' + key]]
            a.set_ylim(vals.min() - 0.05 * np.ptp(vals), vals.max() + 0.05 * np.ptp(vals))
            if end:
                a.axvline(best, color=P['accent_text'], lw=1.2, ls='--')
            a.set_ylabel(name, fontsize=10)
            if i == 0:
                a.set_xlabel('epoch', fontsize=10, labelpad=1)
            else:
                a.set_xticklabels([])
                a.legend(fontsize=9, frameon=False, loc='lower right', labelcolor=P['sub'])
        title(fig, 2.25, y0 + h + 0.5, '(b) Loss and accuracy',
              'binary cross-entropy, regime {}, {}'.format(main + 1, span(reg['regime'])))
        # (c) scores of training samples
        j = best if end else e
        a = fig.add_axes((4.55 / W, (y0 + 0.3) / H, 3.0 / W, (h - 0.3) / H))
        style_plot(a)
        a.scatter(sc_p[j], 1 + jit_p, s=14, color=P['pos'], alpha=0.85, lw=0)
        a.scatter(sc_n[j], 0 + jit_n, s=14, color=P['neg'], alpha=0.85, lw=0)
        a.axvline(0.5, color=P['border'], lw=1.0, ls='--')
        a.set_xlim(-0.03, 1.03), a.set_ylim(-0.6, 1.6)
        a.set_yticks([0, 1]), a.set_yticklabels(['C−', 'C+'], fontsize=11)
        a.set_xlabel('score', fontsize=10)
        title(fig, 6.05, y0 + h + 0.5, '(c) Scores of training samples', 'C+ should go to 1, C− to 0')
        # (d) confidence map
        side = 2.7
        a = box(fig, 8.55, y0, side, side)
        show_map(a, fld.crop(final if end else maps[e]), P['cmap'], 0, 1)
        a.set_facecolor(P['card'])
        if end:
            fld.planets(a, 'white')
        title(fig, 8.55 + side / 2, y0 + h + 0.5, '(d) Confidence map',
              'the observation scored at this epoch')
        return to_image(fig)

    frames, durations = [], []
    for r in range(8):      # the network drawn layer by layer, with random weights
        frames.append(picture(0, reveal=r)), durations.append(700)
    durations[-1] = 1800
    for e in range(1, n_ep + 1):
        frames.append(picture(e)), durations.append(800 if e < 4 else 400)
    durations[-1] = 1500
    frames.append(picture(n_ep, end=True)), durations.append(6000)
    save_gif(frames, durations, out)


# ----------------------------------------------------------------------------- Figure 4, inference
def inference_anim(cache_path, out):
    cache = load_cache(cache_path)
    fwhm = cache['fwhm']
    resid = residual(cache)
    fld = Field(cache, resid)
    det, thr = fld.crop(cache['detmap']), fld.crop(cache['thrmap'])
    c = fld.c
    yy, xx = np.indices(det.shape)
    rr = np.hypot(xx - c[0], yy - c[1])
    anns = []   # (sep in lambda/D, F1 curve, threshold, list of thresholds)
    for reg in cache['per_regime']:
        for i, sep in enumerate(reg['regime']):
            anns.append((sep, reg['f1_curves'][i], reg['thresholds'][i], reg['list_thr']))
    anns.sort(key=lambda a: a[0])
    n = len(anns)

    def in_ann(k):
        return (rr < (anns[k][0] + 0.5) * fwhm) & fld.inside if k >= 0 else np.zeros_like(rr, bool)

    def ring(ax, sep):
        for r in (sep - fwhm / 2, sep + fwhm / 2):
            ax.add_patch(Circle(c, r, fill=False, lw=1.3, ec=P['neg']))

    def picture(phase, k, end=False):
        W, H = 12.0, 4.6
        fig = new_fig(W, H)
        card(fig, 0.15, 0.15, W - 0.15, H - 0.15)
        side, y0 = 2.6, 0.55
        xs = (0.45, 3.35, 6.25, 9.15)
        a = box(fig, xs[0], y0, side, side)
        fld.draw(a, resid)
        title(fig, xs[0] + side / 2, y0 + side + 0.62, '(a) Residual image', 'PCA with k = 5 components')
        a = box(fig, xs[1], y0, side, side)
        shown = in_ann(k if phase == 0 else n - 1)
        show_map(a, np.where(shown, det, np.nan), P['cmap'], 0, 1)
        a.set_facecolor(P['card'])
        if phase == 0:
            ring(a, anns[k][0] * fwhm)
        title(fig, xs[1] + side / 2, y0 + side + 0.62, '(b) Confidence map',
              'scored annulus by annulus' if phase == 0 else 'all annuli scored')
        a = fig.add_axes(((xs[2] + 0.45) / W, (y0 + 0.4) / H, (side - 0.45) / W, (side - 0.4) / H))
        style_plot(a)
        a.set_xlim(0, 1), a.set_ylim(0, 1.05)
        a.set_xlabel('threshold', fontsize=10), a.set_ylabel('mean F1', fontsize=10)
        if phase == 1:
            sep, f1, t, lt = anns[k]
            a.plot(lt, f1, color=P['accent_text'], lw=1.8)
            a.axvline(t, color=P['neg'], lw=1.3, ls='--')
            a.text(t, 0.05, ' {:.2f}'.format(t), color=P['neg'], fontsize=10, ha='left')
            sub = 'annulus at {} λ/D, injection–recovery'.format(sep)
        else:
            sub = 'injection–recovery, per annulus'
        title(fig, xs[2] + side / 2, y0 + side + 0.62, '(c) F1-score against threshold', sub)
        a = box(fig, xs[3], y0, side, side)
        done = in_ann(k if phase == 1 else -1)
        show_map(a, np.where(done, thr, np.nan), 'gray', 0, 1)
        a.set_facecolor(P['card'])
        if phase == 1 and not end:
            ring(a, anns[k][0] * fwhm)
        if end:
            fld.planets(a, P['pos'], lw=1.6)
        title(fig, xs[3] + side / 2, y0 + side + 0.62, '(d) Detection map',
              'the {} injected planets circled'.format(len(cache['truth'])) if end else
              'pixels above the F1 threshold')
        return to_image(fig)

    frames, durations = [], []
    for k in range(n):
        frames.append(picture(0, k)), durations.append(900)
    for k in range(n):
        frames.append(picture(1, k)), durations.append(1100)
    frames.append(picture(1, n - 1, end=True)), durations.append(7000)
    save_gif(frames, durations, out)


# ----------------------------------------------------------------------------- main
def main():
    global P
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', required=True, choices=('regimes', 'data', 'training', 'inference'))
    ap.add_argument('--cache', required=True, help='torch cache written by the NA-SODINN run')
    ap.add_argument('--theme', default='light', choices=('light', 'dark'))
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    P = dict(THEMES[args.theme])
    out = args.out or str(FIGURES / (args.part + ('_dark' if args.theme == 'dark' else '') + '.gif'))
    dict(regimes=regimes_anim, data=data_anim, training=training_anim,
         inference=inference_anim)[args.part](args.cache, out)


if __name__ == '__main__':
    main()

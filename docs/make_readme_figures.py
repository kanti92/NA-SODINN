"""
Figures of the README, made on the public tutorial sequence (Exoplanet Imaging Data Challenge,
sph3, five injected companions), for the light and the dark themes of GitHub.

    --part training_set   Figure 1, a GIF: the noise regimes (PCA-pmap), one training set per
                          regime with a C+ and a C- sample, one model per regime.
    --part training       Figure 2, a GIF: the training, epoch by epoch.
    --part inference      Figure 3, a GIF: the confidence map annulus by annulus, then the F1 thresholds.

The training and inference parts read a cache written by a NA-SODINN run on the tutorial
sequence that keeps the weights after every epoch and the inference samples of every annulus
(``--cache``, a torch file with the regimes, the training history, the snapshots, the samples,
the confidence map, the F1 curves and the thresholds).

    python docs/make_readme_figures.py --part training_set --cache regimes.npz --run cache_sph3.pt
    python docs/make_readme_figures.py --part training --cache cache_sph3.pt --theme light
"""

__author__ = 'Carles Cantero'

import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                   # noqa: E402
from matplotlib.colors import to_rgb                              # noqa: E402
import matplotlib.patheffects as pe                               # noqa: E402
from matplotlib.patches import (Circle, FancyArrowPatch, FancyBboxPatch, Patch,  # noqa: E402
                                Rectangle, Wedge)
from matplotlib.ticker import MaxNLocator                         # noqa: E402
from PIL import Image                                             # noqa: E402
from scipy.spatial import cKDTree                                 # noqa: E402
import vip_hci as vip                                             # noqa: E402

REPO = Path(__file__).resolve().parents[1]
TUT = REPO / 'tutorial'
FIGURES = REPO / 'docs' / 'figures'

# Positions (x, y) of the five companions injected in sph3 by the data challenge (ground truth
# published after the challenge)
TRUTH = [(112.78698, 90.3156), (82.785126, 58.758545), (41.0925, 86.27228), (55.45791, 95.71659),
         (129.3782, 82.98782)]
PCS = np.arange(1, 17)          # principal components of the patch sequences
MINSEP, REG_MAX = 2, 14         # field of the example, first and last annulus (lambda/D)
ALPHA = 0.01                    # significance of the normality tests of the PCA-pmap
SHOWN = (1, 3, 5, 7, 9, 11, 13, 16)   # Figure 1: components whose patch is drawn
SEED = 0

THEMES = {  # light for the light theme of GitHub, dark for its dark theme (background #0d1117)
    'light': dict(bg='#ffffff', card='#f6f8fa', border='#d0d7de', text='#1f2328', sub='#59636e',
                  inactive='#a8b0b8', accent='#3b4b63', accent_text='#3b4b63', pos='#0b7fa6',
                  neg='#e8743b', train='#8d96a3', ring='#0b7fa6', cmap='viridis', fade=0.62,
                  spk='#d6336c', bck='#c99a06'),
    'dark': dict(bg='#0d1117', card='#161b22', border='#30363d', text='#e6edf3', sub='#8b949e',
                 inactive='#484f58', accent='#1f6feb', accent_text='#58a6ff', pos='#7fe3ff',
                 neg='#f0883e', train='#8b949e', ring='#7fe3ff', cmap='viridis', fade=0.7,
                 spk='#ff7eb6', bck='#e3b341'),
}
P = dict(THEMES['light'])
DPI = 80


# ----------------------------------------------------------------------------- data
def load_tutorial():
    cube = vip.fits.open_fits(str(TUT / 'cube.fits'), verbose=False)
    angles = vip.fits.open_fits(str(TUT / 'derotation_angles.fits'), verbose=False)
    psf = vip.fits.open_fits(str(TUT / 'psf.fits'), verbose=False)
    pxscale = float(vip.fits.open_fits(str(TUT / 'pixel_scale.fits'), verbose=False))
    psfn, _, fwhm = vip.fm.normalize_psf(psf, size=19, full_output=True, verbose=False)
    return cube, angles, psfn, pxscale, float(fwhm)


def annulus_residuals(cube, angles, fwhm, sep, nproc=3):
    """Annular-PCA residual frames of the annulus at ``sep`` px, one per component of PCS."""
    from joblib import Parallel, delayed
    return np.array(Parallel(n_jobs=nproc)(
        delayed(vip.psfsub.pca_annulus)(cube, angles, int(k), annulus_width=3 * fwhm, r_guess=sep,
                                        imlib='opencv', interpolation='lanczos4') for k in PCS))


def sample(res, x, y, psize, fwhm):
    """Patch sequence (normalised per patch, as the network sees it) and S/N curve of a pixel."""
    half = psize // 2
    patches = np.array([r[y - half:y - half + psize, x - half:x - half + psize] for r in res])
    lo = patches.min(axis=(1, 2), keepdims=True)
    hi = patches.max(axis=(1, 2), keepdims=True)
    patches = (patches - lo) / np.where(hi > lo, hi - lo, 1)
    snr = np.array([vip.metrics.snr(r, (x, y), fwhm, exclude_negative_lobes=False) for r in res])
    return patches, snr


# ----------------------------------------------------------------------------- drawing helpers
def new_fig(w, h):
    fig = plt.figure(figsize=(w, h), dpi=DPI, facecolor=P['bg'])
    return fig


def card(fig, x0, y0, x1, y1):
    W, H = fig.get_size_inches()
    fig.add_artist(FancyBboxPatch((x0 / W, y0 / H), (x1 - x0) / W, (y1 - y0) / H,
                                  boxstyle='round,pad=0,rounding_size=0.012', transform=fig.transFigure,
                                  fc=P['card'], ec=P['border'], lw=1.0, zorder=-5))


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


def style_plot(ax):
    ax.set_facecolor('none')
    for k in ('top', 'right'):
        ax.spines[k].set_visible(False)
    for k in ('bottom', 'left'):
        ax.spines[k].set_color(P['border'])
    ax.tick_params(labelsize=9, colors=P['sub'])
    ax.xaxis.label.set_color(P['sub']), ax.yaxis.label.set_color(P['sub'])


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
    palette = sheet.quantize(colors=221, method=Image.Quantize.MEDIANCUT)
    greys = [int(v) for v in np.linspace(0, 255, 22) for _ in range(3)]
    theme = [int(255 * v) for k in ('bg', 'card', 'border', 'text', 'sub', 'inactive', 'accent',
                                    'accent_text', 'pos', 'neg', 'spk', 'bck') for v in to_rgb(P[k])]
    colours = palette.getpalette()[:3 * 221] + greys + theme
    palette.putpalette(colours + [0] * (768 - len(colours)))
    tree = cKDTree(np.array(palette.getpalette()[:3 * 255], dtype=float).reshape(-1, 3))
    q = []
    for f in frames:
        idx = tree.query(np.asarray(f).reshape(-1, 3).astype(float))[1].astype(np.uint8)
        im = Image.fromarray(idx.reshape(f.height, f.width), mode='P')
        im.putpalette(palette.getpalette())
        q.append(im)
    q[0].save(out, save_all=True, append_images=q[1:], duration=durations, optimize=True,
              **({'loop': 0} if loop else {}))
    print(out, '{:.2f} MB'.format(Path(out).stat().st_size / 1e6), len(frames), 'pictures')


# ----------------------------------------------------------------------------- Figure 1
def regimes_data(cache=None, nproc=8):
    """Noise regimes of the tutorial sequence (PCA-pmap of NA-SODINN) and, for every regime, one
    C+ and one C- sample of its training set, drawn from a fake planet injected in one of its annuli."""
    if cache and Path(cache).exists():
        return dict(np.load(cache))
    import sys
    sys.path.insert(0, str(REPO))
    from nasodinn.estimator_regimes import estimate_regimes
    cube, angles, psfn, pxscale, fwhm = load_tutorial()
    cy, cx = vip.var.frame_center(cube[0])
    np.random.seed(SEED)
    est = estimate_regimes(cube, angles, psfn, [int(PCS[0]), int(PCS[-1]) + 1, 1], alpha=ALPHA,
                           niter=200, minsep=MINSEP, fwhm=fwhm, verbose=False, nproc=nproc)
    est.run()
    ncol = REG_MAX - MINSEP + 1
    spk = {a for r in est.spk_regimes for a in r}
    regimes = [r for r in ([a for a in r if a <= REG_MAX] for r in est.regimes) if r]
    half = int(np.ceil((REG_MAX + 1) * fwhm))
    ic, jc = int(cy), int(cx)

    def crop(im):
        return im[ic - half:ic + half + 1, jc - half:jc + half + 1]

    def full_residual(c):
        return crop(vip.psfsub.pca_annular(c, angles, ncomp=5, fwhm=fwhm, verbose=False, nproc=nproc))

    d = dict(pmap=np.asarray(est.m[-1])[:, :ncol], percent=np.asarray(est.percent[:ncol]), fwhm=fwhm,
             nreg=len(regimes), img=full_residual(cube), psize=int(round(2 * fwhm)))
    tseps = [np.hypot(x - cx, y - cy) / fwhm for x, y in TRUTH]
    grid = np.arange(0, 360, 5)
    for i, r in enumerate(regimes):
        d['reg{}'.format(i)] = np.array(r)
        d['spk{}'.format(i)] = sum(a in spk for a in r) * 2 > len(r)
        # annulus of the demo injection, the central one of the regime away from the real companions
        mid = (r[0] + r[-1]) / 2
        cands = sorted(r, key=lambda a: abs(a - mid))
        ann = next((a for a in cands if min(abs(a - t) for t in tseps) >= 0.55), cands[0])
        sep = ann * fwhm

        def point(th):
            return cx + sep * np.cos(np.radians(th)), cy + sep * np.sin(np.radians(th))

        def dist(th, pts):
            return min(np.hypot(*np.subtract(point(th), p)) for p in pts)

        thp = max(grid, key=lambda th: dist(th, TRUTH))
        thn = max(grid, key=lambda th: min(dist(th, TRUTH), dist(th, [point(thp)])))
        xp, yp = (int(round(v)) for v in point(thp))
        xn, yn = (int(round(v)) for v in point(thn))
        # flux of the injection, the faintest of a geometric grid with S/N >= 3 at the first component
        res0 = annulus_residuals(cube, angles, fwhm, sep)
        std = np.std(res0[0][res0[0] != 0])
        for flux in std * np.geomspace(1, 1000, 31):
            inj = vip.fm.cube_inject_companions(cube, psfn, angles, flevel=flux, plsc=pxscale,
                                                rad_dists=[sep], theta=thp, verbose=False)
            rr = vip.psfsub.pca_annulus(inj, angles, 1, annulus_width=3 * fwhm, r_guess=sep)
            if vip.metrics.snr(rr, (xp, yp), fwhm, exclude_negative_lobes=False) >= 3:
                break
        res = annulus_residuals(inj, angles, fwhm, sep)
        cp, scp = sample(res, xp, yp, d['psize'], fwhm)
        cm, scm = sample(res0, xn, yn, d['psize'], fwhm)
        d.update({k + str(i): v for k, v in dict(
            img=full_residual(inj), cp=cp, scp=scp, cm=cm, scm=scm, ann=ann,
            pos=np.array([xp - jc + half, yp - ic + half]), neg=np.array([xn - jc + half, yn - ic + half])).items()})
        print('regime', r, 'demo annulus', ann, 'flux {:.1f}'.format(flux))
    if cache:
        np.savez(cache, **d)
    return d


def shade(ax, c, a0, a1, fwhm, colour, alpha=0.25):
    """Filled ring covering the annuli a0 to a1 (lambda/D)."""
    r0, r1 = (a0 - 0.5) * fwhm, (a1 + 0.5) * fwhm
    ax.add_patch(Wedge(c, r1, 0, 360, width=r1 - r0, fc=colour, ec='none', alpha=alpha))


def bounds(ax, c, a0, a1, fwhm, colour='white', ls='--', lw=1.0):
    for r in ((a0 - 0.5) * fwhm, (a1 + 0.5) * fwhm):
        ax.add_patch(Circle(c, r, fill=False, ls=ls, lw=lw, ec=colour, alpha=0.9))


def datasets_anim(out, cache=None, run_cache=None):
    d = regimes_data(cache)
    if run_cache:   # number of samples of every training set, from the run of Figures 2 and 3
        for i, reg in enumerate(load_cache(run_cache)['per_regime']):
            d['ncp{}'.format(i)] = int(reg['samples']['n_train'][0] + reg['samples']['n_valid'][0])
    fwhm, psize, nreg = float(d['fwhm']), int(d['psize']), int(d['nreg'])
    regs = [d['reg{}'.format(i)] for i in range(nreg)]
    spk = [bool(d['spk{}'.format(i)]) for i in range(nreg)]
    pmap, percent = d['pmap'], d['percent']
    anns = np.arange(MINSEP, MINSEP + len(percent))
    kind = ['speckle' if p >= 50 else 'background' for p in percent]
    W, H = 12.0, 5.6
    side, ix, iy = 3.7, 0.5, 0.45

    def field(fig, img):
        """(a) the residual image inside the processed field."""
        ax = box(fig, ix, iy, side, side)
        c = ((img.shape[0] - 1) / 2,) * 2
        yy, xx = np.indices(img.shape)
        rr = np.hypot(xx - c[0], yy - c[1])
        inside = (rr >= (MINSEP - 0.5) * fwhm) & (rr <= (REG_MAX + 0.5) * fwhm)
        lo, hi = np.nanmin(np.where(inside, d['img'], np.nan)), np.nanmax(np.where(inside, d['img'], np.nan))
        ax.imshow(np.where(inside, img, np.nan), origin='lower', cmap=P['cmap'], vmin=lo, vmax=hi,
                  interpolation='nearest')
        ax.set_facecolor(P['card'])
        ax.plot(*c, '+', color=P['sub'], ms=8, mew=1.2)
        title(fig, ix + side / 2, iy + side + 0.38, '(a) Residual image',
              'PCA with k = 5 components, field {}–{} λ/D'.format(MINSEP, REG_MAX))
        return ax, c

    def number(ax, c, i, colour='white'):
        r = (regs[i][0] + regs[i][-1]) / 2 * fwhm
        th = np.radians(-50)
        t = ax.text(c[0] + r * np.cos(th), c[1] + r * np.sin(th), str(i + 1), color=colour, fontsize=11,
                    fontweight='bold', ha='center', va='center')
        t.set_path_effects([pe.withStroke(linewidth=2.5, foreground='black')])

    def header(fig, s):
        text(fig, W / 2, H - 0.42, s, ha='center', va='center', fontsize=14, fontweight='bold',
             color=P['accent_text'])

    def legend(a, loc, ncol=1):
        a.legend(ncol=ncol, handles=[Patch(color=P['spk'], label='speckle-dominated'),
                          Patch(color=P['bck'], label='background-dominated')],
                 fontsize=8.5, frameon=False, loc=loc, labelcolor=P['sub'], handlelength=1.0)

    # -- step 1, PCA-pmap annulus by annulus, then the regimes
    def step1(n, grouped=False):
        fig = new_fig(W, H)
        card(fig, 0.15, 0.15, W - 0.15, H - 0.15)
        header(fig, 'Step 1 · noise regimes')
        ax, c = field(fig, d['img'])
        if grouped:
            for i, r in enumerate(regs):
                shade(ax, c, r[0], r[-1], fwhm, P['spk'] if spk[i] else P['bck'])
                bounds(ax, c, r[0], r[-1], fwhm, ls='-', lw=1.1)
                number(ax, c, i)
        else:
            for j in range(n):
                shade(ax, c, anns[j], anns[j], fwhm, P['spk'] if kind[j] == 'speckle' else P['bck'])
            if n < len(anns):
                bounds(ax, c, anns[n], anns[n], fwhm)
        # (b) PCA-pmap
        x0, y0, w, h = 5.25, 0.95, 3.0, 3.0
        a = fig.add_axes((x0 / W, y0 / H, w / W, h / H))
        shown = np.full(pmap.shape, np.nan)
        shown[:, :n] = pmap[:, :n]
        a.imshow(shown, origin='lower', cmap=P['cmap'], aspect='auto', interpolation='nearest',
                 vmin=np.nanmin(pmap), vmax=np.nanmax(pmap),
                 extent=(anns[0] - 0.5, anns[-1] + 0.5, PCS[0] - 0.5, PCS[-1] + 0.5))
        a.set_facecolor(P['bg'])
        kk, jj = np.nonzero(pmap[:, :n] < ALPHA)
        a.scatter(anns[jj], PCS[kk], s=5, color='white', lw=0)
        style_plot(a)
        a.set_xticks(anns[::2]), a.set_yticks([1, 4, 8, 12, 16])
        a.set_xlabel('annulus (λ/D)', fontsize=10, labelpad=1), a.set_ylabel('k', fontsize=10, style='italic')
        title(fig, x0 + w / 2, iy + side + 0.38, '(b) PCA-pmap',
              'normality p-value per annulus and k, dots p < {}'.format(ALPHA))
        # (c) rejection rate
        x0, w = 9.05, 2.6
        a = fig.add_axes((x0 / W, y0 / H, w / W, h / H))
        style_plot(a)
        a.bar(anns[:n], percent[:n], width=0.75,
              color=[P['spk'] if k == 'speckle' else P['bck'] for k in kind[:n]])
        a.axhline(50, color=P['sub'], lw=1.0, ls='--')
        a.set_xlim(anns[0] - 0.6, anns[-1] + 0.6), a.set_ylim(0, 100)
        a.set_xticks(anns[::2])
        a.set_xlabel('annulus (λ/D)', fontsize=10, labelpad=1), a.set_ylabel('k with p < α (%)', fontsize=10)
        legend(a, 'upper right')
        title(fig, x0 + w / 2, iy + side + 0.38, '(c) Rejection rate',
              'above 50 %, speckle-dominated')
        return to_image(fig)

    # -- step 2, one training set per regime
    def step2(i, s):
        fig = new_fig(W, H)
        card(fig, 0.15, 0.15, W - 0.15, H - 0.15)
        header(fig, 'Step 2 · one training set per regime')
        r, col = regs[i], P['spk'] if spk[i] else P['bck']
        ax, c = field(fig, d['img{}'.format(i)])
        shade(ax, c, r[0], r[-1], fwhm, col, alpha=0.18)
        bounds(ax, c, r[0], r[-1], fwhm)
        number(ax, c, i)
        for (x, y), cc in ((d['pos{}'.format(i)], P['pos']), (d['neg{}'.format(i)], P['neg'])):
            ax.add_patch(Rectangle((x - psize / 2, y - psize / 2), psize, psize, fill=False, lw=2.0, ec=cc))
        x0, pw, gap = 4.9, 0.5, 0.06
        span = '{}–{} λ/D'.format(r[0], r[-1]) if len(r) > 1 else '{} λ/D'.format(r[0])
        ncp = d.get('ncp{}'.format(i))
        sub = '{}-dominated, annuli {}'.format('speckle' if spk[i] else 'background', span)
        if ncp is not None:
            sub += ', {} C+ and {} C− samples'.format(int(ncp), int(ncp))
        title(fig, x0, iy + side + 0.38, '(b) Training set {} of {}'.format(i + 1, nreg), sub, ha='left')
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

    # -- step 3, one model per regime
    def step3():
        fig = new_fig(W, H)
        card(fig, 0.15, 0.15, W - 0.15, H - 0.15)
        header(fig, 'Step 3 · one model per regime')
        ax, c = field(fig, d['img'])
        for i, r in enumerate(regs):
            shade(ax, c, r[0], r[-1], fwhm, P['spk'] if spk[i] else P['bck'])
            bounds(ax, c, r[0], r[-1], fwhm, ls='-', lw=1.1)
            number(ax, c, i)
        title(fig, 7.9, iy + side + 0.38, '(b) One network per regime',
              'trained only on the samples of its annuli, and applied only there')
        H0, step = iy + side - 0.45, min(0.95, 3.3 / max(nreg, 1))
        for i, r in enumerate(regs):
            y = H0 - i * step
            span = '{}–{} λ/D'.format(r[0], r[-1]) if len(r) > 1 else '{} λ/D'.format(r[0])
            for x0, x1, s in ((5.0, 8.1, 'training set {}, annuli {}'.format(i + 1, span)),
                              (9.0, 11.4, 'model {}'.format(i + 1))):
                fig.add_artist(FancyBboxPatch((x0 / W, (y - 0.27) / H), (x1 - x0) / W, 0.54 / H,
                                              boxstyle='round,pad=0,rounding_size=0.01', transform=fig.transFigure,
                                              fc=P['bg'], ec=P['spk'] if spk[i] else P['bck'], lw=1.6))
                text(fig, (x0 + x1) / 2, y, s, ha='center', va='center', fontsize=11)
            fig.add_artist(FancyArrowPatch((8.2 / W, y / H), (8.9 / W, y / H), transform=fig.transFigure,
                                           arrowstyle='-|>', mutation_scale=14, color=P['sub'], lw=1.4))
        a = fig.add_axes((5.0 / W, 0.3 / H, 6.4 / W, 0.4 / H))
        a.axis('off')
        legend(a, 'center', ncol=2)
        return to_image(fig)

    frames, durations = [], []
    for n in range(len(anns) + 1):
        frames.append(step1(n)), durations.append(1000 if n == 0 else 350)
    durations[-1] = 1500
    frames.append(step1(len(anns), grouped=True)), durations.append(3500)
    for i in range(nreg):
        for s in range(1, len(SHOWN) // 2 + 1):
            frames.append(step2(i, s)), durations.append(700 if s == 1 else 300)
        durations[-1] = 3500
    frames.append(step3()), durations.append(5000)
    save_gif(frames, durations, out)


# ----------------------------------------------------------------------------- shared by Figures 2 and 3
def load_cache(path):
    import torch
    return torch.load(path, map_location='cpu', weights_only=False)


def make_model(reg, weights=None):
    """The PyTorch network of a regime, with the given weights (random ones, seeded, if None)."""
    import torch
    import sys
    sys.path.insert(0, str(REPO))
    from nasodinn.trainer_torch import nasodinn_net
    torch.manual_seed(SEED)
    model = nasodinn_net(reg['npcs'], reg['patch'])
    if weights is not None:
        model.load_state_dict(weights)
    return model.eval()


def scores(model, mlar, snr):
    return model.predict([mlar, snr], batch_size=1024).ravel()


def show_map(ax, img, cmap, lo=None, hi=None):
    ax.imshow(img, origin='lower', cmap=cmap, vmin=lo, vmax=hi, interpolation='nearest')


def truth_circles(ax, fwhm, colour, lw=1.4):
    for x, y in TRUTH:
        ax.add_patch(Circle((x, y), 1.6 * fwhm, fill=False, lw=lw, ec=colour))


def ring(ax, centre, sep, fwhm, colour, lw=1.3):
    for r in (sep - fwhm / 2, sep + fwhm / 2):
        ax.add_patch(Circle(centre, r, fill=False, lw=lw, ec=colour))


def confidence_map(cache, models):
    """Confidence map of the observation, each annulus scored by the model of its regime."""
    fwhm = cache['fwhm']
    det = np.full(cache['detmap'].shape, np.nan)
    for reg, model in zip(cache['per_regime'], models):
        for sep in reg['regime']:
            s = cache['inference'][sep * fwhm]
            det[s['y'], s['x']] = scores(model, s['mlar'], s['snr'])
    return det


def crop_box(cache, margin=1.0):
    """Square crop around the processed field."""
    fwhm = cache['fwhm']
    rmax = (max(r for reg in cache['per_regime'] for r in reg['regime']) + 0.5 + margin) * fwhm
    n = cache['detmap'].shape[0]
    c = n // 2
    lo, hi = max(int(c - rmax), 0), min(int(c + rmax) + 1, n)
    return lo, hi


# ----------------------------------------------------------------------------- Figure 2
def training_anim(cache_path, out):
    cache = load_cache(cache_path)
    fwhm = cache['fwhm']
    regs = cache['per_regime']
    # the regime shown in (a, b): the one holding most of the injected companions
    cy = cx = cache['detmap'].shape[0] // 2
    seps = [np.hypot(x - cx, y - cy) / fwhm for x, y in TRUTH]
    main = max(range(len(regs)), key=lambda i: sum(min(regs[i]['regime']) - 0.5 <= s <= max(regs[i]['regime']) + 0.5
                                                   for s in seps))
    reg = regs[main]
    n_ep = max(len(r['snapshots']) for r in regs)
    lo, hi = crop_box(cache)

    # scores of the training samples and confidence maps, epoch by epoch (epoch 0 = random weights)
    samp = reg['samples']
    sc_p, sc_n, maps = [], [], []
    for e in range(n_ep + 1):
        models = [make_model(r, None if e == 0 else r['snapshots'][min(e, len(r['snapshots'])) - 1]) for r in regs]
        m = models[main]
        sc_p.append(scores(m, samp['cp'], samp['snr_cp']))
        sc_n.append(scores(m, samp['cm'], samp['snr_cm']))
        maps.append(confidence_map(cache, models)[lo:hi, lo:hi])
    final = np.where(np.isnan(maps[-1]), np.nan, cache['detmap'][lo:hi, lo:hi])
    hist = reg['hist']
    best = int(np.argmax(hist['val_accuracy'])) + 1
    rng = np.random.default_rng(SEED)
    jit_p = rng.uniform(-0.28, 0.28, len(sc_p[0]))
    jit_n = rng.uniform(-0.28, 0.28, len(sc_n[0]))

    def picture(e, end=False):
        W, H = 12.0, 5.6
        fig = new_fig(W, H)
        card(fig, 0.15, 0.15, W - 0.15, H - 0.15)
        label = ('untrained network (random weights)' if e == 0 else
                 'best epoch ({}) restored, the model kept' if end else 'epoch {} of {}'.format(e, n_ep))
        if end:
            label = label.format(best)
        text(fig, W / 2, H - 0.45, label, ha='center', va='center', fontsize=14, fontweight='bold',
             color=P['accent_text'])
        ep = np.arange(1, len(hist['loss']) + 1)
        # (a) loss and accuracy
        y0, h = 0.75, 2.9
        for i, (key, name) in enumerate((('loss', 'Loss'), ('accuracy', 'Accuracy'))):
            a = fig.add_axes((0.75 / W, (y0 + i * 1.6) / H, 3.0 / W, 1.15 / H))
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
        title(fig, 2.25, y0 + h + 0.62, '(a) Loss and accuracy', 'binary cross-entropy, {}–{} λ/D regime'
              .format(reg['regime'][0], reg['regime'][-1]))
        # (b) scores of training samples
        j = e if not end else best
        a = fig.add_axes((4.55 / W, (y0 + 0.3) / H, 3.0 / W, (h - 0.3) / H))
        style_plot(a)
        a.scatter(sc_p[j], 1 + jit_p, s=14, color=P['pos'], alpha=0.85, lw=0)
        a.scatter(sc_n[j], 0 + jit_n, s=14, color=P['neg'], alpha=0.85, lw=0)
        a.axvline(0.5, color=P['border'], lw=1.0, ls='--')
        a.set_xlim(-0.03, 1.03), a.set_ylim(-0.6, 1.6)
        a.set_yticks([0, 1]), a.set_yticklabels(['C−', 'C+'], fontsize=11)
        a.set_xlabel('score (sigmoid output)', fontsize=10)
        title(fig, 6.05, y0 + h + 0.62, '(b) Scores of training samples', 'C+ should go to 1, C− to 0')
        # (c) confidence map
        side = 2.95
        a = box(fig, 8.35, y0 + 0.05, side, side)
        show_map(a, final if end else maps[e], P['cmap'], 0, 1)
        a.set_facecolor(P['card'])
        if end:
            for x, y in TRUTH:
                a.add_patch(Circle((x - lo, y - lo), 1.6 * fwhm, fill=False, lw=1.4, ec='white'))
        title(fig, 8.35 + side / 2, y0 + h + 0.62, '(c) Confidence map of the observation',
              'every pixel scored with the weights of this epoch')
        return to_image(fig)

    frames, durations = [], []
    for e in range(n_ep + 1):
        frames.append(picture(e)), durations.append(1400 if e == 0 else 700 if e < 4 else 350)
    durations[-1] = 1500
    frames.append(picture(n_ep, end=True)), durations.append(6000)
    save_gif(frames, durations, out)


# ----------------------------------------------------------------------------- Figure 3
def inference_anim(cache_path, out):
    cache = load_cache(cache_path)
    fwhm = cache['fwhm']
    lo, hi = crop_box(cache)
    cube, angles, _, _, _ = load_tutorial()
    resid = vip.psfsub.pca_annular(cube, angles, ncomp=5, fwhm=fwhm, verbose=False)[lo:hi, lo:hi]
    det = cache['detmap'][lo:hi, lo:hi]
    thr = cache['thrmap'][lo:hi, lo:hi]
    c = (cache['detmap'].shape[0] // 2 - lo,) * 2
    yy, xx = np.indices(det.shape)
    rr = np.hypot(xx - c[0], yy - c[1])
    anns = []   # (sep in lambda/D, F1 curve, threshold, list of thresholds)
    for reg in cache['per_regime']:
        for i, sep in enumerate(reg['regime']):
            anns.append((sep, reg['f1_curves'][i], reg['thresholds'][i], reg['list_thr']))
    anns.sort(key=lambda a: a[0])
    n = len(anns)

    def in_ann(k):
        return rr < (anns[k][0] + 0.5) * fwhm if k >= 0 else np.zeros_like(rr, bool)

    def picture(phase, k, end=False):
        W, H = 12.0, 4.6
        fig = new_fig(W, H)
        card(fig, 0.15, 0.15, W - 0.15, H - 0.15)
        side, y0 = 2.6, 0.55
        xs = (0.45, 3.35, 6.25, 9.15)
        # (a) residual image
        a = box(fig, xs[0], y0, side, side)
        show_map(a, resid, P['cmap'])
        title(fig, xs[0] + side / 2, y0 + side + 0.62, '(a) Residual image', 'PCA with k = 5 components')
        # (b) confidence map, annulus by annulus
        a = box(fig, xs[1], y0, side, side)
        shown = in_ann(k if phase == 0 else n - 1)
        show_map(a, np.where(shown, det, np.nan), P['cmap'], 0, 1)
        a.set_facecolor(P['card'])
        if phase == 0:
            ring(a, c, anns[k][0] * fwhm, fwhm, P['neg'])
        title(fig, xs[1] + side / 2, y0 + side + 0.62, '(b) Confidence map',
              'scored annulus by annulus' if phase == 0 else 'all annuli scored')
        # (c) F1 curve of the annulus being thresholded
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
        # (d) binary detection map
        a = box(fig, xs[3], y0, side, side)
        done = in_ann(k if phase == 1 else -1)
        show_map(a, np.where(done, thr, np.nan), 'gray', 0, 1)
        a.set_facecolor(P['card'])
        if phase == 1 and not end:
            ring(a, c, anns[k][0] * fwhm, fwhm, P['neg'])
        if end:
            for x, y in TRUTH:
                a.add_patch(Circle((x - lo, y - lo), 1.6 * fwhm, fill=False, lw=1.6, ec=P['pos']))
        title(fig, xs[3] + side / 2, y0 + side + 0.62, '(d) Detection map',
              'the five injected companions circled' if end else 'pixels above the F1 threshold')
        return to_image(fig)

    frames, durations = [], []
    for k in range(n):
        frames.append(picture(0, k)), durations.append(900 if k < 2 else 300)
    for k in range(n):
        frames.append(picture(1, k)), durations.append(1100 if k < 2 else 450)
    frames.append(picture(1, n - 1, end=True)), durations.append(7000)
    save_gif(frames, durations, out)


# ----------------------------------------------------------------------------- main
def main():
    global P, DPI
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='training_set', choices=('training_set', 'training', 'inference'))
    ap.add_argument('--theme', default='light', choices=('light', 'dark'))
    ap.add_argument('--cache', default=None)
    ap.add_argument('--run', default=None, help='cache of the run, for the sizes of the training sets')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    P = dict(THEMES[args.theme])
    suffix = '_dark' if args.theme == 'dark' else ''
    out = args.out or str(FIGURES / (args.part + suffix + '.gif'))
    if args.part == 'training_set':
        DPI = 110
        datasets_anim(out, args.cache, args.run)
    elif args.part == 'training':
        DPI = 110
        training_anim(args.cache, out)
    else:
        DPI = 110
        inference_anim(args.cache, out)


if __name__ == '__main__':
    main()

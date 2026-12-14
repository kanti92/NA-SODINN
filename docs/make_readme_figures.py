"""
Figures of the README, made on the public tutorial sequence (Exoplanet Imaging Data Challenge,
sph3, five injected companions), for the light and the dark themes of GitHub.

    --part training_set   Figure 1, a still PNG: one annulus, a C+ and a C- sample.
    --part training       Figure 2, a GIF: the training, epoch by epoch.
    --part inference      Figure 3, a GIF: the confidence map annulus by annulus, then the F1 thresholds.

The training and inference parts read a cache written by a NA-SODINN run on the tutorial
sequence that keeps the weights after every epoch and the inference samples of every annulus
(``--cache``, a torch file with the regimes, the training history, the snapshots, the samples,
the confidence map, the F1 curves and the thresholds).

    python docs/make_readme_figures.py --part training_set --theme dark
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
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle  # noqa: E402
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
SEP_FD, THETA = 15, 150         # Figure 1: annulus (lambda/D) and angle (deg) of the injection
SHOWN = (1, 3, 5, 7, 9, 11, 13, 16)   # Figure 1: components whose patch is drawn
SEED = 0

THEMES = {  # light for the light theme of GitHub, dark for its dark theme (background #0d1117)
    'light': dict(bg='#ffffff', card='#f6f8fa', border='#d0d7de', text='#1f2328', sub='#59636e',
                  inactive='#a8b0b8', accent='#3b4b63', accent_text='#3b4b63', pos='#0b7fa6',
                  neg='#e8743b', train='#8d96a3', ring='#0b7fa6', cmap='viridis', fade=0.62),
    'dark': dict(bg='#0d1117', card='#161b22', border='#30363d', text='#e6edf3', sub='#8b949e',
                 inactive='#484f58', accent='#1f6feb', accent_text='#58a6ff', pos='#7fe3ff',
                 neg='#f0883e', train='#8b949e', ring='#7fe3ff', cmap='viridis', fade=0.7),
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
    palette = sheet.quantize(colors=223, method=Image.Quantize.MEDIANCUT)
    greys = [int(v) for v in np.linspace(0, 255, 22) for _ in range(3)]
    theme = [int(255 * v) for k in ('bg', 'card', 'border', 'text', 'sub', 'inactive', 'accent',
                                    'accent_text', 'pos', 'neg') for v in to_rgb(P[k])]
    colours = palette.getpalette()[:3 * 223] + greys + theme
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
def training_set(out, cache=None):
    if cache and Path(cache).exists():
        return draw_training_set(out, **dict(np.load(cache)))
    cube, angles, psfn, pxscale, fwhm = load_tutorial()
    sep = SEP_FD * fwhm
    psize = int(round(2 * fwhm))
    cy, cx = vip.var.frame_center(cube[0])
    xp = int(round(cx + sep * np.cos(np.radians(THETA))))
    yp = int(round(cy + sep * np.sin(np.radians(THETA))))
    xn = int(round(cx + sep * np.cos(np.radians(THETA + 125))))
    yn = int(round(cy + sep * np.sin(np.radians(THETA + 125))))
    # flux of the injection, the faintest of a geometric grid with S/N >= 3 at the first component
    res0 = annulus_residuals(cube, angles, fwhm, sep)
    std = np.std(res0[0][res0[0] != 0])
    for flux in std * np.geomspace(1, 1000, 31):
        inj = vip.fm.cube_inject_companions(cube, psfn, angles, flevel=flux, plsc=pxscale,
                                            rad_dists=[sep], theta=THETA, verbose=False)
        r = vip.psfsub.pca_annulus(inj, angles, 1, annulus_width=3 * fwhm, r_guess=sep)
        if vip.metrics.snr(r, (xp, yp), fwhm, exclude_negative_lobes=False) >= 3:
            break
    res = annulus_residuals(inj, angles, fwhm, sep)
    cp, scp = sample(res, xp, yp, psize, fwhm)
    cm, scm = sample(res0, xn, yn, psize, fwhm)

    k5 = list(PCS).index(5)
    half = int(sep + 2.2 * fwhm)
    img = res[k5][int(cy) - half:int(cy) + half + 1, int(cx) - half:int(cx) + half + 1]
    data = dict(img=img, cp=cp, scp=scp, cm=cm, scm=scm, sep=sep, fwhm=fwhm, psize=psize,
                pos=np.array([xp - cx + half, yp - cy + half]), neg=np.array([xn - cx + half, yn - cy + half]))
    if cache:
        np.savez(cache, **data)
    draw_training_set(out, **data)


def draw_training_set(out, img, cp, scp, cm, scm, sep, fwhm, psize, pos, neg):
    sep, fwhm, psize = float(sep), float(fwhm), int(psize)
    W, H = 12.0, 5.3
    fig = new_fig(W, H)
    card(fig, 0.15, 0.15, W - 0.15, H - 0.15)
    # (a) residual image of the annulus at k = 5
    side = 3.7
    ax = box(fig, 0.5, 0.45, side, side)
    ax.imshow(img, origin='lower', cmap=P['cmap'], interpolation='nearest')
    half = (img.shape[0] - 1) / 2
    for r in (sep - fwhm / 2, sep + fwhm / 2):
        ax.add_patch(Circle((half, half), r, fill=False, ls='--', lw=1.0, ec='white', alpha=0.8))
    for (x, y), col in ((pos, P['pos']), (neg, P['neg'])):
        ax.add_patch(Rectangle((x - psize / 2, y - psize / 2), psize, psize, fill=False, lw=2.0, ec=col))
    ax.plot(half, half, '+', color='white', ms=8, mew=1.2)
    title(fig, 0.5 + side / 2, 0.45 + side + 0.38, '(a) Residual image of one annulus',
          'after PCA with k = 5 components, star at the cross')
    # (b, c) the two samples
    x0, pw, gap = 4.6, 0.5, 0.06
    text(fig, x0, H - 0.5, 'Network input, {} patches of {} \u00d7 {} px (one per number of components k, {} drawn) '
         'and the S/N curve'.format(len(PCS), psize, psize, len(SHOWN)),
         ha='left', va='center', fontsize=9.8, color=P['sub'])
    for row, (name, sub, patches, snr, col) in enumerate((
            ('(b) C+ sample, label 1', 'a fake planet injected in the observation', cp, scp, P['pos']),
            ('(c) C\u2212 sample, label 0', 'a noise-only pixel of the same annulus', cm, scm, P['neg']))):
        y = 2.85 - row * 2.2
        title(fig, x0, y + pw + 0.62, name, sub, ha='left')
        for j, k in enumerate(SHOWN):
            a = box(fig, x0 + j * (pw + gap), y, pw, pw)
            a.imshow(patches[list(PCS).index(k)], origin='lower', cmap=P['cmap'], interpolation='nearest')
            for s in a.spines.values():
                s.set_color(col), s.set_linewidth(1.4)
            text(fig, x0 + j * (pw + gap) + pw / 2, y - 0.07, str(k), ha='center', va='top',
                 fontsize=9.5, color=P['sub'])
        text(fig, x0 - 0.12, y - 0.07, 'k', ha='right', va='top', fontsize=9.5, color=P['sub'],
             style='italic')
        a = fig.add_axes(((x0 + 8 * (pw + gap) + 0.5) / W, (y - 0.02) / H, 1.95 / W, (pw + 0.45) / H))
        style_plot(a)
        a.plot(PCS, snr, color=col, lw=1.8, marker='o', ms=3)
        a.axhline(0, color=P['border'], lw=0.8)
        a.set_xticks([1, 8, 16]), a.set_xlabel('k', fontsize=9.5, labelpad=0, style='italic')
        a.set_ylabel('S/N', fontsize=9.5, labelpad=2)
    im = to_image(fig)
    im.save(out, optimize=True)
    print(out, im.size)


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
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    P = dict(THEMES[args.theme])
    suffix = '_dark' if args.theme == 'dark' else ''
    ext = '.png' if args.part == 'training_set' else '.gif'
    out = args.out or str(FIGURES / (args.part + suffix + ext))
    if args.part == 'training_set':
        DPI = 160
        training_set(out, args.cache)
    elif args.part == 'training':
        DPI = 110
        training_anim(args.cache, out)
    else:
        DPI = 110
        inference_anim(args.cache, out)


if __name__ == '__main__':
    main()

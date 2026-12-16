"""Figures 7 and 8 of the README, the published results in the card style of Figs. 2 to 6.

The two paper figures (results_2023.png, detection_maps_2026.png) are drawn on white. Each pixel is split into a
foreground colour and an opacity over white ("colour to alpha"), the near-black foreground (text, axes) is given the
text colour of the theme, large solid regions (the black detection maps, the filled bars) are kept as they are, and the
result is laid on the card of the theme, with the numbered title of the other figures.

    python docs/make_results_figures.py --theme dark
    python docs/make_results_figures.py --theme light
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent / 'figures'
THEMES = {
    'light': dict(bg='#ffffff', card='#f6f8fa', border='#d0d7de', text='#1f2328', sub='#59636e',
                  accent_text='#3b4b63'),
    'dark': dict(bg='#0d1117', card='#161b22', border='#30363d', text='#e6edf3', sub='#8b949e',
                 accent_text='#58a6ff'),
}
FIGURES = (  # source, output stem, number, title, state on the right, crops (x0, x1, y0, y1) set side by side
    ('results_2023.png', 'published_2023', '7', 'Published results', 'Cantero et al. 2023', None),
    # the confidence maps only, HR 8799 and Smethells 20 in one row, without the binary maps
    ('detection_maps_2026.png', 'published_2026_conf', '8', 'Published results', 'Cantero et al. 2026',
     ((0, 1180, 18, 662), (0, 1180, 695, 1334))),
)
W = 15.6  # inches, as Figs. 2 and 3


def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) / 255


def recolour(img, P):
    """The white-background figure redrawn on the card of the theme."""
    c = img.astype(float) / 255
    alpha = 1 - c.min(axis=2)  # colour to alpha over white
    a = np.maximum(alpha, 1e-6)[..., None]
    fg = np.clip((c - (1 - a)) / a, 0, 1)
    chroma = c.max(axis=2) - c.min(axis=2)
    grey = c.mean(axis=2)
    # large solid regions keep their colour at full opacity (black maps, filled bars, colour maps)
    solid_dark = ndimage.binary_opening((grey < 0.25) & (chroma < 0.1), structure=np.ones((9, 9)))
    solid_colour = ndimage.binary_opening((chroma > 0.08) & (grey < 0.97), structure=np.ones((7, 7)))
    solid = ndimage.binary_dilation(solid_dark | solid_colour, iterations=1)
    # thin near-black strokes, text and axes, take the text colour of the theme
    dark_fg = (fg.max(axis=2) - fg.min(axis=2) < 0.15) & (fg.mean(axis=2) < 0.5) & ~solid
    fg[dark_fg] = rgb(P['text'])
    out = a * fg + (1 - a) * rgb(P['card'])
    if P['card'] == THEMES['dark']['card']:  # coloured lines keep their own colour, the darkest ones lifted
        line = ~solid & ~dark_fg & (chroma > 0.12) & (grey < 0.93)
        lum = c @ np.array([0.2126, 0.7152, 0.0722])
        t = np.clip((0.5 - lum) / (1 - lum + 1e-6), 0, 1)[..., None]
        out = np.where(line[..., None], c + (1 - c) * t, out)
    out[solid] = c[solid]
    return out


def make(src, stem, number, title, state, crops, theme):
    P = THEMES[theme]
    img = np.asarray(Image.open(HERE / src).convert('RGB'))
    if crops:
        parts = [img[y0:y1, x0:x1] for x0, x1, y0, y1 in crops]
        h = max(q.shape[0] for q in parts)
        parts = [np.pad(q, ((0, h - q.shape[0]), (0, 0), (0, 0)), constant_values=255) for q in parts]
        gap = np.full((h, 60, 3), 255, np.uint8)
        img = np.concatenate([parts[0]] + [x for q in parts[1:] for x in (gap, q)], axis=1)
    pic = recolour(img, P)
    h_img = W * 0.94 * img.shape[0] / img.shape[1]
    top = 1.0
    H = h_img + top + 0.35
    fig = plt.figure(figsize=(W, H), dpi=img.shape[1] / (W * 0.94), facecolor=P['bg'])
    fig.add_artist(FancyBboxPatch((0.15 / W, 0.15 / H), (W - 0.3) / W, (H - 0.3) / H,
                                  boxstyle='round,pad=0,rounding_size=0.012', transform=fig.transFigure,
                                  fc=P['card'], ec=P['border'], lw=1.0, zorder=-5))
    ax = fig.add_axes((0.03, 0.2 / H, 0.94, h_img / H))
    ax.imshow(pic, interpolation='lanczos'), ax.axis('off')
    badge = fig.add_axes((0, 0, 1, 1), zorder=3)
    badge.set_xlim(0, W), badge.set_ylim(0, H), badge.set_aspect('equal'), badge.axis('off')
    badge.add_patch(Circle((0.5, H - 0.5), 0.16, color='#1f6feb'))
    badge.text(0.5, H - 0.5, number, fontsize=17, fontweight='bold', ha='center', va='center', color='white')
    badge.text(0.79, H - 0.5, title, fontsize=21, fontweight='bold', ha='left', va='center', color=P['text'])
    badge.text(W - 0.45, H - 0.5, state, fontsize=11 * 0.85 * 1.3, fontweight='bold', ha='right', va='center',
               color=P['accent_text'])
    out = HERE / '{}{}.png'.format(stem, '_dark' if theme == 'dark' else '')
    fig.savefig(out, facecolor=P['bg'])
    plt.close(fig)
    print(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--theme', choices=('light', 'dark'), default='light')
    args = parser.parse_args()
    for f in FIGURES:
        make(*f, args.theme)

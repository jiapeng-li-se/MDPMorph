"""Plot externally supplied relative improvements in percent."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize

OUT = Path(__file__).resolve().parent
ENVIRONMENTS = ['CartPole', 'LunarLander', 'BipedalWalker', 'Highway-Parking',
                'HalfCheetah', 'FetchReachDense']
MRS = ['MR1.1', 'MR1.2', 'MR1.3', 'MR2', 'MR3.1', 'MR3.2', 'MR3.3', 'MR4', 'MR5']
METRICS = ['NETP', 'TFF', 'IFF', 'CPU time']
# Palette reconstructed from the supplied reference image's colorbar:
# muted dusty rose -> neutral light gray -> muted teal.
CMAP = LinearSegmentedColormap.from_list(
    'reference_diverging', ['#d9b5ae', '#eeeeee', '#49a39c'], N=256)
CMAP.set_under('#d9b5ae')
CMAP.set_over('#49a39c')
# Keep the reference's symmetric scale, including its tick interval.
# Values outside this range use the endpoint color; labels remain unclipped.
NORM = Normalize(vmin=-80, vmax=80, clip=False)

mpl.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'axes.unicode_minus': True,
    'figure.facecolor': 'white',
    'savefig.facecolor': 'white',
})


def plot_heatmap(rows, values, stem, note):
    n = len(rows)
    # Match the reference: rectangular grid, top column labels, right colorbar.
    # Preserve cell geometry across the two figures.
    width, height = 7.2, 1.05 + n * 0.54
    fig = plt.figure(figsize=(width, height))
    left = 1.53 / width
    bottom = 0.51 / height
    grid_width = 4.32 / width
    grid_height = n * 0.54 / height
    ax = fig.add_axes([left, bottom, grid_width, grid_height])
    cax = fig.add_axes([(1.53 + 4.32 + 0.35) / width, bottom,
                        0.18 / width, grid_height])

    mesh = ax.pcolormesh(np.arange(5), np.arange(n + 1), values,
                         cmap=CMAP, norm=NORM, edgecolors='white',
                         linewidth=1.15, shading='flat', antialiased=True)
    ax.set_xlim(0, 4)
    ax.set_ylim(n, 0)
    ax.set_xticks(np.arange(4) + .5, labels=METRICS)
    ax.set_yticks(np.arange(n) + .5, labels=rows)
    ax.xaxis.tick_top()
    ax.tick_params(axis='both', which='both', length=0, pad=4)
    for label in ax.get_xticklabels():
        label.set_fontweight('bold')
        label.set_fontsize(10)
    for label in ax.get_yticklabels():
        label.set_fontsize(9.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title('SA-TCG vs. SA-TCG†', fontsize=12, fontweight='bold', pad=19)

    for i, row in enumerate(values):
        for j, val in enumerate(row):
            # White on saturated teal, dark charcoal otherwise, as in reference.
            color = 'white' if val >= 52 else '#23383c'
            label = f'{val:+.1f}%' if val != 0 else '0.0%'
            ax.text(j + .5, i + .5, label, ha='center', va='center',
                    fontsize=9.5, fontweight='bold', color=color)

    cbar = fig.colorbar(mesh, cax=cax, ticks=np.arange(-80, 81, 20),
                        extend='neither')
    cbar.ax.tick_params(labelsize=9, length=3, width=0.65)
    cbar.outline.set_linewidth(0.7)
    cbar.set_label('Relative improvement (%)', fontsize=10, fontweight='bold', labelpad=9)
    fig.savefig(OUT / f'{stem}.pdf', format='pdf', bbox_inches='tight', pad_inches=.08)
    fig.savefig(OUT / f'{stem}.png', dpi=300, bbox_inches='tight', pad_inches=.08)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('environment_csv', type=Path)
    parser.add_argument('mr_csv', type=Path)
    args = parser.parse_args()
    for path, labels, stem in [(args.environment_csv, ENVIRONMENTS, 'figure3_sa_tcg_environment'),
                               (args.mr_csv, MRS, 'figure4_sa_tcg_mr')]:
        values = np.loadtxt(path, delimiter=',')
        if values.shape != (len(labels), len(METRICS)):
            parser.error(f'{path} must have {len(labels)} rows and four columns')
        plot_heatmap(labels, values, stem, '')

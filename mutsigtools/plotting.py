import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import numpy as np
import pandas
from sklearn.decomposition import PCA, KernelPCA
from sklearn.metrics.pairwise import chi2_kernel

import seaborn as sns

from . import mutsig

make_palette = lambda cnts, colors: sum([[c]*cnt for cnt, c in
                                         zip(cnts, colors)], [])

TRI_SBS_NAMES = ['C > A', 'C > G', 'C > T', 'T > A', 'T > C', 'T > G']
TRI_SBS_COLORS = ['b', 'k', 'r', '.5', 'g', 'm']
TRI_SBS_TYPE_COUNTS = [16] * 6
TRI_SBS_PALETTE =  make_palette(TRI_SBS_TYPE_COUNTS, TRI_SBS_COLORS)

DBS_NAMES = ['AC > NN', 'AT > NN', 'CC > NN', 'CG > NN', 'CT > NN',
             'GC > NN', 'TA > NN', 'TC > NN', 'TG > NN', 'TT > NN']
DBS_COLORS = np.array([[151,195,220], [27, 99, 164],
                       [165, 219, 120], [44, 146, 34],
                       [248, 133, 135], [217, 0, 22],
                       [250, 178, 93], [248, 106, 9],
                       [190, 160, 204], [86, 40, 136]]) / 255
DBS_TYPE_COUNTS = [9, 6, 9, 6, 9, 6, 6, 9, 9, 9]
DBS_PALETTE = make_palette(DBS_TYPE_COUNTS, DBS_COLORS)

INDEL_NAMES = ['C del', 'T del', 'C in', 'T in',
               '2bp del', '3bp del', '4bp del', '5+bp del',
               '2db in', '3bp in', '4bp in', '5+bp in',
               '', '', 'mh del', '']
INDEL_COLORS = np.array(
    [[250, 177, 92], [248, 107, 9], [162, 217, 120], [46, 147, 35],
     [252, 189, 167], [249, 117, 87], [235, 45, 39], [171, 0, 21],
     [198, 217, 239], [131, 184, 215], [60, 133, 189], [23, 78, 154],
     [219, 218, 235], [167, 166, 207], [115, 109, 175], [78, 43, 137]]) / 255
INDEL_TYPE_COUNTS = [6] * 12 + [1,2,3,5]
INDEL_PALETTE = make_palette(INDEL_TYPE_COUNTS, INDEL_COLORS)


def _get_subst_type_plotting_info(subst_type=None):
    if subst_type is None or subst_type == 'SBS':
        return (TRI_SBS_NAMES, TRI_SBS_COLORS, TRI_SBS_TYPE_COUNTS,
                TRI_SBS_PALETTE)
    elif subst_type == 'DBS':
        return DBS_NAMES, DBS_COLORS, DBS_TYPE_COUNTS, DBS_PALETTE
    elif subst_type == 'INDEL':
        return INDEL_NAMES, INDEL_COLORS, INDEL_TYPE_COUNTS, INDEL_PALETTE
    else:
        raise ValueError('invalid substitution type "{}"'.format(subst_type))


def _add_substitution_types_to_plot(subst_type=None, ax=None):
    if ax is None:
        ax = plt.gca()
    names, colors, counts, _ = _get_subst_type_plotting_info(subst_type)
    ymin, ymax = ax.get_ylim()
    shift = .05*(ymax - ymin)
    ax.set_ylim(bottom=ymin-3*shift)
    inds = np.cumsum([0] + counts)
    for i, (sub, c) in enumerate(zip(names, colors)):
        ax.plot([inds[i], inds[i+1]-1], [ymin-shift, ymin-shift], c=c,
                linewidth=6)
        ax.text((inds[i] + inds[i+1])/2, ymin-2.5*shift, sub, fontsize=14,
                horizontalalignment='center')


def _plot_mutsig_simple(sig, subst_type=None, ax=None, ylim=None):
    if ax is None:
        ax = plt.gca()
    # for j, c in enumerate(TRI_SBS_COLORS):
    #     inds = range(16*j,16*(j+1))
    #     ax.stem(inds,sig[inds], linefmt=c, markerfmt='None', basefmt='None')
    names, colors, counts, palette = _get_subst_type_plotting_info(subst_type)
    sns.barplot(x=list(range(sig.size)), y=sig, ax=ax, palette=palette, ci=None,
                alpha=.5)
    ax.get_xaxis().set_visible(False)
    if ylim is not None:
        plt.ylim(ylim)
    _add_substitution_types_to_plot(subst_type, ax)


def plot_mutsig(sig_samples, subst_type=None, simple=False, ax=None, ylim=None,
                include_labels=True):
    if simple:
        _plot_mutsig_simple(np.mean(sig_samples, axis=1), subst_type, ax, ylim)
        return
    if sig_samples.ndim < 2:
        _plot_mutsig_simple(sig_samples, subst_type, ax, ylim)
        return
    if ax is None:
        ax = plt.gca()
    names, colors, counts, palette = _get_subst_type_plotting_info(subst_type)
    ci_data = np.percentile(sig_samples.T, [0, 5, 50, 95, 100], axis=0)
    ci_df = pandas.DataFrame(ci_data) #, columns=names)
    # print(ci_df)
    # if subst_type in [None, 'SBS']:
    #     ci_df.column_names = mutsig.construct_substitution_types() * 6
    #sns.barplot(data=df, ci='sd', orient='h', ax=ax)
    sns.barplot(data=sig_samples.T, ax=ax, ci=None, palette=palette, orient='v',
                alpha=.5)
    g = sns.boxplot(data=ci_df, whis=[50,50], showfliers=False, orient='v',
                    ax=ax, linewidth=0, palette=palette)
    if ylim is not None:
        ax.set_ylim(ylim)
    if include_labels:
        g.set_xticklabels(g.get_xticklabels(), fontdict=dict(fontsize=10),
                          rotation=90, family='monospace')
    else:
        g.set_xticklabels([])
        ax.get_xaxis().set_visible(False)
        _add_substitution_types_to_plot(subst_type, ax)


def plot_mutsig_grid(sig_samples, sig_names=None, subst_type=None,
                     save_path=None, col_size=15, row_size=6, n_cols=1,
                     normalize=False, include_labels=False, title=None,
                     pages=False):
    if normalize:
        sig_samples = sig_samples / np.sum(sig_samples, axis=1, keepdims=True)
    if pages:
        _plot_mutsig_grid_pages(sig_samples, sig_names, subst_type,
                                save_path, col_size, row_size, n_cols,
                                include_labels)
    else:
        _plot_mutsig_grid(sig_samples, sig_names, subst_type,
                          save_path, col_size, row_size, n_cols,
                          include_labels, title)


def _plot_mutsig_grid(sig_samples, sig_names, subst_type, save_path,
                      col_size, row_size, n_cols, include_labels, title):
    # sig_samples is n_signatures x n_substitutions [x n_monte_carlo_samples]
    n_sigs = sig_samples.shape[0]
    n_rows = (n_sigs + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(col_size*n_cols, row_size*n_rows),
                             sharey=False, sharex=False, squeeze=False)
    for i in range(n_sigs):
        rind = int(i / n_cols)
        cind = int(i % n_cols)
        # axes[rind, cind].set_ylim([0, np.max(sig_samples)])
        plot_mutsig(sig_samples[i], subst_type=subst_type, ax=axes[rind, cind],
                    include_labels=include_labels)
        if sig_names is None:
            axes[rind, cind].set_title('New Signature {}'.format(i+1))
        else:
            axes[rind, cind].set_title(sig_names[i])
    for col in range(cind+1, n_cols):
        axes[rind,col].set_axis_off()
    if title is not None:
        plt.suptitle(title)
        # plt.subplots_adjust(top=max(.9, 1. - 1.75/(row_size*n_rows)))
    sns.despine()
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show(block=False)


def _plot_mutsig_grid_pages(sig_samples, sig_names, subst_type, save_path,
                            col_size, row_size, n_cols, include_labels):
    # sig_samples is n_signatures x n_substitutions [x n_monte_carlo_samples]
    if save_path is None:
        raise ValueError('must provide save_path')
    n_sigs = sig_samples.shape[0]
    n_rows = (n_sigs + n_cols - 1) // n_cols
    with PdfPages(save_path) as pdf:
        for rind in range(n_rows):
            fig, axes = plt.subplots(1, n_cols,
                                     figsize=(col_size*n_cols, row_size),
                                     sharey=False, sharex=False, squeeze=False)
            for cind in range(n_cols):
                sig_ind = rind*n_cols + cind
                ax = axes[0, cind]
                if sig_ind < n_sigs:
                    plot_mutsig(sig_samples[sig_ind], subst_type=subst_type,
                                ax=ax, include_labels=include_labels)
                    if sig_names is None:
                        ax.set_title('New Signature {}'.format(sig_ind+1))
                    else:
                        ax.set_title(sig_names[sig_ind])
                else:
                    ax.set_axis_off()
            sns.despine()
            plt.tight_layout()
            pdf.savefig(box_inches='tight')
            plt.show(block=False)
            plt.close()


def plot_mutsig_comparison(sigs_lists, names_lists, subst_type=None,
                           save_path=None, col_size=15, row_size=6,
                           include_labels=False, title=None, pages=False):
    if len(sigs_lists) == 0:
        raise ValueError('sigs_lists cannot be empty')
    if len(sigs_lists) != len(names_lists):
        raise ValueError('lengths of sigs_lists and names_lists must be equal')
    if pages:
        _plot_mutsig_comparison_pages(sigs_lists, names_lists, subst_type,
                                      save_path, col_size, row_size,
                                      include_labels)
    else:
        _plot_mutsig_comparison(sigs_lists, names_lists, subst_type,
                                save_path, col_size, row_size,
                                include_labels, title)


def _plot_mutsig_comparison(sigs_lists, names_lists, subst_type, save_path,
                            col_size, row_size, include_labels, title):
    n_cols = len(sigs_lists)
    n_rows = len(sigs_lists[0])
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(col_size*n_cols, row_size*n_rows),
                             sharey=False, sharex=True, squeeze=False)
    for cind, sigs_list in enumerate(sigs_lists):
        for rind, sig in enumerate(sigs_list):
            plot_mutsig(sig, subst_type=subst_type, ax=axes[rind, cind],
                        include_labels=include_labels)
            axes[rind, cind].set_title(names_lists[cind][rind])
    sns.despine()
    if title is not None:
        plt.suptitle(title)
        #plt.subplots_adjust(top=max(.9, 1. - 1.75/(row_size*n_rows)))
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show(block=False)


def _plot_mutsig_comparison_pages(sigs_lists, names_lists, subst_type,
                                  save_path, col_size, row_size,
                                  include_labels):
    if save_path is None:
        raise ValueError('must provide save_path')
    n_cols = len(sigs_lists)
    n_rows = len(sigs_lists[0])
    with PdfPages(save_path) as pdf:
        for rind in range(n_rows):
            fig, axes = plt.subplots(1, n_cols,
                                     figsize=(col_size*n_cols, row_size),
                                     sharey=False, sharex=True, squeeze=False)
            for cind, sigs_list in enumerate(sigs_lists):
                sig = sigs_list[rind]
                ax = axes[0, cind]
                plot_mutsig(sig, subst_type=subst_type, ax=ax,
                            include_labels=include_labels)
                ax.set_title(names_lists[cind][rind])
            sns.despine()
            plt.tight_layout()
            pdf.savefig(box_inches='tight')
            plt.show(block=False)
            plt.close()


## Plot Matching Mutational Signatures

def plot_mutsig_matches(matches, errors, sigs, sig_names, pool, pool_names,
                        subst_type=None, save_path=None, pages=False):
    top = errors.shape[1]
    sigs_lists = [sigs] + [pool[matches[:,j]] for j in range(top)]
    names_lists = [sig_names] + [['{} ({:.2f})'.format(pool_names[m], e)
                                  for m, e in zip(m_list, e_list)]
                                    for m_list, e_list in zip(matches.T, errors.T)]
    plot_mutsig_comparison(sigs_lists, names_lists, subst_type=subst_type,
                           #title='Comparison of Best Signature Matches',
                           save_path=save_path, pages=pages)


def plot_mutsig_matches_scatter(matches, errors, sigs, sig_names,
                                pool, pool_names, subst_type=None,
                                save_path=None,
                                title=None, #'Comparison of Best Signature Matches',
                                pages=False):
    if sigs.ndim != 3:
        raise ValueError('Only signatures with multiple samples are supported')
    if pages:
        _plot_mutsig_matches_scatter_pages(matches, errors, sigs, sig_names,
                                           pool, pool_names, subst_type,
                                           save_path)
    else:
        _plot_mutsig_matches_scatter(matches, errors, sigs, sig_names,
                                     pool, pool_names, subst_type,
                                     save_path, title)


def _plot_mutsig_matches_scatter(matches, errors, sigs, sig_names,
                                 pool, pool_names, subst_type, save_path,
                                 title):
    top = errors.shape[1]
    num_sigs = len(sig_names)
    names, colors, counts, _ = _get_subst_type_plotting_info(subst_type)
    inds = np.cumsum([0] + counts)
    row_size = 5.25
    col_size = 6
    fig, axes = plt.subplots(num_sigs, top, squeeze=False,
                             figsize=(col_size*top, row_size*num_sigs))
    for i, sig in enumerate(sigs):
        mean_sig = np.mean(sig, axis=-1)
        ranges = np.percentile(sig.T, [5, 95], axis=0)
        yerr = np.abs(ranges - mean_sig)
        max_val = max(sig.max(), pool[matches[i]].max())
        for j in range(top):
            ax = axes[i, j]
            ax.plot([0,max_val],[0,max_val], '-k')
            psig = pool[matches[i, j]]
            legend_items = []
            for k, c in enumerate(colors):
                plot_inds = range(inds[k], inds[k+1])
                legend_items.append(ax.errorbar(psig[plot_inds],
                                                mean_sig[plot_inds],
                                                yerr=yerr[:,plot_inds],
                                                fmt='o', c=c)[0])
            ax.set_xlabel(pool_names[matches[i, j]])
            if j == 0:
                ax.set_ylabel(sig_names[i])
            if i == 0 and j == top-1:
                ax.legend(legend_items, names,
                          bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)
    if title is not None:
        plt.suptitle(title)
        #plt.subplots_adjust(top=max(.9, 1. - 1.75/(row_size*num_sigs)))
    sns.despine()
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show(block=False)



def _plot_mutsig_matches_scatter_pages(matches, errors, sigs, sig_names,
                                       pool, pool_names, subst_type, save_path):
    top = errors.shape[1]
    num_sigs = len(sig_names)
    names, colors, counts, _ = _get_subst_type_plotting_info(subst_type)
    inds = np.cumsum([0] + counts)
    row_size = 5.25
    col_size = 6
    with PdfPages(save_path) as pdf:
        for i, sig in enumerate(sigs):
            fig, axes = plt.subplots(1, top, squeeze=False,
                                     figsize=(col_size*top, row_size))
            mean_sig = np.mean(sig, axis=-1)
            ranges = np.percentile(sig.T, [5, 95], axis=0)
            yerr = np.abs(ranges - mean_sig)
            max_val = max(sig.max(), pool[matches[i]].max())
            for j in range(top):
                ax = axes[0, j]
                ax.plot([0,max_val],[0,max_val], '-k')
                psig = pool[matches[i, j]]
                legend_items = []
                for k, c in enumerate(colors):
                    plot_inds = range(inds[k], inds[k+1])
                    legend_items.append(ax.errorbar(psig[plot_inds],
                                                    mean_sig[plot_inds],
                                                    yerr=yerr[:,plot_inds],
                                                    fmt='o', c=c)[0])
                ax.set_xlabel(pool_names[matches[i, j]])
                if j == 0:
                    ax.set_ylabel(sig_names[i])
                if j == top-1:
                    ax.legend(legend_items, names, bbox_to_anchor=(1.05, 1),
                              loc=2, borderaxespad=0.)
            sns.despine()
            plt.tight_layout()
            pdf.savefig(box_inches='tight')
            plt.show(block=False)
            plt.close()


def plot_coverage_grid(percentiles, coverages, titles=None, save_path=None):
    n_rows, n_cols, _ = coverages.shape
    fig, axes = plt.subplots(n_rows, n_cols, squeeze=False,
                             figsize=(5*n_cols, 5*n_rows))
    for i in range(n_rows):
        axes[i,0].set_ylabel('actual coverage')
        for j in range(n_cols):
            ax = axes[i,j]
            ax.plot(percentiles, percentiles, '--k')
            ax.plot(percentiles, coverages[i,j])
            ax.set_xlabel('nominal coverage')
            if titles is not None: ax.set_title(titles[i,j])
    sns.despine()
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show(block=False)

## Plotting Loadings ##

def plot_loading(loading_samples, sig_names, name, get_color,
                 normalize=True, ax=None, name_dict=None, **kwargs):
    # loading_samples is n_signatures x n_monte_carlo_samples
    if ax is None:
        ax = plt.gca()
    if normalize:
        loading_samples /= np.sum(loading_samples, axis=0, keepdims=True)
    ci_data = np.percentile(loading_samples.T, [0, 5, 50, 95, 100], axis=0)
    df = pandas.DataFrame(ci_data, columns=sig_names)
    sns.barplot(data=loading_samples.T, ax=ax, ci=None, orient='h',
                alpha=.5, **kwargs)
    sns.boxplot(data=df, whis=[50,50], showfliers=False, orient='h',
                ax=ax, linewidth=0, **kwargs)
    if name_dict is not None:
        name = name_dict[name]
    ax.set_title(name, color=get_color(name), weight='bold')


def plot_loadings_grid(loadings_samples, sig_names, sample_names=None,
                       normalize=True, save_path=None, name_dict=None,
                       col_size=6, row_size=5.25,
                       title='Signature Loadings by Sample',
                       legend_args=None, get_color=None, **kwargs):
    # loadings_samples is n_signatures x n_samples x n_monte_carlo_samples
    n_samples = loadings_samples.shape[1]
    n_cols = 2
    n_rows = int((n_samples + n_cols - 1) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, sharey=True, sharex=True,
                             figsize=(col_size*n_cols, row_size*n_rows),
                             squeeze=False)
    get_color = get_color or (lambda x: 'black')
    sample_names = sample_names or ['Sample {}'.format(i+1)
                                    for i in range(n_samples)]
    for i in range(n_samples):
        rind = int(i / n_cols)
        cind = int(i % n_cols)
        plot_loading(loadings_samples[:,i], sig_names, sample_names[i],
                     get_color, normalize, axes[rind, cind], name_dict,
                     **kwargs)
        if legend_args is not None: # and i == n_cols - 1
            axes[rind, cind].legend(*legend_args)
    for col in range(cind+1, n_cols):
        axes[rind,col].set_axis_off()
    sns.despine()
    if title is not None:
        plt.suptitle(title)
        #top = 1. - 1.75/(row_size*n_rows)
        #print(top)
        #plt.subplots_adjust(top=max(.9, .97))
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show(block=False)


def plot_loadings_matrix(loadings_samples, sig_names=None, sample_names=None,
                         save_path=None, normalize=True,
                         title='Signature Loadings by Sample'):
    # loadings_samples is n_signatures x n_samples [x n_monte_carlo_samples]
    if loadings_samples.ndim == 3:
        loadings = np.mean(loadings_samples, axis=-1)
    else:
        loadings = loadings_samples
    n_signatures, n_samples = loadings.shape
    heatmap_height = .9*n_signatures
    width = .9*n_samples
    if normalize:
        barplot_height = 4
        total_loadings = np.sum(loadings, axis=0, keepdims=True)
        loadings = np.array(100 * loadings / total_loadings, dtype=int)
        fig, axes = plt.subplots(nrows=2, ncols=1, sharex=True, squeeze=False,
                                 figsize=(width, heatmap_height+barplot_height),
                                 gridspec_kw={'height_ratios': [barplot_height,
                                                                heatmap_height]})
        bar_ax = axes[0,0]
        bar_ax.bar(.5 + np.arange(n_samples), total_loadings.squeeze())
        sns.despine(ax=bar_ax)
        bar_ax.set_xticklabels([])
        bar_ax.set_ylabel('mutation count')
        bar_ax.set_yscale('log')
        ax = axes[1,0]
        cbar = False
        title_ax = bar_ax
        # cbar_ax = axes[1,1]
    else:
        plt.figure(figsize=(3*width, heatmap_height))
        ax = plt.gca()
        cbar = False
        title_ax = ax
        #cbar_ax = None
    df = pandas.DataFrame(loadings, sig_names, sample_names)
    cmap = sns.diverging_palette(220, 10, as_cmap=True)
    sns.heatmap(df, ax=ax, cmap=cmap, center=0, annot=True, fmt="d",
                square=False, linewidths=.5, cbar=cbar, #cbar_ax=cbar_ax)
                cbar_kws={"shrink": .5})
    ax.set_xlabel('Sample')

    if sig_names is None:
        plt.ylabel('Signature')
    if title is not None:
        title_ax.set_title(title)
    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show(block=False)


### Visualize mutational signatures with kernel PCA ###

def _normalize_for_pca(mutsigs):
    return mutsigs
    #return mutsigs / np.sum(mutsigs, axis=1, keepdims=True)


def plot_mutsigs_pca(*args, transform=None, pcs_from=None, kernel=None, ax=None,
                     save_path=None, show=True):
    """Plot mutational signatures or similar data using PCA

    args: a sequence of mutational signature-like data arrays of size
          n_samples x n_signatures [x n_monte_carlo_samples]

    transform: function that will perform PCA on data

    pcs_from: matrix of data from which to infer PCs from. Be default the first
              argument is used
    """
    if transform is not None and pcs_from is not None:
        raise ValueError('only one of "transform" and "pcs_from" and be given')
    if ax is None:
        ax = [plt.gca()]
    elif isinstance(ax, matplotlib.axes._base._AxesBase):
        ax = [ax]
    n_components = len(ax) + 1
    if transform is None:
        if pcs_from is None:
            pcs_from = args[0][0]
        if kernel is None:
            pca = PCA(n_components=n_components, whiten=False)
        else:
            pca = KernelPCA(n_components=n_components, kernel=kernel, gamma=1.)
        pca.fit(_normalize_for_pca(pcs_from))
        transform = pca.transform
    palette = sns.color_palette(n_colors=len(args))

    for i, arg in enumerate(args):
        _plot_mutsigs_pca_single(*(list(arg) + [transform, palette[i], ax]))

    leg = ax[-1].legend(bbox_to_anchor=(1.1, 1), loc=2, borderaxespad=0.)
    for lh in leg.legendHandles:
        if isinstance(lh, matplotlib.lines.Line2D):
            lh._legmarker.set_alpha(1)
    #ax.set_xlabel('PC 1')
    #ax.set_ylabel('PC 2')
    sns.despine()
    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight')
    if show:
        plt.show(block=False)


def _plot_mutsigs_pca_single(mutsigs, mutsig_names, mutsig_group_name, kwargs,
                             transform, color, ax):
    pcs = transform(_normalize_for_pca(mutsigs))
    n_samples = pcs.shape[0]
    # adjust alpha based on number of points
    #alpha = min(1, np.sqrt(20)/np.sqrt(n_samples))
    alpha = 1
    # useful: https://python-graph-gallery.com/134-how-to-avoid-overplotting-with-python/
    defaults = dict(linestyle='', marker='o', markersize=4, color=color)
    defaults['alpha'] = alpha if n_samples <= 1000 else 0.05
    defaults.update(kwargs)
    for i in range(len(ax)):
        ax[i].set_xlabel('PC {}'.format(i+1))
        ax[i].set_ylabel('PC {}'.format(i+2))
        if n_samples > 1000:
            skip = int(n_samples / 1000)
            ax[i].plot(pcs[::skip,i], pcs[::skip,i+1], label=mutsig_group_name, **defaults)
        #ax.scatter(pcs[:,0], pcs[:,1], label=mutsig_group_name, alpha=.05)
        # res = ax.scatter(np.mean(pcs[:,0]), np.mean(pcs[:,1]))
        # sns.kdeplot(pcs[:,0], pcs[:,1], shade=True,
        #             shade_lowest=False, color=res.get_facecolor()[0])
        else:
            ax[i].plot(pcs[:,i], pcs[:,i+1], label=mutsig_group_name, **defaults)
        if mutsig_names is not None:
            for j in range(n_samples):
                ax[i].annotate(mutsig_names[j], (pcs[j,i], pcs[j,i+1]))


### Visualizing MC Samples ###


def traceplot(samples, ax=None):
    assert samples.ndim == 2
    if ax is None:
        ax = plt.gca()
    plt.plot(samples)
    sns.despine()


def traceplot_grid(samples):
    if samples.ndim == 3:
        # TODO: one plot per variable, showing multi-trace
        pass
    else:
        # TODO: at show traces from at most 5 variables per plot
        pass

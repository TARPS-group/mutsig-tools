import matplotlib
import matplotlib.pyplot as plt

import numpy as np
import pandas

import seaborn as sns

from . import mutsig

_COLORS = ['b', 'k', 'r', '.5', 'g', 'm']
_PALETTE =  sum([[c]*16 for c in _COLORS], [])


def _add_subs_to_plot(ax=None):
    if ax is None:
        ax = plt.gca()
    ymin, ymax = ax.get_ylim()
    shift = .05*(ymax - ymin)
    ax.set_ylim(ymin=ymin-3*shift)
    for i, (sub, c) in enumerate(zip(mutsig.substitutions(), _COLORS)):
        ax.plot([16*i, 16*(i+1)], [ymin-shift, ymin-shift], c)
        ax.text(16*i+2, ymin-2.5*shift, sub, fontsize=14)


def _plot_mutsig_simple(sig, ax=None, ylim=None):
    if ax is None:
        ax = plt.gca()
    # for j, c in enumerate(_COLORS):
    #     inds = range(16*j,16*(j+1))
    #     ax.stem(inds,sig[inds], linefmt=c, markerfmt='None', basefmt='None')
    sns.barplot(x=list(range(sig.size)), y=sig, ax=ax, palette=_PALETTE, ci=None,
                alpha=.5)
    ax.get_xaxis().set_visible(False)
    if ylim is not None:
        plt.ylim(ylim)
    _add_subs_to_plot(ax)


def plot_mutsig(sig_samples, simple=False, ax=None, ylim=None,
                include_labels=False):
    if simple:
        _plot_mutsig_simple(np.mean(sig_samples, axis=1), ax, ylim)
        return
    if sig_samples.ndim < 2:
        _plot_mutsig_simple(sig_samples, ax, ylim)
        return
    if ax is None:
        ax = plt.gca()
    # sig_samples is I x num_samples
    # palette =  sum([[c]*16 for c in _COLORS], [])
    ci_data = np.percentile(sig_samples.T, [0, 5, 50, 95, 100], axis=0)
    ci_df = pandas.DataFrame(ci_data, columns=mutsig.substitution_names())
    #sns.barplot(data=df, ci='sd', orient='h', ax=ax)
    sns.barplot(data=sig_samples.T, ax=ax, ci=None, palette=_PALETTE, orient='v',
                alpha=.5)
    g = sns.boxplot(data=ci_df, whis=[50,50], showfliers=False, orient='v',
                    ax=ax, linewidth=0, palette=_PALETTE)
    if ylim is not None:
        plt.ylim(ylim)
    if include_labels:
        g.set_xticklabels(g.get_xticklabels(), fontdict=dict(fontsize=10),
                          rotation=90, family='monospace')
    else:
        g.set_xticklabels([])
        ax.get_xaxis().set_visible(False)
        _add_subs_to_plot(ax)


def plot_mutsig_grid(sig_samples, sig_names=None, save_path=None,
                     col_size=15, row_size=6, n_cols=1,
                     include_labels=False, title=None):
    # sig_samples is n_signatures x n_substitutions [x n_monte_carlo_samples]
    n_sigs = sig_samples.shape[0]
    n_rows = (n_sigs + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(col_size*n_cols, row_size*n_rows),
                             sharey=False, sharex=False, squeeze=False)
    for i in range(n_sigs):
        rind = int(i / n_cols)
        cind = int(i % n_cols)
        plot_mutsig(sig_samples[i], ax=axes[rind, cind],
                    include_labels=include_labels)
        if sig_names is None:
            axes[rind, cind].set_title('New Signature {}'.format(i+1))
        else:
            axes[rind, cind].set_title(sig_names[i])
    for col in range(cind+1, n_cols):
        axes[rind,col].set_axis_off()
    if title is not None:
        plt.suptitle(title)
        plt.subplots_adjust(top=max(.9, 1. - 1.75/(row_size*n_rows)))
    sns.despine()
    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()


def plot_mutsig_comparison(sigs_lists, names_lists, save_path=None,
                           col_size=15, row_size=6, include_labels=False,
                           title=None):
    if len(sigs_lists) == 0:
        raise ValueError('sigs_lists cannot be empty')
    if len(sigs_lists) != len(names_lists):
        raise ValueError('lengths of sigs_lists and names_lists must be equal')
    n_cols = len(sigs_lists)
    n_rows = len(sigs_lists[0])
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(col_size*n_cols, row_size*n_rows),
                             sharey=False, sharex=True)
    for cind, sigs_list in enumerate(sigs_lists):
        for rind, sig in enumerate(sigs_list):
            plot_mutsig(sig, ax=axes[rind, cind], include_labels=include_labels)
            axes[rind, cind].set_title(names_lists[cind][rind])
    sns.despine()
    if title is not None:
        plt.suptitle(title)
        plt.subplots_adjust(top=max(.9, 1. - 1.75/(row_size*n_rows)))
    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()


## Plot Matching Mutational Signatures

def plot_mutsig_matches(matches, errors, sigs, sig_names, pool, pool_names):
    top = errors.shape[1]
    sigs_lists = [sigs] + [pool[matches[:,j]] for j in range(top)]
    names_lists = [sig_names] + [['{} ({:.2f})'.format(pool_names[m], e)
                                  for m, e in zip(m_list, e_list)]
                                    for m_list, e_list in zip(matches.T, errors.T)]
    plot_mutsig_comparison(sigs_lists, names_lists,
                           title='Comparison of Best Signature Matches')


def plot_mutsig_matches_scatter(matches, errors, sigs, sig_names,
                                pool, pool_names,
                                title='Comparison of Best Signature Matches'):
    top = errors.shape[1]
    num_sigs = len(sig_names)
    if sigs.ndim != 3:
        raise ValueError('Only signatures with MC samples are supports')
    row_size = 5.25
    col_size = 6
    fig, axes = plt.subplots(num_sigs, top,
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
            for k, c in enumerate(_COLORS):
                inds = range(16*k,16*(k+1))
                legend_items.append(ax.errorbar(psig[inds], mean_sig[inds],
                                                yerr=yerr[:,inds], fmt='o',
                                                c=c)[0])
            ax.set_xlabel(pool_names[matches[i, j]])
            if j == 0:
                ax.set_ylabel(sig_names[i])
            if i == 0 and j == top-1:
                ax.legend(legend_items, mutsig.substitutions(),
                          bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)
    if title is not None:
        plt.suptitle(title)
        plt.subplots_adjust(top=max(.9, 1. - 1.75/(row_size*num_sigs)))
    sns.despine()
    plt.show()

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
    n_cols = 3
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
        plot_loading(loadings_samples[:,i,:], sig_names, sample_names[i],
                     get_color, normalize, axes[rind, cind], name_dict,
                     **kwargs)
        if i == 0 and legend_args is not None:
            ax.legend(*legend_args)
    for col in range(cind+1, n_cols):
        axes[rind,col].set_axis_off()
    sns.despine()
    if title is not None:
        plt.suptitle(title)
        plt.subplots_adjust(top=max(.9, 1. - 1.75/(row_size*n_rows)))
    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()


def plot_loadings_matrix(loadings_samples, sig_names=None, save_path=None,
                         title='Signature Loadings by Sample'):
    # loadings_samples is n_signatures x n_samples [x n_monte_carlo_samples]
    if loadings_samples.ndim == 3:
        loadings = np.mean(loadings_samples, axis=-1)
    else:
        loadings = loadings_samples
    plt.figure()
    ax = plt.gca()
    normalized_loadings = loadings / np.sum(loadings, axis=0, keepdims=True)
    df = pandas.DataFrame(normalized_loadings, sig_names)
    cmap = sns.diverging_palette(220, 10, as_cmap=True)
    sns.heatmap(df, cmap=cmap, center=0,
                square=True, linewidths=.5, cbar_kws={"shrink": .5})
    plt.xlabel('Sample')
    if sig_names is None:
        plt.ylabel('Signature')
    if title is not None:
        plt.title(title)
    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight')
    plt.show()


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

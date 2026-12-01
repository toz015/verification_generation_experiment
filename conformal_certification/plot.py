import json, numpy as np, collections, sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), 'reports', 'conformal_certification_20261130')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8, 'legend.fontsize': 7.5,
                     'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'font.family': 'serif',
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#666666',
                     'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.labelcolor': '#191919',
                     'pdf.fonttype': 42})
# ours in two blues (online darker), baselines in three greys (AT darkest), matching the summary doc's chart
COL = {'offline': '#86a9e3', 'online': '#3d74d0', 'at': '#8f8d84', 'weaver': '#b3b1a8', 'ssv': '#d0cec6'}
MK = {'offline': 'o', 'online': 's', 'at': '^', 'weaver': 'D', 'ssv': 'v'}
LAB = {'offline': 'Offline (Alg. 1)', 'online': 'Online (Alg. 2)', 'at': 'AT', 'weaver': 'Weaver', 'ssv': 'SSV'}
METHODS = ['offline', 'online', 'at', 'weaver', 'ssv']
LS = {m: ('-' if m in ('offline', 'online') else '--') for m in METHODS}
LW = {m: (2.0 if m in ('offline', 'online') else 1.3) for m in METHODS}
GN = {'gptoss': 'gpt-oss-120b', 'sonnet55': 'Claude Sonnet 5.5', 'qwen3': 'Qwen3-235B'}
ALPHAS = [0.05, 0.10, 0.15, 0.20, 0.25]
SPREAD = 'se'
DODGE = {'offline': 0.0, 'online': 0.0, 'at': 0.0, 'weaver': 0.0, 'ssv': 0.0}
DS = [('gpqa', 'GPQA'), ('qk', 'Quantum Katas'), ('math', 'MATH-500')]
RISKKEY = {'gpqa': 'fdp', 'qk': 'fdp', 'math': 'fpr'}
RISKNAME = {'gpqa': 'FDR', 'qk': 'FDR', 'math': 'FPR'}

def agg(path):
    D = json.load(open(path)); A = collections.defaultdict(list)
    for p in (path, path.replace('ours_', 'baselines_')):
        for r in json.load(open(p))['res']:
            for row in r['rows']:
                A[(row['method'], r['g'], row['alpha'])].append(row)
    return D, A

def stat(A, meth, gens, key, a, norm=1.0):
    if key == 'fpr':      # pooled over replications: certified incorrect / incorrect, delta-method s.e.
        m, v = [], []
        for g in gens:
            X = np.array([row['fp'] for row in A[(meth, g, a)]], float); N = np.array([row['neg'] for row in A[(meth, g, a)]], float)
            R = X.sum() / N.sum(); m.append(R); v.append(np.sum((X - R * N) ** 2) / N.sum() ** 2)
        return np.mean(m), 2 * np.sqrt(np.sum(v)) / len(gens)
    m, v = [], []
    for g in gens:
        x = np.array([row[key] for row in A[(meth, g, a)]]) / norm
        m.append(x.mean()); v.append(x.var(ddof=1) / len(x))
    if SPREAD == 'sd':
        sd = [np.std(np.array([row[key] for row in A[(meth, g, a)]]) / norm, ddof=1) for g in gens]
        return np.mean(m), np.sqrt(np.mean(np.square(sd)))
    return np.mean(m), 2 * np.sqrt(np.sum(v)) / len(gens)

data = {k: agg(os.path.join(OUT, f'ours_{k}.json')) for k, _ in DS}
gens = ['gptoss', 'sonnet55', 'qwen3']

# ---------------- main figure: risk (top) and certification rate (bottom), averaged over generators
fig, ax = plt.subplots(2, 3, figsize=(5.5, 3.9), sharex=True)
for c, (k, title) in enumerate(DS):
    D, A = data[k]
    a0 = ax[0, c]; a1 = ax[1, c]
    a0.plot([0.03, 0.27], [0.03, 0.27], ls='--', lw=1, color='#555555', zorder=1)
    for meth in METHODS:
        r = [stat(A, meth, gens, RISKKEY[k], a) for a in ALPHAS]
        p = [stat(A, meth, gens, 'rel', a) for a in ALPHAS]
        for axx, vals in ((a0, r), (a1, p)):
            axx.errorbar(np.array(ALPHAS) + DODGE[meth], [x[0] for x in vals], yerr=[x[1] for x in vals], color=COL[meth],
                         marker=MK[meth], ms=4.2, lw=LW[meth], ls=LS[meth], capsize=2, capthick=0.9, elinewidth=0.9,
                         label=LAB[meth], zorder=4 if meth in ('offline', 'online') else 3,
                         markeredgecolor='white', markeredgewidth=0.7)
    a0.set_title(f'{title} ({RISKNAME[k]})', fontsize=8.5)
    a0.set_xlim(0.03, 0.27); a0.set_ylim(0, 0.28 if k != 'math' else 0.56); a1.set_ylim(0, 1.0)
    a1.set_xticks([0.05, 0.15, 0.25]); a1.set_xlabel(r'Target risk $\alpha$')
    for axx in (a0, a1):
        axx.grid(axis='y', color='#e5e5e5', lw=0.6); axx.set_axisbelow(True)
    if k != 'math':
        a0.text(0.262, 0.262, r'$y=\alpha$', color='#666666', fontsize=7, ha='right', va='bottom')
ax[0, 0].set_ylabel('Realized risk')
ax[1, 0].set_ylabel('Fraction certified')
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(0.54, 1.01), handlelength=2.4, columnspacing=1.2)
fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=0.6, w_pad=1.2)
fig.savefig(os.path.join(OUT, 'figures', 'risk_main.pdf')); fig.savefig(os.path.join(OUT, 'figures', 'risk_main.png'), dpi=200)

# ---------------- per-generator risk
fig, ax = plt.subplots(3, 3, figsize=(5.5, 5.2), sharex=True, sharey='row')
for rI, (k, title) in enumerate(DS):
    D, A = data[k]
    for cI, g in enumerate(gens):
        a0 = ax[rI, cI]
        a0.plot([0.03, 0.27], [0.03, 0.27], ls='--', lw=1, color='#555555', zorder=1)
        for meth in METHODS:
            r = [stat(A, meth, [g], RISKKEY[k], a) for a in ALPHAS]
            a0.errorbar(np.array(ALPHAS) + DODGE[meth], [x[0] for x in r], yerr=[x[1] for x in r], color=COL[meth],
                        marker=MK[meth], ms=3.6, lw=LW[meth] * 0.85, ls=LS[meth], capsize=1.8, capthick=0.8, elinewidth=0.8, label=LAB[meth], zorder=3, markeredgecolor='white', markeredgewidth=0.7)
        if rI == 0: a0.set_title(GN[g], fontsize=8)
        a0.set_xlim(0.03, 0.27); a0.set_ylim(0, 0.3 if k != 'math' else 0.6); a0.set_xticks([0.05, 0.15, 0.25])
        a0.grid(axis='y', color='#e5e5e5', lw=0.6); a0.set_axisbelow(True)
        if rI == len(DS) - 1: a0.set_xlabel(r'Target risk $\alpha$')
    ax[rI, 0].set_ylabel(f'{title}\nrealized {RISKNAME[k]}')
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(0.54, 1.01), handlelength=2.4, columnspacing=1.2)
fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=0.6)
fig.savefig(os.path.join(OUT, 'figures', 'risk_by_generator.pdf')); fig.savefig(os.path.join(OUT, 'figures', 'risk_by_generator.png'), dpi=200)

# ---------------- table of numbers for the text
for k, title in DS:
    D, A = data[k]
    print(title, 'B =', round(D['B'], 3), 'm$', 'order', D['order'], 'reps/gen', len(A[('offline', 'gptoss', 0.1)]))
    for meth in METHODS:
        print(' ', meth.ljust(8), ' | '.join(
            f"a={a:.2f} risk {stat(A, meth, gens, RISKKEY[k], a)[0]:.3f}±{stat(A, meth, gens, RISKKEY[k], a)[1]:.3f} "
            f"cert {stat(A, meth, gens, 'rel', a)[0]:.2f} cost/B {stat(A, meth, gens, 'cost', a, D['B'])[0]:.2f}" for a in ALPHAS))
    for meth in METHODS:
        for g in gens:
            print('   ', meth[:3], g.ljust(8), ' '.join(f"{stat(A, meth, [g], RISKKEY[k], a)[0]:.3f}±{stat(A, meth, [g], RISKKEY[k], a)[1]:.3f}" for a in ALPHAS),
                  '| cost/B max', max(np.max([row['cost'] / D['B'] for row in A[(meth, g, a)]]) for a in ALPHAS).round(3),
                  '| mean cost/B', ' '.join(f"{stat(A, meth, [g], 'cost', a, D['B'])[0]:.2f}" for a in ALPHAS))
    # online: per-run bound check, and pooled cost check over the pool for offline
    viol = sum(row['fdp'] > row['bound'] + 1e-12 for g in gens for a in ALPHAS for row in A[('online', g, a)] if row['N'] > 0) if k != 'math' else \
        sum(row['fpr'] > row['fpr_bound'] + 1e-12 for g in gens for a in ALPHAS for row in A[('online', g, a)] if row['neg'])
    pc = max(row['pcost'] for g in gens for a in ALPHAS for row in A[('offline', g, a)])
    print('  online runs violating the deterministic FDP bound:', viol, '| offline max pooled cost / B:', round(pc / D['B'], 4))

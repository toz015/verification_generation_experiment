"""HTML report for the unified offline experiment (conformal certification x budget sweep).

  python -m vgx.conformal_unified_report RESULTS_DIR OUT_HTML [--ablations DIR ...]
"""
from __future__ import annotations

import argparse
import html
import json
import subprocess
from pathlib import Path

import numpy as np

from vgx.conformal_unified import ALPHAS, ALPHAS_MATH_FDR, FRACS, V, ABLATIONS
import vgx.conformal_unified_summary as S
from vgx.conformal_unified_summary import cell, collect, overrun, paired, se

DS = (('gpqa', 'GPQA'), ('qkatas', 'QuantumKatas'), ('math500', 'MATH-500'))
GEN = (('gptoss', 'gpt-oss-120b'), ('sonnet55', 'Claude Sonnet 5.5'), ('qwen3', 'Qwen3-235B'))
BUD = ('two',)+tuple(f'{f:g}' for f in FRACS)
BUD_LABEL = {'two': '两个最便宜', **{f'{f:g}': f'f={f:g}' for f in FRACS}}
OURS = ('Ours-VOI',)
DROP = ('Ours-Bellman', 'Fixed-1', 'Fixed-3', 'U-cal', 'U-raw')  # run, but left out of the report
BASE = ('All-5', 'Weaver', 'AT')
METHODS = OURS+BASE
COLORS = {'Ours-VOI': 's1', 'Ours-Bellman': 's2', 'Fixed-1': 's3', 'Fixed-3': 's4', 'All-5': 's5', 'Weaver': 's7',
          'U-cal': 's8', 'U-raw': 's9', 'SSV': 's6', 'AT': 's3'}
NAME = {'Ours-VOI': 'Ours', 'Ours-Bellman': 'Ours-Bellman', 'Fixed-1': 'Fixed-1', 'Fixed-3': 'Fixed-3', 'All-5': '全问 5 个',
        'Weaver': 'Weaver', 'U-cal': '只用 U（校准）', 'U-raw': '只用 U（原始）', 'SSV': 'SSV', 'AT': 'AT'}
MAIN_ALPHA = {'gpqa': (0.05, 0.1), 'qkatas': (0.05, 0.1), 'math500': (0.02, 0.05)}


def pct(x, d=0):
    return '—' if x is None else f'{100*x:.{d}f}%'


def alphas_for(ds, risk):
    return ALPHAS_MATH_FDR if (ds == 'math500' and risk == 'fdr') else ALPHAS[risk]


def mean_over_gens(acc, ds, risk, alpha, budget, method, rule, field='rel'):
    xs = [acc[k][field].mean() for g, _ in GEN if (k := (ds, g, risk, alpha, budget, method, rule)) in acc]
    return float(np.mean(xs)) if xs else None


# ----------------------------------------------------------------------------- charts

def panel(title, series, ncat, xlabels, yr, yticks, yfmt, hline=None, diag=None, xs_num=None):
    W, H, L, R_, T, Bm = 300, 210, 44, 10, 10, 30
    pw, ph = W-L-R_, H-T-Bm
    y0, y1 = yr
    if xs_num is None:
        sx = lambda i: L+(i+0.5)/ncat*pw
    else:
        a, b = xs_num[0], xs_num[-1]
        sx = lambda v: L+8+(v-a)/(b-a or 1)*(pw-16)
    sy = lambda v: T+ph-(min(max(v, y0), y1)-y0)/(y1-y0 or 1)*ph
    g = []
    for v in yticks:
        g.append(f'<line class="grid" x1="{L}" x2="{L+pw}" y1="{sy(v):.1f}" y2="{sy(v):.1f}"/><text class="tk" x="{L-5}" y="{sy(v)+4:.1f}" text-anchor="end">{yfmt(v)}</text>')
    xs_iter = range(ncat) if xs_num is None else xs_num
    for i, lab in zip(xs_iter, xlabels):
        g.append(f'<text class="tk" x="{sx(i):.1f}" y="{T+ph+16}" text-anchor="middle">{html.escape(lab)}</text>')
    if hline is not None:
        g.append(f'<line class="ideal" x1="{L}" x2="{L+pw}" y1="{sy(hline):.1f}" y2="{sy(hline):.1f}"/>')
    if diag:
        g.append(f'<polyline class="ideal" fill="none" points="{" ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in diag)}"/>')
    for name, pts, col, dashed, main in series:
        pts = [p for p in pts if p[1] is not None]
        if not pts:
            continue
        dash = ' stroke-dasharray="5 4"' if dashed else ''
        g.append(f'<polyline points="{" ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y, _ in pts)}" fill="none" stroke="var(--{col})" '
                 f'stroke-width="{2.6 if main else 1.6}" stroke-linejoin="round"{dash}/>')
        for x, y, tip in pts:
            g.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="{4 if main else 3}" fill="{"var(--surface)" if dashed else f"var(--{col})"}" '
                     f'stroke="var(--{col})" stroke-width="1.6"><title>{html.escape(name+"："+tip)}</title></circle>')
    return (f'<figure><figcaption>{html.escape(title)}</figcaption><svg viewBox="0 0 {W} {H}" role="img" '
            f'aria-label="{html.escape(title)}">{"".join(g)}</svg></figure>')


def legend(methods, extra=''):
    return '<div class="legend">'+''.join(f'<span><i style="background:var(--{COLORS[m]})"></i>{html.escape(NAME[m])}</span>' for m in methods)+extra+'</div>'


def yticks_for(top):
    step = 0.05 if top <= 0.2 else 0.1 if top <= 0.5 else 0.2
    return [round(step*i, 3) for i in range(int(top/step+1e-9)+1)]


def chart_budget(acc, ds, risk, alpha, rule='conformal', gens=None, methods=METHODS):
    gens = gens or [g for g, _ in GEN]
    series = []
    for m in methods:
        pts = []
        for i, b in enumerate(BUD):
            ks = [(ds, g, risk, alpha, b, m, rule) for g in gens]
            ks = [k for k in ks if k in acc]
            if not ks:
                continue
            rel = float(np.mean([acc[k]['rel'].mean() for k in ks])); rk = float(np.mean([acc[k]['risk'].mean() for k in ks]))
            pts.append((i, rel, f'{BUD_LABEL[b]}：放行 {pct(rel, 1)}，实际风险 {pct(rk, 1)}'))
        series.append((NAME[m], pts, COLORS[m], False, m in OURS))
    return series


def row_budget(acc, risk, rule='conformal', gens=None, alphas=None, title_extra=''):
    out = ''
    for ds, dname in DS:
        if not any(k[0] == ds and k[2] == risk for k in acc):
            continue
        figs = []
        for alpha in (alphas or MAIN_ALPHA[ds]):
            if alpha not in alphas_for(ds, risk):
                continue
            s = chart_budget(acc, ds, risk, alpha, rule, gens)
            top = max([y for _, pts, *_ in s for _, y, _ in pts if y is not None]+[0.1])
            top = min(1.0, np.ceil(top*10)/10)
            figs.append(panel(f'{dname} · α = {alpha:g}{title_extra}', s, len(BUD), [b if b != 'two' else '两便宜' for b in BUD],
                              (0, top), yticks_for(top), lambda v: f'{v*100:.0f}%'))
        out += f'<h3>{dname}</h3><div class="row">{"".join(figs)}</div>'
    return out


def row_risk(acc, risk, budget):
    out = ''
    ms = ('Ours-VOI', 'All-5', 'Weaver', 'AT')
    for ds, dname in DS:
        al = alphas_for(ds, risk)
        if not any(k[0] == ds and k[2] == risk for k in acc):
            continue
        series = []
        for m in ms:
            for rule, dashed in (('conformal', False), ('point', True)):
                pts = []
                for i, a in enumerate(al):
                    v = mean_over_gens(acc, ds, risk, a, budget, m, rule, 'risk')
                    if v is not None:
                        pts.append((i, v, f'α={a:g}，{"conformal BH" if rule == "conformal" else "点估计挑点"}：实际风险 {pct(v, 1)}'))
                series.append((NAME[m]+('（点估计）' if dashed else ''), pts, COLORS[m], dashed, m in OURS))
        top = max(al)*1.4
        out += panel(f'{dname} · 预算 {BUD_LABEL[budget]}', series, len(al), [f'{a:g}' for a in al], (0, top),
                     yticks_for(top), lambda v: f'{v*100:.0f}%', diag=list(enumerate(al)))
    return f'<div class="row">{out}</div>'


def row_cost(acc, risk='fdr'):
    figs = []
    for ds, dname in DS:
        alpha = MAIN_ALPHA[ds][-1]
        series = []
        for m in ('Ours-VOI', 'All-5', 'Weaver'):
            pts = []
            for i, b in enumerate(BUD):
                v = mean_over_gens(acc, ds, risk, alpha, b, m, 'conformal', 'cost_pool')
                if v is not None:
                    pts.append((i, v, f'{BUD_LABEL[b]}：花费是预算的 {pct(v)}'))
            series.append((NAME[m], pts, COLORS[m], False, m in OURS))
        figs.append(panel(f'{dname} · α = {alpha:g}', series, len(BUD), [b if b != 'two' else '两便宜' for b in BUD],
                          (0, 1.1), [0, 0.25, 0.5, 0.75, 1.0], lambda v: f'{v*100:.0f}%', hline=1.0))
    return f'<div class="row">{"".join(figs)}</div>'


# ----------------------------------------------------------------------------- tables

def table(head, body, num_from=1):
    th = ''.join(f'<th{" class=n" if i >= num_from else ""}>{h}</th>' for i, h in enumerate(head))
    return f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def tr(cells, num_from=1):
    out = ''
    for i, c in enumerate(cells):
        tag = 'th scope="row"' if i == 0 else 'td'
        cls = ' class="n"' if i >= num_from else ''
        out += f'<{tag}{cls}>{c}</{tag.split()[0]}>'
    return f'<tr>{out}</tr>'


def paired_table(acc, risk, ours, rule='conformal', groups=(('低预算（两便宜、f ≤ 0.25）', ('two', '0.1', '0.25')), ('高预算（f ≥ 0.5）', ('0.5', '0.75', '1')))):
    body = ''
    for b in [m for m in METHODS if m not in OURS]+[o for o in OURS if o != ours]:
        cells = [NAME[b]]
        for _, buds in groups:
            w = l_ = n = 0
            per = {}
            for ds, _ in DS:
                for g, _ in GEN:
                    for a in alphas_for(ds, risk):
                        for bud in buds:
                            p = paired(acc, (ds, g, risk, a, bud, ours, rule), (ds, g, risk, a, bud, b, rule))
                            if p is None:
                                continue
                            n += 1
                            win, loss = p[1] > 0, p[2] < 0
                            w += win; l_ += loss
                            s = per.setdefault(ds, [0, 0, 0]); s[0] += 1; s[1] += win; s[2] += loss
            cells += [f'{w} : {l_}（共 {n}）', ' · '.join(f'{dict(DS)[d]} {v[1]}:{v[2]}' for d, v in per.items())]
        body += tr(cells, num_from=99)
    head = ['对照']+sum([[f'{lab}：{NAME[ours]} 更多 : 对照更多', '按数据集'] for lab, _ in groups], [])
    return table(head, body, num_from=99)


def overrun_table(acc, risk):
    body = ''
    for m in METHODS:
        cells = [NAME[m]]
        for rule in ('point', 'conformal'):
            ks = [k for k in acc if k[2] == risk and k[5] == m and k[6] == rule]
            if not ks:
                cells += ['—', '—']; continue
            over = sum(overrun(acc[k], k[3]) for k in ks)
            runs = float(np.mean([(acc[k]['risk'] > k[3]+1e-12).mean() for k in ks]))
            cells += [f'{over} / {len(ks)}', pct(runs)]
        body += tr(cells)
    return table(['方法', '点估计：均值超标的条件', '点估计：单次超标比例', 'conformal：均值超标的条件', 'conformal：单次超标比例'], body)


def guarantee_cost_table(acc, risk):
    body = ''
    for m in METHODS:
        cells = [NAME[m]]
        for ds, _ in DS:
            vals = {}
            for rule in ('point', 'conformal'):
                ks = [k for k in acc if k[0] == ds and k[2] == risk and k[5] == m and k[6] == rule and k[3] in MAIN_ALPHA[ds]]
                vals[rule] = float(np.mean([acc[k]['rel'].mean() for k in ks])) if ks else None
            cells.append('—' if vals['point'] is None else f'{pct(vals["point"], 1)} → {pct(vals["conformal"], 1)}')
        body += tr(cells, num_from=99)
    return table(['方法']+[f'{d}：点估计 → conformal' for _, d in DS], body, num_from=99)


def facts_table(facts):
    body = ''
    for ds, dname in DS:
        for g, gname in GEN:
            f = facts.get((ds, g))
            if not f:
                continue
            n = np.array(f['n']).mean(0)
            body += tr([f'{dname} · {gname}', f'{n[0]:.0f} / {n[1]:.0f} / {n[2]:.0f}', f'{np.mean(f["n_wrong_cal"]):.1f}',
                        f'{np.mean(f["n_wrong_test"]):.1f}', f'{np.mean(f["cref"])*1e4:.1f}', pct(np.mean(f['ctwo_over_cref']), 1)])
    return table(['数据集 · generator', '拟合 / 校准 / 测试（平均题数）', '校准集错题数', '测试集错题数', 'c_ref（×10⁻⁴ 美元/题）', '两个最便宜占 c_ref'], body)


def ssv_table(acc, risk='fdr'):
    body = ''
    for ds, dname in DS:
        for a in MAIN_ALPHA[ds]:
            cells = [f'{dname} · α={a:g}']
            for b in BUD:
                s = mean_over_gens(acc, ds, risk, a, b, 'SSV', 'point')
                o = mean_over_gens(acc, ds, risk, a, b, 'Ours-VOI', 'point')
                sr = mean_over_gens(acc, ds, risk, a, b, 'SSV', 'point', 'risk')
                cells.append('—' if s is None else f'{pct(s, 1)}（风险 {pct(sr, 1)}）/ {pct(o, 1)}')
            body += tr(cells, num_from=99)
    return table(['条件']+[BUD_LABEL[b] for b in BUD], body, num_from=99)


LOW, HIGH = ('two', '0.1', '0.25'), ('0.5', '0.75', '1')
VNAME = {'gemini_flash': 'Gemini Flash', 'gemini_lite': 'Gemini Flash-Lite', 'mistral_small': 'Mistral Small',
         'mistral_medium': 'Mistral Medium', 'claude_haiku': 'Claude Haiku'}


def mean_diff(acc, ds, g, ours, other, buds, rule_o='conformal', rule_b='conformal', risk='fdr'):
    d, w, l_ = [], 0, 0
    for a in alphas_for(ds, risk):
        for bud in buds:
            p = paired(acc, (ds, g, risk, a, bud, ours, rule_o), (ds, g, risk, a, bud, other, rule_b))
            if p is None:
                continue
            d.append(p[0]); w += p[1] > 0; l_ += p[2] < 0
    return (float(np.mean(d)), w, l_, len(d)) if d else None


def count_table(acc, rows, risk='fdr'):
    """rows: (label, ours, ours_rule, other, other_rule)."""
    body = ''
    for lab, o, ro, b, rb in rows:
        cells = [lab]
        for buds in (LOW, HIGH):
            w = l_ = n = 0
            for ds, _ in DS:
                for g, _ in GEN:
                    r = mean_diff(acc, ds, g, o, b, buds, ro, rb, risk)
                    if r:
                        w += r[1]; l_ += r[2]; n += r[3]
            cells.append(f'{w} : {l_}（共 {n}）')
        body += tr(cells, num_from=99)
    return table(['比较', '低预算（两便宜、f ≤ 0.25）：Ours 更多 : 对照更多', '高预算（f ≥ 0.5）：Ours 更多 : 对照更多'], body, num_from=99)


def verifier_facts(res_dir):
    """Per (ds, gen): each verifier's AUROC and mean cost on all valid items, and how often Fixed-1 picked each."""
    import vgx.conformal_unified as U
    import vgx.offline_multirisk as OM
    from collections import Counter
    OM.block_network()
    out = {}
    for ds in U.DATASETS:
        data, _ = U.load(ds)
        for g in U.GENS:
            rows = [r for r in data[g] if r['valid']]
            y = np.array([int(r['outcome']) for r in rows])
            vs = {}
            for v in U.V:
                sv = np.array([(r['signals'].get(v) or {}).get('score') if (r['signals'].get(v) or {}).get('score') is not None
                               else 0.5 for r in rows], float)
                cv = float(np.mean([(r['signals'].get(v) or {}).get('estimated_usd', 0.0) for r in rows]))
                vs[v] = (U.auroc(sv, y), cv)
            out[(ds, g)] = {'v': vs, 'pick': Counter()}
    for f in S.result_files(res_dir):
        j = S.load_json(f)
        for r in j['res']:
            pk = r['info']['Fixed-1'].get('1|fdr|0.1') or next(iter(r['info']['Fixed-1'].values()))
            out[(j['ds'], j['gen'])]['pick'][pk['panel'][0]] += 1
    return out


def fixed_section(acc_all, vf):
    body = ''
    for ds, dname in DS:
        for g, gname in GEN:
            f = vf.get((ds, g))
            if not f:
                continue
            order = sorted(f['v'], key=lambda v: f['v'][v][1])
            best = max(f['v'], key=lambda v: f['v'][v][0])
            second = max((v for v in f['v'] if v != best), key=lambda v: f['v'][v][0])
            pos = order.index(best)
            reach = sum(f['v'][v][1] for v in order[:pos+1])
            top, ntop = f['pick'].most_common(1)[0]
            cells = [f'{dname} · {gname}',
                     f'{VNAME[best]} {f["v"][best][0]:.2f}',
                     f'{VNAME[second]} {f["v"][second][0]:.2f}',
                     f'第 {pos+1} / {len(order)}；{reach/f["v"][best][1]:.1f}×',
                     f'{VNAME[top]} {ntop} / {sum(f["pick"].values())}']
            for b in ('Fixed-1', 'Fixed-3'):
                for buds in (LOW, HIGH):
                    r = mean_diff(acc_all, ds, g, 'Ours-VOI', b, buds)
                    cells.append('—' if r is None else f'{r[0]*100:+.1f}（{r[1]}:{r[2]}）')
            body += tr(cells, num_from=99)
    head = ['数据集 · generator', '最强单个 verifier（AUROC）', '第二强', '最强者在便宜→贵顺序里的位置；Ours 走到它的累计花费 / 单问它的花费',
            'Fixed-1 选中次数', '对 Fixed-1 低预算', '对 Fixed-1 高预算', '对 Fixed-3 低预算', '对 Fixed-3 高预算']
    return table(head, body, num_from=99)


def headline(acc):
    """A few computed sentences for the top of the results."""
    lines = []
    for ours in OURS:
        for grp, buds in (('低预算（两便宜、f ≤ 0.25）', ('two', '0.1', '0.25')), ('高预算（f ≥ 0.5）', ('0.5', '0.75', '1'))):
            for b in ('All-5', 'Weaver', 'AT'):
                w = l_ = n = 0
                for ds, _ in DS:
                    for g, _ in GEN:
                        for a in alphas_for(ds, 'fdr'):
                            for bud in buds:
                                p = paired(acc, (ds, g, 'fdr', a, bud, ours, 'conformal'), (ds, g, 'fdr', a, bud, b, 'conformal'))
                                if p is None:
                                    continue
                                n += 1; w += p[1] > 0; l_ += p[2] < 0
                if n:
                    lines.append(f'{NAME[ours]} 对 {NAME[b]}，{grp}：{w} 个条件显著放行更多，{l_} 个显著更少，共 {n} 个。')
    over_c = sum(overrun(a, k[3]) for k, a in acc.items() if k[6] == 'conformal' and k[2] == 'fdr')
    n_c = sum(1 for k in acc if k[6] == 'conformal' and k[2] == 'fdr')
    over_p = sum(overrun(a, k[3]) for k, a in acc.items() if k[6] == 'point' and k[2] == 'fdr')
    n_p = sum(1 for k in acc if k[6] == 'point' and k[2] == 'fdr')
    lines.insert(0, f'FDR 下，conformal 版有 {over_c} / {n_c} 个条件的平均实际风险超过 α 两个标准误以上；点估计版是 {over_p} / {n_p}。')
    return '<ul>'+''.join(f'<li>{html.escape(x)}</li>' for x in lines)+'</ul>'


def ablation_section(abl_dirs, main_acc):
    if not abl_dirs:
        return ''
    out = '<section id="abl"><h2>6. 消融</h2><p>只跑 GPQA 和 QuantumKatas，100 次重复，conformal 版，FDR。每格是三个 generator 平均的放行比例（α = 0.05 / 0.1），和主实验同一种子下的对应方法比较。</p>'
    rows = ''
    names = {'indep': 'verifier 当作独立（不按前面的 bin 条件化）', 'raw_prior': '先验用原始 U（不做 isotonic 校准）',
             'v3': '只用草稿的 3 个 verifier', 'cal25': '校准集只留 25%（约 GPQA 45 题）', 'cal50': '校准集只留 50%'}
    for d in abl_dirs:
        acc, _ = collect(d)
        acc = {k: v for k, v in acc.items() if k[5] not in DROP}
        j = S.load_json(S.result_files(d)[0])
        name = j.get('ablation')
        for m in [m for m in ABLATIONS[name]['methods'] if m not in DROP]:
            cells = [f'{names.get(name, name)} · {NAME[m]}']
            for ds, dname in DS[:2]:
                for a in (0.05, 0.1):
                    for buds in (('0.1', '0.25'), ('0.5', '1')):
                        v = [mean_over_gens(acc, ds, 'fdr', a, b, m, 'conformal') for b in buds]
                        base = [mean_over_gens(main_acc, ds, 'fdr', a, b, m, 'conformal') for b in buds]
                        v = [x for x in v if x is not None]; base = [x for x in base if x is not None]
                        cells.append('—' if not v else f'{pct(np.mean(v), 1)}（主实验 {pct(np.mean(base), 1)}）')
            rows += tr(cells, num_from=99)
    head = ['消融 · 方法']+[f'{dn} α={a:g} {lab}' for _, dn in DS[:2] for a in (0.05, 0.1) for lab in ('低预算', '高预算')]
    return out+table(head, rows, num_from=99)+'</section>'


# ----------------------------------------------------------------------------- page

def build(res_dir, out_html, abl_dirs=(), extra_dirs=()):
    acc, facts = collect(res_dir)
    for d in extra_dirs:          # further methods on the same splits (e.g. AT)
        acc.update(collect(d)[0])
    acc_all = acc
    acc = {k: v for k, v in acc.items() if k[5] not in DROP}
    vf = verifier_facts(res_dir)
    j = S.load_json(S.result_files(res_dir)[0])
    reps = j['reps']
    head = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    css = Path(__file__).with_name('offline_multirisk_template.html').read_text().split('<style>')[1].split('</style>')[0]
    lg = legend(METHODS)
    body = f'''<meta charset="utf-8">
<title>统一离线实验：conformal 认证与预算扫描</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Noto+Serif+SC:wght@600&family=Noto+Sans+SC:wght@400;500;700&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>{css}</style>
<main>
<header style="display:grid;gap:8px">
  <h1>统一离线实验：conformal 认证 × 预算扫描</h1>
  <p class="meta">GPQA、QuantumKatas、MATH-500；三个 generator；5 个 verifier；每个 generator {reps} 次随机切分（拟合 30% / 校准 40% / 测试 30%）。只用缓存，不调用任何模型。代码版本 <code>{head}</code>。</p>
  <nav><a href="#s1">1 和之前两套实验的区别</a><a href="#s2">2 设置</a><a href="#s3">3 方法</a><a href="#s4">4 结果</a><a href="#fixed">4.6 对 Fixed</a><a href="#s5">5 附录</a>{'<a href="#abl">6 消融</a>' if abl_dirs else ''}<a href="#s7">复现</a></nav>
</header>

<section id="s1">
  <h2>1. 和之前两套实验的区别</h2>
  <p>这一版把两套实验合起来：切分和有保证的认证规则来自 conformal 版草稿，预算档位、5 个 verifier 和 baseline 来自之前的离线多风险实验。</p>
  {table(['项目', '之前的离线多风险实验', 'conformal 版草稿', '这一版'], ''.join(tr(r, num_from=99) for r in [
    ['verifier', '5 个', '3 个', '5 个（消融里有 3 个的版本）'],
    ['切分', 'GPQA 固定一次；MATH、QK 5 折；验证集约 50–100 题', '30 / 40 / 30 随机，200 次', '30 / 40 / 30 随机，每个 generator ' + str(reps) + ' 次；QK 按 kata 组切'],
    ['预算', '6 档：f × c_ref', '1 档：两个最便宜 verifier 的成本', '6 档：两个最便宜，以及 f = 0.1、0.25、0.5、0.75、1'],
    ['挑工作点', '验证集点估计，没有保证', 'conformal p 值 + BH，有保证', '两种都跑：A 点估计，B conformal BH'],
    ['风险', '放行错误率、FPR、FNR', 'GPQA、QK 用 FDR；MATH 用 FPR', '主文 FDR；FPR 作为第二风险，MATH 的 FPR 放附录；不做 FNR'],
    ['方法', 'Bellman + LP 和 8 个 baseline', '一步信息价值（Ours）和 3 个 baseline', 'Ours 和 4 个 baseline（全问 5 个、Weaver、AT、SSV；SSV 只有点估计版）；另外单独和 Fixed-1、Fixed-3 比'],
  ]), num_from=99)}
</section>

<section id="s2">
  <h2>2. 设置</h2>
  <p>每次重复都重新随机切分：拟合 30% 用来训练所有模型，校准 40% 用来定放行规则，测试 30% 只用来评估。没有答案的题按官方规则算错，所有方法都不会放行它们。预算 B 是平均每题最多花多少钱：c_ref 是在拟合集上问满 5 个 verifier 的平均成本，B = f × c_ref；另加一档「两个最便宜」，等于两个最便宜 verifier 的平均成本，和草稿对齐。预算在校准集和测试集合起来上满足，不看标签。</p>
  {facts_table(facts)}
  <p>风险：FDR 是放行的题里错题的比例（期望），α 取 {', '.join(f'{a:g}' for a in ALPHAS['fdr'])}；MATH-500 的基础错误率只有 2% 到 9%，FDR 的 α 取 {', '.join(f'{a:g}' for a in ALPHAS_MATH_FDR)}。FPR 是错题里被放行的比例，α 取 {', '.join(f'{a:g}' for a in ALPHAS['fpr'])}。</p>
</section>

<section id="s3">
  <h2>3. 方法</h2>
  <p>每个方法都分两步。第一步在预算内决定每道题问哪些 verifier，得到一个分数（大多是答案正确的后验概率）。第二步决定放不放行，两种规则用在同一个分数上：</p>
  <ul>
    <li><b>A：点估计挑点</b>。在校准集上从高分往下放，找放行最多、且校准集上的风险点估计不超过 α 的分数线，用到测试集。这就是之前离线实验的挑法，没有保证。</li>
    <li><b>B：conformal BH</b>。对每道测试题算 conformal p 值 = (1 + 校准集里分数不低于它的错题数) / (校准题数 + 1)，再做 Benjamini–Hochberg，保证测试集放行集合的 FDR ≤ α（Jin &amp; Candès 2023）。FPR 用同类的 p 值，只和校准集里的错题比，p ≤ α 就放行。只要校准集和测试集可交换，不管分数准不准，保证都成立。</li>
  </ul>
  {table(['方法', '问谁、问几个', '分数'], ''.join(tr(r, num_from=99) for r in [
    ['Ours', '草稿的方法：5 个 verifier 从便宜到贵排，每一步看下一个 verifier 的信息价值是否值它的价钱；价值门槛 κ 调到刚好满足预算', '问完后的后验；似然表按前两个 verifier 的 bin 和 U 的三分位条件化，处理 verifier 之间的相关'],
    ['全问 5 个', '5 个都问；预算不够时随机挑一部分题', '后验 / 先验'],
    ['Weaver', '5 个都问（随机挑一部分题），EM 标签模型，不用标签', 'Weaver 后验 / 先验'],
    ['AT', 'selective auditing 的阈值更新（Gibbs 等）：不问 verifier，只看 generator 自报的置信度 C，花费为 0。A 版照原方法：在拟合集上按论文的更新式学阈值 τ（40 个配置 × 20 个种子），冻结后在校准集上挑放行最多且风险点估计 ≤ α 的 τ；C ≥ τ 放行', 'C（B 版直接对 C 做 conformal）'],
    ['SSV', '先问最便宜的，分数在两个门槛之间再问最强的；只有 A 版，因为它没有连续分数', '—'],
    ['Fixed-1 / Fixed-3（4.6 节单独比）', '用拟合集标签挑后验 AUROC 最高的 1 个 / 3 个 verifier，被问的题问满它们；预算不够时随机挑一部分题', '后验 / 先验'],
  ]), num_from=99)}
</section>

<section id="s4">
  <h2>4. 结果</h2>
  <h3>主要结论</h3>
  {headline(acc)}
  <h3 id="fig-budget">4.1 放行比例 vs 预算（FDR，conformal 版）</h3>
  <p>每格是三个 generator 的平均。横轴是预算：最左边是「两个最便宜 verifier」的成本，其余是 f（预算占问满 5 个 verifier 成本的比例）。所有方法都用同一个有保证的放行规则，所以这张图比的只是「花钱的方式和分数」。</p>
  {lg}
  {row_budget(acc, 'fdr')}
  <h3 id="fig-risk">4.2 有没有超标：实际 FDR vs α</h3>
  <p>实线是 conformal 版，虚线（空心点）是点估计版，灰色虚线是 y = α。在线下面的点就是没超标。</p>
  {legend(('Ours-VOI', 'All-5', 'Weaver', 'AT'))}
  {row_risk(acc, 'fdr', '0.25')}
  {row_risk(acc, 'fdr', '1')}
  {overrun_table(acc, 'fdr')}
  <p>「均值超标」指 {reps} 次重复的平均实际风险比 α 高出两个标准误以上；「单次超标比例」是单次运行里实际风险高于 α 的比例，有保证的方法也会有，因为保证的是期望。</p>
  <h3 id="cost-guarantee">4.3 保证的代价：同一个分数，点估计 → conformal 的放行比例</h3>
  {guarantee_cost_table(acc, 'fdr')}
  <p>每格是主要 α（GPQA、QK 是 0.05 和 0.1，MATH 是 0.02 和 0.05）和全部预算的平均。</p>
  <h3 id="paired">4.4 配对比较（FDR，conformal 版）</h3>
  <p>同一次切分下，比较两个方法在测试集上的放行比例，取 {reps} 次重复的平均差和 95% 区间；区间不含 0 才算显著。一个条件是 数据集 · generator · α · 预算。</p>
  <h3>Ours 对各方法</h3>
  {paired_table(acc, 'fdr', 'Ours-VOI')}
  <h3 id="ssv">SSV</h3>
  <p>SSV 是一个直接给出放不放行的决策规则，没有连续分数，没法做 conformal，所以只有点估计版（A）。下面两行分别是「两边都用点估计」和「Ours 用有保证的 conformal 版、SSV 用点估计版」。SSV 点估计版在 FDR 下 {sum(overrun(acc[k], k[3]) for k in acc if k[5] == 'SSV' and k[2] == 'fdr')} / {sum(1 for k in acc if k[5] == 'SSV' and k[2] == 'fdr')} 个条件均值超标，Ours 点估计版是 {sum(overrun(acc[k], k[3]) for k in acc if k[5] == 'Ours-VOI' and k[6] == 'point' and k[2] == 'fdr')} / {sum(1 for k in acc if k[5] == 'Ours-VOI' and k[6] == 'point' and k[2] == 'fdr')}。按数据集拆开的数字在附录 5.3。</p>
  {count_table(acc, [('Ours（A，点估计）对 SSV（A）', 'Ours-VOI', 'point', 'SSV', 'point'), ('Ours（B，conformal）对 SSV（A）', 'Ours-VOI', 'conformal', 'SSV', 'point')])}
  <h3 id="fig-cost">4.5 实际花费 / 预算</h3>
  <p>校准集和测试集合起来的平均花费除以预算。不超过 100% 是按构造保证的；明显低于 100% 说明方法在这个预算下用不完钱。</p>
  {row_cost(acc)}
  <h3 id="fixed">4.6 和固定 verifier 组合的对比：Ours 什么时候有优势</h3>
  <p>Fixed-1 / Fixed-3 不算 baseline，这里单独比，用来看 Ours 的自适应在什么条件下有用。Fixed-k 用拟合集的标签挑出后验 AUROC 最高的 k 个 verifier，每道被问的题都问满这 k 个；预算不够时随机挑一部分题问，其余题只用先验。Ours 按从便宜到贵的固定顺序一个一个往下问，下一个不值它的价钱就停。两边都用 conformal 版，FDR。</p>
  {count_table(acc_all, [('Ours 对 Fixed-1', 'Ours-VOI', 'conformal', 'Fixed-1', 'conformal'), ('Ours 对 Fixed-3', 'Ours-VOI', 'conformal', 'Fixed-3', 'conformal')])}
  <p>按数据集和 generator 拆开。AUROC 和花费是在全部有效题上算的描述量；最后四列是 Ours 减对照的放行比例（百分点，各 α 和该档预算平均），括号里是显著更多 : 显著更少的条件数。</p>
  {fixed_section(acc_all, vf)}
  <p><b>读法。</b></p>
  <ul>
    <li><b>低预算时 Ours 一般不输 Fixed-3。</b>预算只够给 5% 到 57% 的题问满 3 个 verifier，Fixed-3 剩下的题只能靠先验；Ours 把钱摊到每道题上，先问便宜的，只在值得的题上往下问。</li>
    <li><b>高预算时，看有用的信息是不是集中在排在最后的贵 verifier 上。</b>Ours 输给 Fixed-1 的五个设置（GPQA 三个 generator、QuantumKatas 的 gpt-oss、MATH-500 的 Sonnet 5.5）都是这样：最强的是 Gemini Flash，排在便宜→贵顺序的第 4 或第 5 位，Ours 要走到它，累计花费约是单问它的 2 倍；而排在它前面的 verifier 帮助不大（GPQA 上前面几个的 AUROC 只有 0.48 到 0.65）。f ≥ 0.5 时预算已经够 Fixed-1 给每道题都问 Gemini Flash，同样的钱 Ours 能问到它的题更少。MATH-500 的 Sonnet 5.5 输得最多，因为最强的两个（Gemini Flash 0.89、Flash-Lite 0.82）正好是排在最后的两个。</li>
    <li><b>前面便宜的 verifier 本身有用，或者没有谁明显占优时，Ours 在各档预算都占优或持平。</b>QuantumKatas 的 Qwen3：排在前面的 Mistral Medium（0.78）和 Claude Haiku（0.85）已经很有用，很多题不用走到最后；QuantumKatas 的 Sonnet 5.5 和 MATH-500 的 gpt-oss：Fixed-1 在 200 次切分里选中同一个 verifier 的次数只有 72 和 90 次，说明没有稳定的最强者；MATH-500 的 Qwen3：所有 verifier 都弱（最强 0.62），组合起来比只押一个好。</li>
    <li>这不是一个变量就能完全解释的：MATH-500 的 gpt-oss 最强者也排在最后，但 Ours 仍然占优，可能是因为它的 Gemini Flash 只有 0.79，单押它的收益有限。上面几条是对表格的归纳，不是检验过的结论。</li>
    <li>这也说明 Ours 的短板在「固定的便宜→贵顺序、不能跳过」这一点上：允许直接跳到最强的 verifier（或按信息量 / 价钱排序），应该能补上高预算下对 Fixed-1 的差距。这是推断，还没有跑。</li>
  </ul>
</section>

<section id="s5">
  <h2>5. 附录</h2>
  <h3>5.1 按 generator 拆开的放行比例 vs 预算（FDR，α = 0.1，MATH 为 0.05）</h3>
  {lg}
  {''.join(f'<h3>{gname}</h3>' + row_budget(acc, 'fdr', gens=[g], alphas=(0.05, 0.1)) for g, gname in GEN)}
  <h3>5.2 FPR（conformal 版）</h3>
  <p>FPR 的 conformal 规则要求校准集里的错题数 n₀ ≥ 1/α − 1 才可能放行任何题。MATH-500 每个 generator 只有 11 到 41 道错题，校准集里大约 4 到 16 道（见第 2 节的表），所以 MATH 的 FPR 在小 α 下基本放不出来，这是数据量的限制，不是方法的问题。</p>
  {lg}
  {row_budget(acc, 'fpr', alphas=(0.1, 0.2))}
  <h3>Ours 对各方法（FPR）</h3>
  {paired_table(acc, 'fpr', 'Ours-VOI')}
  {overrun_table(acc, 'fpr')}
  <h3>5.3 SSV（只有点估计版）</h3>
  <p>每格：SSV 的放行比例（实际风险）/ Ours 点估计版的放行比例，三个 generator 平均。</p>
  {ssv_table(acc)}
</section>
{ablation_section(abl_dirs, acc)}
<section id="s7">
  <h2>复现</h2>
  <p>只用缓存。<code>python -m vgx.conformal_unified run {html.escape(str(res_dir))} --reps {reps}</code>；AT：<code>python -m vgx.conformal_unified_at run {' '.join(html.escape(str(d)) for d in extra_dirs) or 'AT_DIR'}</code>；然后 <code>python -m vgx.conformal_unified_report {html.escape(str(res_dir))} {html.escape(str(out_html))} --extra AT_DIR --ablations …</code>。代码：<code>src/vgx/conformal_unified.py</code>（实验）、<code>conformal_unified_at.py</code>（AT）、<code>conformal_unified_summary.py</code>（汇总）、<code>conformal_unified_report.py</code>（本页）。只用 U 和 Ours-Bellman 也在结果文件里，只是不放进本页。</p>
</section>
</main>'''
    Path(out_html).parent.mkdir(parents=True, exist_ok=True)
    Path(out_html).write_text(body)
    print('wrote', out_html)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('res')
    ap.add_argument('out')
    ap.add_argument('--ablations', nargs='*', default=[])
    ap.add_argument('--extra', nargs='*', default=[], help='result dirs of further methods on the same splits (AT)')
    a = ap.parse_args(argv)
    build(a.res, a.out, a.ablations, a.extra)


if __name__ == '__main__':
    main()

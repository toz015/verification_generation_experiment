"""HTML report for the online experiment (vgx.conformal_online).

  python -m vgx.conformal_online_report RESULTS_DIR OUT_HTML
"""
from __future__ import annotations

import argparse
import html
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

from vgx.conformal_online import ALPHAS, ALPHAS_MATH, FRACS, GAMMA, ETA0, T, OTHER
import vgx.conformal_unified_summary as S
from vgx.conformal_unified_report import DS, GEN, panel, pct, table, tr, yticks_for

STREAM_NAME = {'stationary': '平稳流', 'switch': '中途换 generator', 'hard_late': '难题在后'}
STREAM_COL = {'stationary': 's1', 'switch': 's2', 'hard_late': 's4'}


def load(res_dir):
    acc = defaultdict(lambda: defaultdict(list))
    for f in S.result_files(res_dir):
        j = S.load_json(f)
        for r in j['res']:
            for x in r['rows']:
                k = (r['ds'], r['gen'], x['stream'], x['budget'], x['alpha'])
                for fld in ('fdp', 'rel', 'cost_over_B', 'fdp_second_half', 'rel_second_half', 'offline_fdp', 'offline_rel',
                            'offline_cost_over_B', 'N', 'errs', 't1'):
                    acc[k][fld].append(x[fld])
                acc[k]['run_fdp'].append(x['run_fdp'])
                acc[k]['bound_ok'].append(x['errs'] <= x['alpha']*x['N']+(1-x['t1'])/GAMMA+1+1e-9)
    return {k: {f: np.asarray(v) for f, v in d.items()} for k, d in acc.items()}


def al_for(ds):
    return ALPHAS_MATH if ds == 'math500' else ALPHAS


def avg(acc, ds, stream, budget, alpha, fld):
    xs = [acc[k][fld].mean() for g, _ in GEN if (k := (ds, g, stream, budget, alpha)) in acc]
    return float(np.mean(xs)) if xs else None


def row_alpha(acc, budget, fld, title, top_mult=1.4, with_offline=True):
    figs = []
    for ds, dname in DS:
        al = al_for(ds)
        series = []
        for st in STREAM_NAME:
            pts = [(i, avg(acc, ds, st, budget, a, fld), f'α={a:g}：{pct(avg(acc, ds, st, budget, a, fld), 1)}') for i, a in enumerate(al)]
            series.append((STREAM_NAME[st], pts, STREAM_COL[st], False, st == 'stationary'))
        if with_offline:
            ofld = 'offline_fdp' if fld.startswith('fdp') else 'offline_rel'
            pts = [(i, avg(acc, ds, 'stationary', budget, a, ofld), f'α={a:g}：离线 {pct(avg(acc, ds, "stationary", budget, a, ofld), 1)}') for i, a in enumerate(al)]
            series.append(('离线（Algorithm 1，测试集）', pts, 's7', True, False))
        if fld.startswith('fdp'):
            top = max(al)*top_mult
            ys = [y for _, p, *_ in series for _, y, _ in p if y is not None]
            top = max(top, min(1.0, max(ys+[0])*1.1))
            figs.append(panel(f'{dname} · f={budget}', series, len(al), [f'{a:g}' for a in al], (0, top), yticks_for(top),
                              lambda v: f'{v*100:.0f}%', diag=list(enumerate(al))))
        else:
            figs.append(panel(f'{dname} · f={budget}', series, len(al), [f'{a:g}' for a in al], (0, 1), [0, .25, .5, .75, 1],
                              lambda v: f'{v*100:.0f}%'))
    return f'<h3>{html.escape(title)}</h3><div class="row">{"".join(figs)}</div>'


def row_running(acc, budget, alpha_by_ds):
    figs = []
    for ds, dname in DS:
        a = alpha_by_ds[ds]
        series = []
        for st in STREAM_NAME:
            curves = [np.mean(acc[k]['run_fdp'], axis=0) for g, _ in GEN if (k := (ds, g, st, budget, a)) in acc]
            if not curves:
                continue
            c = np.mean(curves, axis=0)
            xs = np.arange(1, len(c)+1)*100
            series.append((STREAM_NAME[st], [(x, y, f'第 {x} 个任务：累计 FDP {pct(y, 1)}') for x, y in zip(xs, c)], STREAM_COL[st], False, st == 'stationary'))
        top = max(0.3, a*3)
        figs.append(panel(f'{dname} · α={a:g} · f={budget}', series, 0, ['100', '500', '1000', '1500', '2000'], (0, top), yticks_for(top),
                          lambda v: f'{v*100:.0f}%', hline=a, xs_num=[100, 500, 1000, 1500, 2000]))
    return f'<div class="row">{"".join(figs)}</div>'


def legend_streams(offline=True):
    items = [(STREAM_NAME[s], STREAM_COL[s], False) for s in STREAM_NAME]+([('离线（Algorithm 1，测试集）', 's7', True)] if offline else [])
    return '<div class="legend">'+''.join(f'<span><i style="background:var(--{c}){";opacity:.55" if d else ""}"></i>{html.escape(n)}</span>' for n, c, d in items)+'</div>'


def per_gen_table(acc, budget):
    body = ''
    for ds, dname in DS:
        for g, gname in GEN:
            for st in STREAM_NAME:
                cells = [f'{dname} · {gname} · {STREAM_NAME[st]}']
                for a in al_for(ds):
                    k = (ds, g, st, budget, a)
                    if k not in acc:
                        cells.append('—'); continue
                    x = acc[k]
                    cells.append(f'{pct(x["fdp"].mean(), 1)} / {pct(x["rel"].mean(), 0)} / 后半 {pct(x["fdp_second_half"].mean(), 1)}')
                body += tr(cells, num_from=99)
    return table(['条件', 'α 依次（GPQA、QK：0.05 0.1 0.15 0.2 0.25；MATH：0.02 0.05 0.1）']+['']*4, body, num_from=99)


def build(res_dir, out_html):
    acc = load(res_dir)
    j = S.load_json(S.result_files(res_dir)[0])
    reps = j['reps']
    head = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    css = Path(__file__).with_name('offline_multirisk_template.html').read_text().split('<style>')[1].split('</style>')[0]
    nb = sum(len(v['bound_ok']) for v in acc.values()); bad = sum(int((~v['bound_ok'].astype(bool)).sum()) for v in acc.values())
    a_main = {'gpqa': 0.1, 'qkatas': 0.1, 'math500': 0.05}
    hl = []
    for ds, dname in DS:
        a = a_main[ds]
        for st in STREAM_NAME:
            v, h2 = avg(acc, ds, st, '1', a, 'fdp'), avg(acc, ds, st, '1', a, 'fdp_second_half')
            r = avg(acc, ds, st, '1', a, 'rel')
            if v is not None:
                hl.append(f'{dname}，α={a:g}，f=1，{STREAM_NAME[st]}：累计 FDP {pct(v, 1)}，后一半任务的 FDP {pct(h2, 1)}，放行 {pct(r, 0)}。')
    body = f'''<meta charset="utf-8">
<title>在线实验：conformal 认证</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Noto+Serif+SC:wght@600&family=Noto+Sans+SC:wght@400;500;700&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>{css}</style>
<main>
<header style="display:grid;gap:8px">
  <h1>在线实验：逐题认证、只看放行题的标签</h1>
  <p class="meta">GPQA、QuantumKatas、MATH-500；三个 generator；5 个 verifier；每个 generator {reps} 次重复，每次一条 {T} 个任务的流。只用缓存。代码版本 <code>{head}</code>。离线结果见另一份报告。</p>
  <nav><a href="#s1">1 做了什么</a><a href="#s2">2 结果</a><a href="#s3">3 附录</a></nav>
</header>
<section id="s1">
  <h2>1. 做了什么</h2>
  <p>这是草稿的 Algorithm 2，放在统一实验的设置上（5 个 verifier、Ours-VOI 的打分和问法）。每次重复先在校准集 + 测试集上跑一遍离线版，得到起点：花钱强度 κ₁、分数的经验分位函数 F̂、起始门槛 t₁。然后任务一个一个来：</p>
  <ul>
    <li>按当前 κ 和当前门槛决定问哪些 verifier，得到分数 s；若 F̂(s) ≥ t 就放行。</li>
    <li>只有放行的题才看标签。放错了门槛升 γ(1 − α)，放对了降 γα（γ = {GAMMA}）。</li>
    <li>每题花费 C 和预算 B 比：κ ← max(0, κ + η(C − B))，η = {ETA0} × κ₁ / B。</li>
  </ul>
  <p>保证是确定性的：任何任务序列下，前 T 个任务里放错的数量 ≤ α × 放行数 + (1 − t₁)/γ + 1。所以放行得多时，累计 FDP 会趋近 α 以下，但不保证每一段时间都低于 α。</p>
  <p><b>相对上一版的两处修正：</b>只做 FDR。上一版的 FPR 在线更新用了每道错题的标签，包括没放行的，这和 Algorithm 2「只看放行题的标签」不一致；在只看放行题标签的情况下，FPR 的分母（全部错题数）无从得知，所以不做。第二，加了两条有分布变化的流，和图表上把在线（流上的累计 FDP）和离线（测试集上的 FDR）分开标注。</p>
  {table(['流', '怎么来的'], ''.join(tr(r, num_from=99) for r in [
    ['平稳流（和草稿一样）', f'从这个 generator 的校准集 + 测试集里有放回地抽 {T} 个'],
    ['中途换 generator', f'前一半同上；后一半换成另一个 generator 在同一批题上的答案（gpt-oss → Qwen3，Qwen3 → Sonnet，Sonnet → gpt-oss），模型和起点都还是按原 generator 拟合的'],
    ['难题在后', '同样的抽样，但按题目难度（三个 generator 里答错的比例）从易到难排序'],
  ]), num_from=99)}
  <p>预算两档：f = {", ".join(f"{f:g}" for f in FRACS)}（B = f × 问满 5 个 verifier 的平均成本）。α：GPQA、QK 取 {", ".join(f"{a:g}" for a in ALPHAS)}；MATH 取 {", ".join(f"{a:g}" for a in ALPHAS_MATH)}。</p>
</section>
<section id="s2">
  <h2>2. 结果</h2>
  <h3>主要结论</h3>
  <ul><li>累计错误上界：{nb} 次运行里有 {bad} 次违反 errs ≤ αN + (1 − t₁)/γ + 1（理论上应为 0）。</li>{''.join(f'<li>{html.escape(x)}</li>' for x in hl)}</ul>
  {legend_streams()}
  {row_alpha(acc, '1', 'fdp', '2.1 流上的累计 FDP vs α（f = 1）；灰色虚线是 y = α')}
  {row_alpha(acc, '0.25', 'fdp', '2.2 同上，f = 0.25')}
  {row_alpha(acc, '1', 'fdp_second_half', '2.3 只看后一半任务的 FDP（f = 1）：分布变了以后的局部表现', with_offline=False)}
  {row_alpha(acc, '1', 'rel', '2.4 放行比例（f = 1）')}
  <h3>2.5 累计 FDP 随时间（f = 1；GPQA、QK α = 0.1，MATH α = 0.05）</h3>
  {legend_streams(offline=False)}
  {row_running(acc, '1', a_main)}
  <h3>2.6 花费 / 预算</h3>
  {table(['数据集', '流']+[f'f={f:g}' for f in FRACS], ''.join(tr([dn, STREAM_NAME[st]]+[pct(np.mean([avg(acc, ds, st, f"{f:g}", a, "cost_over_B") for a in al_for(ds)]), 0) for f in FRACS], num_from=2) for ds, dn in DS for st in STREAM_NAME), num_from=2)}
</section>
<section id="s3">
  <h2>3. 附录：按 generator（f = 1）</h2>
  <p>每格：累计 FDP / 放行比例 / 后一半任务的 FDP。</p>
  {per_gen_table(acc, '1')}
  <p>复现：<code>python -m vgx.conformal_online run {html.escape(str(res_dir))} --reps {reps}</code>，然后 <code>python -m vgx.conformal_online_report {html.escape(str(res_dir))} {html.escape(str(out_html))}</code>。</p>
</section>
</main>'''
    Path(out_html).parent.mkdir(parents=True, exist_ok=True)
    Path(out_html).write_text(body)
    print('wrote', out_html)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('res')
    ap.add_argument('out')
    a = ap.parse_args(argv)
    build(a.res, a.out)


if __name__ == '__main__':
    main()

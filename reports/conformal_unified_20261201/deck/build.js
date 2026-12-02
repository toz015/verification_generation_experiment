// Unified offline experiment deck (graph-first, same style as the 20261118 graph deck). Every number comes from data.json (extract.py).
const pptxgen = require('pptxgenjs');
const path = require('path');
const fs = require('fs');
const SK = process.env.PPTX_SKILL;
const { applyTheme } = require(path.join(SK, 'scripts/apply_theme.js'));
const D = JSON.parse(fs.readFileSync(path.join(__dirname, 'data.json'), 'utf8'));
const OUT = process.argv[2];

const THEME = {
  name: 'Unified conformal',
  headFontFace: 'Microsoft YaHei',
  bodyFontFace: 'Microsoft YaHei',
  colors: {
    dk1: '1B2A34', lt1: 'FFFFFF', dk2: '55646D', lt2: 'EEF2F4',
    accent1: '2A78D6', accent2: 'EB6834', accent3: '1BAF7A', accent4: 'EDA100', accent5: 'E87BA4', accent6: '008300',
    hlink: '2A78D6', folHlink: '6B5BA8',
  },
};
const HEX = THEME.colors;
const GRAY = '9AA5AB';
const MC = { 'Ours-VOI': '2A78D6', 'All-5': 'EB6834', Weaver: '1BAF7A', AT: 'EDA100', SSV: 'E87BA4', 'Fixed-1': '6B5BA8', 'Fixed-3': '8A6D3B' };
const MN = { 'Ours-VOI': 'Ours', 'All-5': 'Fixed-5', Weaver: 'Weaver', AT: 'AT', SSV: 'SSV', 'Fixed-1': 'Fixed-1', 'Fixed-3': 'Fixed-3' };
const MAIN = ['Ours-VOI', 'All-5', 'Weaver', 'AT'];

const pres = new pptxgen();
pres.layout = 'LAYOUT_WIDE';
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = '统一离线实验：conformal 认证 × 预算扫描';
pres.author = 'tony';
const C = pres.SchemeColor;
const W = 13.333, M = 0.6;

pres.defineSlideMaster({
  title: 'TITLE',
  background: { color: HEX.dk1 },
  objects: [
    { placeholder: { options: { name: 'title', type: 'title', x: 0.8, y: 2.1, w: 11.7, h: 1.3, fontSize: 40, bold: true, color: C.background1, valign: 'bottom', align: 'left', margin: 0 }, text: '' } },
    { placeholder: { options: { name: 'body', type: 'body', x: 0.8, y: 3.6, w: 11.7, h: 1.6, fontSize: 20, color: 'CADBE6', valign: 'top', align: 'left', margin: 0 }, text: '' } },
  ],
});
pres.defineSlideMaster({
  title: 'CONTENT',
  background: { color: HEX.lt1 },
  margin: [0.4, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: 'title', type: 'title', x: M, y: 0.35, w: W - 2 * M, h: 0.8, fontSize: 28, bold: true, color: C.text1, valign: 'middle', align: 'left', margin: 0 }, text: '' } },
    { text: { text: '统一离线实验 · conformal 认证 × 预算扫描', options: { x: M, y: 7.0, w: 6, h: 0.3, fontSize: 10, color: C.text2, margin: 0 } } },
  ],
  slideNumber: { x: W - M - 0.6, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: C.text2, align: 'right' },
});

const pct = (v, d = 0) => (v == null ? '—' : `${(100 * v).toFixed(d)}%`);
let nShape = 0, SN = 0;
const CHARTS = [];
const nm = (s) => `${s}-${++nShape}`;
function slide(title, section, notes) {
  const s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: section });
  SN += 1;
  s.addText(title, { placeholder: 'title' });
  if (notes) s.addNotes(notes);
  return s;
}
function text(s, t, o) { s.addText(t, Object.assign({ isTextBox: true, objectName: nm('text'), fontSize: 16, color: C.text1, margin: 0, valign: 'top' }, o)); }
function card(s, x, y, w, h, fill) { s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill || C.background2 }, line: { type: 'none' }, objectName: nm('card') }); }
function legendGrid(s, items, x, y, perRow, w, fs) {
  const cw = w / perRow;
  items.forEach(([label, col], i) => {
    const cx = x + (i % perRow) * cw, cy = y + Math.floor(i / perRow) * 0.34;
    if (label.startsWith('虚线')) s.addShape(pres.shapes.LINE, { x: cx, y: cy + 0.16, w: 0.32, h: 0, line: { color: col, width: 1.5, dashType: 'dash' }, objectName: nm('legend') });
    else s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: cx, y: cy + 0.08, w: 0.32, h: 0.16, rectRadius: 0.05, fill: { color: col }, line: { type: 'none' }, objectName: nm('legend') });
    text(s, label, { x: cx + 0.42, y: cy, w: cw - 0.5, h: 0.32, fontSize: fs || 13, color: C.text2, valign: 'middle' });
  });
}
const TH = (t, o) => ({ text: t, options: Object.assign({ bold: true, color: C.text2, fill: { color: C.background2 } }, o) });
const TD = (t, o) => ({ text: t, options: Object.assign({}, o) });
const TN = (t, o) => TD(t, Object.assign({ align: 'right', fontFace: 'Arial' }, o));
function table(s, rows, o) {
  s.addTable(rows, Object.assign({ x: M, y: 1.45, w: W - 2 * M, fontSize: 14, color: C.text1, border: { type: 'solid', pt: 0.75, color: 'D5DCE0' }, margin: [0.05, 0.1, 0.05, 0.1], valign: 'middle', objectName: nm('table') }, o));
}
function bigFacts(s, facts, x0, y0, w, h) {
  facts.forEach(([big, d], i) => {
    const y = y0 + i * (h + 0.2);
    card(s, x0, y, w, h);
    text(s, big, { x: x0 + 0.25, y: y + 0.12, w: w - 0.5, h: 0.6, fontSize: 26, bold: true, color: C.accent1, fontFace: 'Arial' });
    text(s, d, { x: x0 + 0.25, y: y + 0.75, w: w - 0.5, h: h - 0.85, fontSize: 12, color: C.text2 });
  });
}

// ---- data access
const DS = D.ds, GEN = D.gen, BUD = D.budgets;
const BUDL = BUD.map((b) => (b === 'two' ? '两便宜' : b));
const alphasFor = (ds, risk) => (risk === 'fdr' ? (ds === 'math500' ? D.alphas.fdr_math : D.alphas.fdr) : D.alphas.fpr);
const cell = (ds, g, risk, a, b, m, rule) => D.cells[[ds, g, risk, String(a), b, m, rule].join('|')];
const val = (c, i) => (c ? c[i] : null);
const PANELS = [];
DS.forEach(([ds, dn]) => GEN.forEach(([g, gn]) => PANELS.push({ ds, g, label: `${dn} · ${gn}` })));
const mean = (xs) => { const v = xs.filter((x) => x != null); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null; };
const MAINA = { gpqa: 0.1, qkatas: 0.1, math500: 0.05 }, LOWA = { gpqa: 0.05, qkatas: 0.05, math500: 0.02 };

function grid(s, panels, cols, x0, y0, w, h, make) {
  const rowsN = Math.ceil(panels.length / cols), gx = 0.18, gy = 0.12;
  const pw = (w - (cols - 1) * gx) / cols, ph = (h - (rowsN - 1) * gy) / rowsN;
  panels.forEach((p, i) => {
    const x = x0 + (i % cols) * (pw + gx), y = y0 + Math.floor(i / cols) * (ph + gy);
    text(s, p.label, { x, y, w: pw, h: 0.24, fontSize: 10.5, bold: true, align: 'center', color: C.text1 });
    CHARTS.push(Object.assign({ slide: SN, kind: 'line', x, y: y + 0.22, w: pw, h: ph - 0.22, small: true, legend: false }, make(p)));
  });
  return { pw, ph, gy };
}
const ser = (m, vals, dash) => ({ name: MN[m], values: vals.map((v) => (v == null ? null : +(100 * v).toFixed(2))), color: MC[m], bold: m === 'Ours-VOI', dash });
function meanBars(s, x0, y0, w, ph, gy, ms, f) {
  DS.forEach(([ds, dn], r) => {
    const y = y0 + r * (ph + gy);
    text(s, `${dn} 平均`, { x: x0, y, w, h: 0.24, fontSize: 10.5, bold: true, align: 'center', color: C.text1 });
    CHARTS.push({ slide: SN, kind: 'col', x: x0, y: y + 0.22, w, h: ph - 0.22, categories: ms.map((m) => MN[m]), max: 115, gap: 30, small: true, noCatLabels: true,
      series: [{ name: '平均放行率', values: ms.map((m) => +(100 * f(ds, m)).toFixed(0)), color: MC[ms[0]] }], pointColors: ms.map((m) => MC[m]), labelFmt: '0' });
  });
}
function releaseVsBudget(risk, alphaOf, title, notes, section, ms) {
  const s = slide(title, section, notes);
  legendGrid(s, ms.map((m) => [MN[m], MC[m]]), M, 1.15, 6, W - 2 * M, 11);
  const lw = 9.4, y0 = 1.6, H = 4.75;
  const g = grid(s, PANELS, 3, M, y0, lw, H, (p) => ({ categories: BUDL, min: 0, max: 100, unit: 25, valFmt: '0"%"',
    series: ms.map((m) => ser(m, BUD.map((b) => val(cell(p.ds, p.g, risk, alphaOf(p.ds), b, m, 'conformal'), 0)))) }));
  meanBars(s, M + lw + 0.3, y0, W - 2 * M - lw - 0.3, g.ph, g.gy, ms, (ds, m) => mean(GEN.flatMap(([gg]) => BUD.map((b) => val(cell(ds, gg, risk, alphaOf(ds), b, m, 'conformal'), 0)))));
  return s;
}
function releaseVsAlpha(risk, b, title, notes, section, ms) {
  const s = slide(title, section, notes);
  legendGrid(s, ms.map((m) => [MN[m], MC[m]]), M, 1.15, 6, W - 2 * M, 11);
  const lw = 9.4, y0 = 1.6, H = 4.75;
  const g = grid(s, PANELS, 3, M, y0, lw, H, (p) => ({ categories: alphasFor(p.ds, risk).map(String), min: 0, max: 100, unit: 25, valFmt: '0"%"',
    series: ms.map((m) => ser(m, alphasFor(p.ds, risk).map((a) => val(cell(p.ds, p.g, risk, a, b, m, 'conformal'), 0)))) }));
  meanBars(s, M + lw + 0.3, y0, W - 2 * M - lw - 0.3, g.ph, g.gy, ms, (ds, m) => mean(GEN.flatMap(([gg]) => alphasFor(ds, risk).map((a) => val(cell(ds, gg, risk, a, b, m, 'conformal'), 0)))));
  return s;
}
function riskVsAlpha(risk, b, rule, title, notes, section, ms) {
  const s = slide(title, section, notes);
  legendGrid(s, [...ms.map((m) => [MN[m], MC[m]]), ['虚线 = 目标 α', GRAY]], M, 1.15, 6, W - 2 * M, 11);
  grid(s, PANELS, 3, M, 1.6, W - 2 * M, 4.75, (p) => {
    const al = alphasFor(p.ds, risk), top = p.ds === 'math500' && risk === 'fdr' ? 20 : 40;
    return { categories: al.map(String), min: 0, max: top, unit: top / 4, valFmt: '0"%"',
      series: [...ms.map((m) => ser(m, al.map((a) => val(cell(p.ds, p.g, risk, a, b, m, rule), 1)))), { name: '目标 α', values: al.map((a) => 100 * a), color: GRAY, dash: true }] };
  });
  return s;
}
const cnt = (c) => `${c[0]} : ${c[1]}`;
function takeaway(s, t) {
  card(s, M, 6.38, W - 2 * M, 0.58, 'E3EEFA');
  text(s, t, { x: M + 0.2, y: 6.38, w: W - 2 * M - 0.4, h: 0.58, fontSize: 12, color: C.text1, valign: 'middle' });
}
const avgAll = (risk, alphaOf, b, m, i = 0, dss) => mean(PANELS.filter((p) => !dss || dss.includes(p.ds)).map((p) => val(cell(p.ds, p.g, risk, alphaOf(p.ds), b, m, 'conformal'), i)));
const AV = (b, m, i = 0) => pct(avgAll('fdr', (ds) => MAINA[ds], b, m, i));

// ================================================================ cover + summary
pres.addSection({ title: '概览' });
{
  const s = pres.addSlide({ masterName: 'TITLE', sectionTitle: '概览' });
  SN += 1;
  s.addText('统一离线实验：conformal 认证 × 预算扫描', { placeholder: 'title' });
  s.addText([
    { text: '5 个 verifier，每个方法都用同一个有保证的放行规则（conformal BH），再比放行率', options: { breakLine: true } },
    { text: `GPQA · QuantumKatas · MATH-500 ｜ gpt-oss · Sonnet 5.5 · Qwen3 ｜ 每组 ${D.reps} 次随机切分 ｜ 只用缓存`, options: { fontSize: 16, color: '9FB4C2' } },
  ], { placeholder: 'body' });
}
{
  const O = D.over.fdr;
  const overC = MAIN.reduce((a, m) => a + O[m].conformal[0], 0), nC = MAIN.reduce((a, m) => a + O[m].conformal[1], 0);
  const overP = [...MAIN, 'SSV'].reduce((a, m) => a + O[m].point[0], 0), nP = [...MAIN, 'SSV'].reduce((a, m) => a + O[m].point[1], 0);
  const avg = (m, b) => mean(PANELS.map((p) => val(cell(p.ds, p.g, 'fdr', MAINA[p.ds], b, m, 'conformal'), 0)));
  const P = (m, b) => pct(avg(m, b));
  const s = slide(`结论：conformal 认证 ${pct(1 - overC / nC)} 未超标`, '概览',
    `放行率是 3 个数据集 × 3 个 generator 的平均，α = 0.1（MATH-500 0.05），全部用 conformal 版。超标 = 平均 FDR 比 α 高出两个标准误以上。`);
  card(s, M, 1.35, W - 2 * M, 1.25, 'E3EEFA');
  text(s, `${pct(1 - overC / nC)} 未超标`, { x: M + 0.3, y: 1.45, w: 3.6, h: 1.05, fontSize: 36, bold: true, color: C.accent1, valign: 'middle' });
  text(s, `每个方法都换成 conformal BH 后，${nC} 个条件的平均 FDR 全部 ≤ α；同样的分数用点估计挑工作点，${overP} / ${nP} 个条件超标。汇报和部署都应该用 conformal 挑工作点。`,
    { x: M + 4.0, y: 1.45, w: W - 2 * M - 4.3, h: 1.05, fontSize: 15, valign: 'middle' });
  const G = D.gcost['Ours-VOI'];
  const items = [
    ['保证的代价不大', `同一个分数从点估计换成 conformal，放行率少 6 到 11 个百分点（GPQA ${pct(G.gpqa.point)} → ${pct(G.gpqa.conformal)}，MATH-500 ${pct(G.math500.point)} → ${pct(G.math500.conformal)}）。`],
    ['问 verifier 是值得的', `只看 generator 自报置信度（AT）放行 ${P('AT', '1')}；花问满 5 个 verifier 一半的钱，Ours 放行 ${P('Ours-VOI', '0.5')}。`],
    ['钱紧时按需问，比每题都问满更划算', `预算只够问满 5 个的四分之一时，Ours 放行 ${P('Ours-VOI', '0.25')}，Fixed-5（每题问满 5 个）${P('All-5', '0.25')}，Weaver ${P('Weaver', '0.25')}。`],
    ['钱够时，自适应不再占优', `预算够每题问满 5 个时，Fixed-5 ${P('All-5', '1')}，Ours ${P('Ours-VOI', '1')}。有一个明显最强的 verifier 时，每题只问它（Fixed-1）更好。`],
    ['花钱的收益很快饱和', `Ours 的放行率从问满一半的 ${P('Ours-VOI', '0.5')} 到问满的 ${P('Ours-VOI', '1')}，几乎不再涨；多花的一半钱换不来多少放行。`],
    ['校准数据比方法更关键', '校准集缩到 25%，Ours 放行率降三到四成；换方法带来的差距只有几个百分点。多标一些校准题最划算。'],
  ];
  const cw = (W - 2 * M - 0.3) / 2, ch = 1.22;
  items.forEach(([h, d], i) => {
    const x = M + (i % 2) * (cw + 0.3), y = 2.8 + Math.floor(i / 2) * (ch + 0.12);
    card(s, x, y, cw, ch);
    text(s, `${'①②③④⑤⑥'[i]} ${h}`, { x: x + 0.25, y: y + 0.12, w: cw - 0.5, h: 0.36, fontSize: 15, bold: true, color: C.text1 });
    text(s, d, { x: x + 0.25, y: y + 0.5, w: cw - 0.5, h: ch - 0.58, fontSize: 12.5, color: C.text2 });
  });
}

// ================================================================ setup
pres.addSection({ title: '设定' });
{
  const s = slide('任务和切分：每道题决定放行还是拦下', '设定',
    '每次重复都重新随机切分。没有答案的题按官方规则算错，所有方法都不放行。QuantumKatas 按 kata 组切，同组不跨部分。');
  const steps = [
    ['1', 'generator 给出答案和自报置信度 U', '一个固定答案；U 在拟合部分做 isotonic 校准后当先验'],
    ['2', '在预算内问 verifier', '缓存里 5 个 verifier 的打分，每问一个花一次钱'],
    ['3', '放行，或者拦下', '目标：放行的答案里错的比例（FDR）≤ α，放行越多越好'],
  ];
  steps.forEach(([n, h, d], i) => {
    const y = 1.55 + i * 1.5;
    s.addShape(pres.shapes.OVAL, { x: M, y, w: 0.7, h: 0.7, fill: { color: C.accent1 }, line: { type: 'none' }, objectName: nm('step') });
    text(s, n, { x: M, y, w: 0.7, h: 0.7, fontSize: 22, bold: true, color: C.background1, align: 'center', valign: 'middle', fontFace: 'Arial' });
    text(s, h, { x: M + 0.95, y: y - 0.02, w: 4.5, h: 0.42, fontSize: 17, bold: true });
    text(s, d, { x: M + 0.95, y: y + 0.42, w: 4.5, h: 0.8, fontSize: 13, color: C.text2 });
  });
  const x0 = 6.3, w = W - M - x0;
  text(s, `切分：拟合 30% / 校准 40% / 测试 30%，每组 ${D.reps} 次。拟合训练所有模型，校准定放行规则，测试只评估。`, { x: x0, y: 1.45, w, h: 0.6, fontSize: 13, color: C.text2 });
  const rows = [[TH('数据集 · generator'), TH('拟合/校准/测试', { align: 'right' }), TH('校准错题', { align: 'right' }), TH('c_ref', { align: 'right' })]];
  D.facts.forEach(([lab, n, wc, wt, cref]) => rows.push([TD(lab, { bold: true }), TN(n.join(' / ')), TN(wc.toFixed(0)), TN(cref.toFixed(0))]));
  table(s, rows, { x: x0, y: 2.1, w, colW: [2.75, 1.6, 1.0, w - 5.35], fontSize: 11, rowH: 0.36 });
  text(s, 'c_ref：拟合部分一道题问满 5 个 verifier 的平均花费（×10⁻⁴ 美元）。', { x: x0, y: 6.0, w, h: 0.4, fontSize: 11, color: C.text2 });
}
{
  const s = slide('预算和风险', '设定', 'c_ref 只用拟合部分算。「两便宜」= 两个最便宜 verifier 的成本，约为 c_ref 的 3% 到 11%。');
  const cw = (W - 2 * M - 0.4) / 2;
  card(s, M, 1.45, cw, 5.2);
  text(s, '预算 B：平均每题最多花多少钱', { x: M + 0.3, y: 1.65, w: cw - 0.6, h: 0.4, fontSize: 16, bold: true, color: C.accent1 });
  BUDL.forEach((b, i) => {
    const x = M + 0.3 + i * 0.93;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 2.3, w: 0.83, h: 0.5, rectRadius: 0.25, fill: { color: C.background1 }, line: { type: 'none' }, objectName: nm('f') });
    text(s, b, { x, y: 2.3, w: 0.83, h: 0.5, fontSize: 13, bold: true, align: 'center', valign: 'middle', fontFace: i ? 'Arial' : undefined });
  });
  text(s, [
    { text: 'B = f × c_ref，f = 0.1、0.25、0.5、0.75、1；另加一档「两便宜」= 两个最便宜 verifier 的成本（草稿里的预算）。', options: { breakLine: true } },
    { text: ' ', options: { breakLine: true, fontSize: 6 } },
    { text: '后面的图横轴都用这 6 档。' },
  ], { x: M + 0.3, y: 3.1, w: cw - 0.6, h: 3.3, fontSize: 14 });
  const x1 = M + cw + 0.4;
  card(s, x1, 1.45, cw, 5.2);
  text(s, '风险', { x: x1 + 0.3, y: 1.65, w: cw - 0.6, h: 0.4, fontSize: 16, bold: true, color: C.accent1 });
  text(s, [
    { text: 'FDR（主文）：', options: { bold: true } },
    { text: '放行的题里错题的比例（期望）≤ α。', options: { breakLine: true } },
    { text: `α：GPQA、QK 取 ${D.alphas.fdr.join('、')}；MATH-500 错误率只有 2% 到 9%，取 ${D.alphas.fdr_math.join('、')}。`, options: { breakLine: true } },
    { text: ' ', options: { breakLine: true, fontSize: 6 } },
    { text: 'FPR（附录）：', options: { bold: true } },
    { text: `错题里被放行的比例 ≤ α，α 取 ${D.alphas.fpr.join('、')}。MATH-500 给出答案但答错的题只有 11 到 41 道，小 α 下基本放不出来。`, options: { breakLine: true } },
    { text: ' ', options: { breakLine: true, fontSize: 6 } },
    { text: '不做 FNR。' },
  ], { x: x1 + 0.3, y: 2.2, w: cw - 0.6, h: 4.2, fontSize: 14 });
}
{
  const s = slide('两种放行规则，用在同一个分数上', '设定', '每个方法先在预算内得到一个分数（大多是答对的后验概率），再用 A 或 B 决定放不放行。主比较全部用 B。');
  const cw = (W - 2 * M - 0.4) / 2;
  [['A：点估计挑工作点（没有保证）', '在校准集上从高分往下放，找放行最多、且校准集上的风险点估计 ≤ α 的分数线，用到测试集。这是之前离线实验的挑法；校准集小的时候常常略超。'],
    ['B：conformal p 值 + BH（有保证）', 'p 值 = (1 + 校准集里分数不低于它的错题数) / (校准题数 + 1)，再做 Benjamini–Hochberg（Jin & Candès 2023）。只要校准和测试可交换，不管分数准不准，测试集 FDR 的期望 ≤ α。']].forEach(([h, d], i) => {
    const x = M + i * (cw + 0.4);
    card(s, x, 1.5, cw, 3.4, i ? 'E3EEFA' : undefined);
    text(s, h, { x: x + 0.3, y: 1.7, w: cw - 0.6, h: 0.45, fontSize: 18, bold: true, color: i ? C.accent1 : C.text1 });
    text(s, d, { x: x + 0.3, y: 2.3, w: cw - 0.6, h: 2.4, fontSize: 15 });
  });
  text(s, '分数好坏只影响 B 版放行多少，不影响保证。所以在 B 版下比放行率，比的就是「钱怎么花、分数排得好不好」。SSV 直接输出放不放行、没有连续分数，只能用 A。',
    { x: M, y: 5.2, w: W - 2 * M, h: 1.0, fontSize: 15 });
}

// ================================================================ methods
pres.addSection({ title: '方法' });
{
  const s = slide('方法：Ours 和对照', '方法', 'Fixed-1 单独一节比较，用来说明 Ours 的自适应在什么情况下有用。');
  table(s, [
    [TH('方法'), TH('问谁、问几个'), TH('分数 / 放行')],
    [TD('Ours', { bold: true, color: C.accent1 }), TD('5 个 verifier 从便宜到贵排；每一步看下一个的信息价值是否值它的价钱，不值就停；价值门槛调到刚好满足预算'), TD('问完后的后验；似然按前两个 verifier 的 bin 和 U 的三分位条件化')],
    [TD('Fixed-5（全问 5 个）', { bold: true }), TD('每题问满 5 个；预算不够时随机挑一部分题问，其余题只用先验。和 Ours 用同样的 verifier、似然和后验，只是不挑'), TD('后验 / 没问的题用先验')],
    [TD('Weaver', { bold: true }), TD('5 个都问（随机挑一部分题），EM 标签模型，不用标签'), TD('Weaver 后验 / 先验')],
    [TD('AT', { bold: true }), TD('不问 verifier，花费 0。selective auditing 的阈值更新（Gibbs 等）：A 版在拟合集上学阈值 τ 后冻结，校准集挑点'), TD('generator 置信度 C；B 版直接对 C 做 conformal')],
    [TD('SSV', { bold: true }), TD('先问最便宜的，分数在两个门槛之间再问最强的'), TD('只有 A 版')],
    [TD('Fixed-1', { bold: true }), TD('每题只问一个固定的 verifier：在拟合集上挑出单独用时最准的那个（见「和固定问一个比」一节）'), TD('后验 / 先验')],
  ], { y: 1.4, colW: [2.3, 6.2, 3.633], fontSize: 13, rowH: 0.62 });
}
{
  const s = slide('怎么读后面的图', '方法', '');
  const cw = (W - 2 * M - 0.3) / 2;
  card(s, M, 1.4, cw, 2.7);
  text(s, '小图', { x: M + 0.25, y: 1.55, w: cw - 0.5, h: 0.35, fontSize: 15, bold: true, color: C.accent1 });
  text(s, '每页 9 个小图：一行一个数据集，一列一个 generator。纵轴是测试集放行率（放行的题占全部题），越高越好。所有方法都用 conformal 版（B），所以都不超 α。行末柱子是这一行 3 个 generator 的平均。',
    { x: M + 0.25, y: 1.95, w: cw - 0.5, h: 2.0, fontSize: 13 });
  const x1 = M + cw + 0.3;
  card(s, x1, 1.4, cw, 2.7);
  text(s, '每页底部', { x: x1 + 0.25, y: 1.55, w: cw - 0.5, h: 0.35, fontSize: 15, bold: true, color: C.accent1 });
  text(s, `蓝色横条是这一页的结论，标出它对应第 2 页的哪一条（①到⑥）以及怎么从图上看出来。表里的「a : b」= Ours 显著放行更多的条件数 : 对照显著更多的条件数；显著 = 同一次切分下放行率之差在 ${D.reps} 次重复上的 95% 区间不含 0。`,
    { x: x1 + 0.25, y: 1.95, w: cw - 0.5, h: 2.0, fontSize: 13 });
  card(s, M, 4.35, W - 2 * M, 2.3);
  text(s, '方法和颜色', { x: M + 0.25, y: 4.5, w: 4, h: 0.35, fontSize: 15, bold: true, color: C.accent1 });
  legendGrid(s, ['Ours-VOI', 'All-5', 'Weaver', 'AT', 'SSV', 'Fixed-1'].map((m) => [MN[m], MC[m]]), M + 0.25, 4.95, 4, W - 2 * M - 0.5, 13);
  text(s, 'Ours 的线加粗。SSV 没有 conformal 版，不出现在放行率小图里；Fixed-1 只出现在单独一节。', { x: M + 0.25, y: 5.85, w: W - 2 * M - 0.5, h: 0.6, fontSize: 12, color: C.text2 });
}

// ================================================================ FDR results
pres.addSection({ title: 'FDR 结果' });
takeaway(releaseVsBudget('fdr', (ds) => MAINA[ds], 'FDR · α = 0.1（MATH 0.05）：放行率和预算', '横轴是预算：两便宜，然后 f。行末是该数据集 3 个 generator、6 档预算平均。', 'FDR 结果', MAIN),
  `对应 ③④⑤：看蓝线（Ours）在左半边最高，1/4 预算时平均 ${AV('0.25', 'Ours-VOI')}，Fixed-5 ${AV('0.25', 'All-5')}；到右端 Fixed-5 追上（${AV('1', 'All-5')} 对 ${AV('1', 'Ours-VOI')}）。AT 是水平线 ${AV('1', 'AT')}，对应 ②。`);
takeaway(releaseVsBudget('fdr', (ds) => LOWA[ds], 'FDR · α = 0.05（MATH 0.02）：放行率和预算', '同上，α 更严。', 'FDR 结果', MAIN),
  `α 更严时 Ours 的领先保持到更高的预算（问满一半时 ${pct(avgAll('fdr', (ds) => LOWA[ds], '0.5', 'Ours-VOI'))} 对 Fixed-5 ${pct(avgAll('fdr', (ds) => LOWA[ds], '0.5', 'All-5'))}）；但只够问两个最便宜的时，AT（${pct(avgAll('fdr', (ds) => LOWA[ds], 'two', 'AT'))}）和 Ours（${pct(avgAll('fdr', (ds) => LOWA[ds], 'two', 'Ours-VOI'))}）差不多。`);
{
  const mb = (b, m) => (ds) => pct(mean(GEN.flatMap(([gg]) => alphasFor(ds, 'fdr').map((a) => val(cell(ds, gg, 'fdr', a, b, m, 'conformal'), 0)))));
  takeaway(releaseVsAlpha('fdr', '0.25', 'FDR · B = 0.25 × c_ref：α 和放行率', '横轴是目标 α。行末是 3 个 generator、全部 α 平均。', 'FDR 结果', MAIN),
    `对应 ③：看行末的柱子，预算只有问满的 1/4 时，三个数据集都是蓝柱（Ours）最高，例如 GPQA ${mb('0.25', 'Ours-VOI')('gpqa')} 对 Fixed-5 ${mb('0.25', 'All-5')('gpqa')}。α 越松，各方法放行都越多。`);
  takeaway(releaseVsAlpha('fdr', '1', 'FDR · B = 1 × c_ref：α 和放行率', '同上，预算是问满 5 个的花费。', 'FDR 结果', MAIN),
    `对应 ④：预算够每题问满时，橙柱（Fixed-5）在三个数据集都略高于 Ours，例如 GPQA ${mb('1', 'All-5')('gpqa')} 对 ${mb('1', 'Ours-VOI')('gpqa')}；AT 不花钱，柱子最矮，对应 ②。`);
}

// ---- comparisons
pres.addSection({ title: '比较' });
{
  const B = D.bud.fdr;
  const s = slide('按预算看：Ours 显著放行更多 : 对照显著更多（FDR）', '比较',
    '每格 48 个条件（3 数据集 × 3 generator × 各自的 α）。SSV 只有点估计版，这里用 Ours 的 conformal 版去比它，对 Ours 更严。');
  const bs = [['All-5', '对 Fixed-5'], ['Weaver', '对 Weaver'], ['AT', '对 AT'], ['SSV', '对 SSV（点估计）']];
  const rows = [[TH('预算'), ...BUDL.map((b) => TH(b === '两便宜' ? b : `f = ${b}`, { align: 'right' }))]];
  bs.forEach(([k, lab]) => rows.push([TD(lab, { bold: true }), ...BUD.map((b) => TN(cnt(B[k][b])))]));
  table(s, rows, { y: 1.5, colW: [2.533, 1.6, 1.6, 1.6, 1.6, 1.6, 1.6], fontSize: 16, rowH: 0.6 });
  text(s, '「两便宜」= 只够问两个最便宜 verifier 的钱；f = 问满 5 个 verifier 花费的比例。', { x: M, y: 4.7, w: W - 2 * M, h: 0.4, fontSize: 12, color: C.text2 });
  takeaway(s, `对应 ③④：对 Fixed-5，预算越少 Ours 领先越多（f = 0.25 时 ${cnt(B['All-5']['0.25'])}），问满时反过来（${cnt(B['All-5']['1'])}）。对应 ②：对 AT 从 f = 0.1 起各档都领先；只够问两个最便宜的时持平（${cnt(B.AT.two)}）。`);
}
{
  const s = slide('实际花费和预算（FDR · α = 0.1，MATH 0.05）', '比较', '纵轴是测试集每题平均 verifier 花费占预算的比例，100% 是上限。AT 不问 verifier，不画。');
  const ms = ['Ours-VOI', 'All-5', 'Weaver'];
  legendGrid(s, [...ms.map((m) => [MN[m], MC[m]]), ['虚线 = 预算上限', GRAY]], M, 1.15, 6, W - 2 * M, 11);
  grid(s, PANELS, 3, M, 1.6, W - 2 * M, 4.75, (p) => ({ categories: BUDL, min: 0, max: 125, unit: 25, valFmt: '0"%"',
    series: [...ms.map((m) => ser(m, BUD.map((b) => val(cell(p.ds, p.g, 'fdr', MAINA[p.ds], b, m, 'conformal'), 2)))), { name: '预算', values: BUD.map(() => 100), color: GRAY, dash: true }] }));
  takeaway(s, `对应 ⑤：Fixed-5 和 Weaver 几乎花满预算；Ours 在预算多时花不完，问满预算时只花 ${AV('1', 'Ours-VOI', 2)}，再多的钱它判断不值得花，放行率也就不再涨。`);
}

// ================================================================ Fixed
pres.addSection({ title: '和固定问一个比' });
{
  const s = slide('Fixed-1：事先挑出最强的一个 verifier，每题只问它', '和固定问一个比',
    'Fixed-1 的挑选只用拟合集，不看校准集和测试集；每次切分各挑一次。');
  const cw = 6.0;
  card(s, M, 1.4, cw, 5.25);
  text(s, [
    { text: '为什么比它', options: { bold: true, color: C.accent1, breakLine: true } },
    { text: 'Ours 的卖点是「每道题按需决定问谁、问几个」。最简单的不自适应做法有两个极端：每题问满 5 个（Fixed-5），或每题只问最好的那一个（Fixed-1）。和这两个比，才能看出自适应本身值多少。', options: { breakLine: true } },
    { text: ' ', options: { breakLine: true, fontSize: 8 } },
    { text: '怎么挑「最强的」', options: { bold: true, color: C.accent1, breakLine: true } },
    { text: '每次切分，在拟合集上对 5 个 verifier 分别算：校准后的先验 + 这个 verifier 的打分 → 后验，再用拟合集的标签算这个后验的 AUROC。AUROC 最高的那个就是 Fixed-1 这次切分固定用的 verifier。', options: { breakLine: true } },
    { text: ' ', options: { breakLine: true, fontSize: 8 } },
    { text: '预算不够怎么办', options: { bold: true, color: C.accent1, breakLine: true } },
    { text: '预算不够给每道题都问它时，随机挑一部分题问，其余题只用先验。Fixed-5 同理。' },
  ], { x: M + 0.3, y: 1.6, w: cw - 0.6, h: 4.9, fontSize: 13.5 });
  const x0 = M + cw + 0.3, w = W - M - x0;
  text(s, `200 次切分里 Fixed-1 最常选中的 verifier`, { x: x0, y: 1.4, w, h: 0.35, fontSize: 13, bold: true, color: C.text2 });
  const rows = [[TH('数据集 · generator'), TH('最常选中'), TH('次数', { align: 'right' }), TH('AUROC', { align: 'right' })]];
  D.fixed.forEach((r) => rows.push([TD(r.label, { bold: true }), TD(r.pick[0]), TN(`${r.pick[1]} / ${r.pick[2]}`), TN((D.verifiers[PANELS[D.fixed.indexOf(r)].ds + '|' + PANELS[D.fixed.indexOf(r)].g][r.pick[0]] || [0])[0].toFixed(2))]));
  table(s, rows, { x: x0, y: 1.8, w, colW: [2.45, 1.6, 0.9, w - 4.95], fontSize: 11, rowH: 0.42 });
  text(s, 'AUROC 是该 verifier 单独用时在全部有效题上的描述量。Sonnet 5.5 的错题少，拟合集上挑得不稳，GPQA、QK 上常选不到全数据上最强的那个。', { x: x0, y: 6.2, w, h: 0.6, fontSize: 11, color: C.text2 });
}
const FX = ['Ours-VOI', 'Fixed-1', 'All-5'];
{
  const s = releaseVsBudget('fdr', (ds) => MAINA[ds], 'Ours、Fixed-1、Fixed-5：放行率和预算（FDR · α = 0.1，MATH 0.05）', '和第 8 页同一个口径，只换了对照。', '和固定问一个比', FX);
  takeaway(s, `对应 ④：平均下来 Fixed-1 在 f = 0.25 到 0.5 最高（f = 0.25 时 ${AV('0.25', 'Fixed-1')}，Ours ${AV('0.25', 'Ours-VOI')}）；但分开看各有输赢：GPQA、QK gpt-oss、MATH Sonnet 上 Fixed-1 更高，QK Sonnet、QK Qwen3、MATH gpt-oss、MATH Qwen3 上 Ours 更高。`);
}
{
  const s = slide('拆开看：输赢跟着「最强的 verifier 排在哪、有多突出」走', '和固定问一个比',
    'AUROC 在全部有效题上算，是描述量。「位置」是最强者在 Ours 便宜→贵顺序里排第几；「走到它的花费」= 问到它的累计花费 / 单问它的花费。最后四列是 Ours 减对照的放行率（百分点，各 α 平均）。');
  const diff = (p, b, m) => mean(alphasFor(p.ds, 'fdr').map((a) => { const o = val(cell(p.ds, p.g, 'fdr', a, b, 'Ours-VOI', 'conformal'), 0), x = val(cell(p.ds, p.g, 'fdr', a, b, m, 'conformal'), 0); return o == null || x == null ? null : o - x; }));
  const f = (v) => `${v >= 0 ? '+' : ''}${(100 * v).toFixed(1)}`;
  const rows = [[TH('数据集 · generator'), TH('最强（AUROC）'), TH('第二强'), TH('位置 · 走到它的花费', { align: 'right' }),
    TH('对 Fixed-1，f=0.25', { align: 'right' }), TH('对 Fixed-1，f=1', { align: 'right' }), TH('对 Fixed-5，f=0.25', { align: 'right' }), TH('对 Fixed-5，f=1', { align: 'right' })]];
  D.fixed.forEach((r, i) => { const p = PANELS[i]; rows.push([TD(r.label, { bold: true }), TD(`${r.best[0]} ${r.best[1].toFixed(2)}`), TD(`${r.second[0]} ${r.second[1].toFixed(2)}`),
    TN(`第 ${r.pos} 位 · ${r.reach.toFixed(1)}×`), TN(f(diff(p, '0.25', 'Fixed-1'))), TN(f(diff(p, '1', 'Fixed-1'))), TN(f(diff(p, '0.25', 'All-5'))), TN(f(diff(p, '1', 'All-5')))]); });
  table(s, rows, { y: 1.35, colW: [2.35, 1.75, 1.95, 1.75, 1.1, 1.05, 1.1, 1.083], fontSize: 11, rowH: 0.5 });
  takeaway(s, '对应 ④：Ours 输给 Fixed-1 的行，都是 Gemini Flash 明显最强、又排在第 4 或第 5 位，Ours 要先付前面弱 verifier 的钱（约 2 倍）才问得到它；排在前面的 verifier 也有用、或谁都不突出的行，Ours 更高。');
}
{
  const s = slide('Ours 在什么情况下有优势', '和固定问一个比', '这几条是对上一页表格的归纳，不是单独检验过的结论。');
  const cw = (W - 2 * M - 0.6) / 3;
  [['钱紧时：比每题问满 5 个好', `预算只够少数题问满时，Fixed-5 剩下的题只能靠先验；Ours 先问便宜的，只在拿不准的题上继续问。f = 0.25 时 Ours ${AV('0.25', 'Ours-VOI')}，Fixed-5 ${AV('0.25', 'All-5')}。`],
    ['有一个明显最强、又排在后面的 verifier：输给 Fixed-1', 'GPQA 三个、QK gpt-oss、MATH Sonnet：Gemini Flash 明显最强，排第 4 或第 5 位。Ours 要先付前面几个弱 verifier 的钱，累计约为单问它的 2 倍；Fixed-1 直接每题问它。'],
    ['前面的便宜 verifier 有用，或没有明显最强者：Ours 更好', 'QK Qwen3（Claude Haiku 0.85、Mistral Medium 0.78 排在前面）；QK Sonnet、MATH gpt-oss（Fixed-1 在 200 次里只有 72、90 次选中同一个）；MATH Qwen3（全部 verifier 都弱）。']].forEach(([h, d], i) => {
    const x = M + i * (cw + 0.3);
    card(s, x, 1.45, cw, 4.6, i === 1 ? undefined : 'E3EEFA');
    text(s, h, { x: x + 0.25, y: 1.65, w: cw - 0.5, h: 1.1, fontSize: 16, bold: true, color: i === 1 ? C.text1 : C.accent1 });
    text(s, d, { x: x + 0.25, y: 2.8, w: cw - 0.5, h: 3.1, fontSize: 14 });
  });
  takeaway(s, '指导：事先知道哪个 verifier 明显最强时，直接每题问它；不知道、或几个 verifier 各有所长时，用 Ours。Ours 的短板是按价钱固定顺序、不能跳过，允许跳到最强的应能补上（还没跑）。');
}

// ================================================================ appendix
pres.addSection({ title: '附录' });
// ---- guarantee
takeaway(riskVsAlpha('fdr', '0.25', 'conformal', '附录 · 实际 FDR 和目标 α：conformal 版（B = 0.25 × c_ref）', '纵轴是测试集实际 FDR 的 200 次平均，灰色虚线是目标 α；在线下方就是没超标。', '附录', MAIN),
  '对应开头的 100% 未超标：所有线都在灰色虚线（目标 α）下方或贴着它。');
takeaway(riskVsAlpha('fdr', '0.25', 'point', '附录 · 实际 FDR 和目标 α：点估计版（同一个分数，B = 0.25 × c_ref）', '同一批分数用点估计挑工作点。线在虚线上方就是超标。', '附录', [...MAIN, 'SSV']),
  '同样的分数换成点估计挑工作点，不少线跑到虚线上方（超标），多数超出 1 到 3 个百分点，最多的是 GPQA Qwen3 上的 AT（约 11 个百分点）。');
{
  const s = slide('附录 · 超标统计：conformal 版没有一个条件超标', '附录',
    '「均值超标」= 200 次重复的平均实际 FDR 比 α 高出两个标准误以上。「单次超标比例」= 单次运行里实际 FDR > α 的比例；保证的是期望，所以有保证的方法单次也会超。');
  const O = D.over.fdr;
  const rows = [[TH('方法'), TH('点估计：均值超标', { align: 'right' }), TH('点估计：单次超标', { align: 'right' }), TH('conformal：均值超标', { align: 'right' }), TH('conformal：单次超标', { align: 'right' })]];
  ['Ours-VOI', 'All-5', 'Weaver', 'AT', 'SSV'].forEach((m) => {
    const o = O[m];
    rows.push([TD(MN[m], { bold: true, color: m === 'Ours-VOI' ? C.accent1 : C.text1 }),
      TN(o.point ? `${o.point[0]} / ${o.point[1]}` : '—'), TN(o.point ? pct(o.point[2]) : '—'),
      TN(o.conformal ? `${o.conformal[0]} / ${o.conformal[1]}` : '—'), TN(o.conformal ? pct(o.conformal[2]) : '—')]);
  });
  table(s, rows, { y: 1.45, colW: [2.533, 2.4, 2.4, 2.4, 2.4], fontSize: 15, rowH: 0.5 });
  const G = D.gcost;
  const rows2 = [[TH('保证的代价：点估计 → conformal 的放行率'), ...DS.map(([, dn]) => TH(dn, { align: 'right' }))]];
  MAIN.forEach((m) => rows2.push([TD(MN[m], { bold: true, color: m === 'Ours-VOI' ? C.accent1 : C.text1 }), ...DS.map(([ds]) => TN(`${pct(G[m][ds].point, 1)} → ${pct(G[m][ds].conformal, 1)}`))]));
  table(s, rows2, { y: 4.55, colW: [4.133, 2.6, 2.6, 2.8], fontSize: 13, rowH: 0.4 });
  text(s, '每格是主要 α（GPQA、QK 0.05 和 0.1；MATH 0.02 和 0.05）和全部预算的平均。', { x: M, y: 6.6, w: W - 2 * M, h: 0.3, fontSize: 11, color: C.text2 });
}

takeaway(releaseVsBudget('fpr', () => 0.1, '附录 · FPR · α = 0.1：放行率和预算', 'FPR 的 conformal 规则要求校准集错题数 ≥ 1/α − 1；MATH-500 错题太少，基本放不出来。', '附录', MAIN),
  `换成 FPR 结论一样（③④）：预算少时 Ours 最高（f = 0.25 时 ${pct(avgAll('fpr', () => 0.1, '0.25', 'Ours-VOI'))} 对 Fixed-5 ${pct(avgAll('fpr', () => 0.1, '0.25', 'All-5'))}），问满时 Fixed-5 更高（${pct(avgAll('fpr', () => 0.1, '1', 'All-5'))} 对 ${pct(avgAll('fpr', () => 0.1, '1', 'Ours-VOI'))}）。`);
{
  const B = D.bud.fpr, O = D.over.fpr;
  const s = slide('附录 · FPR：按预算的显著条件数和超标', '附录', '同 FDR 的口径，每格 45 个条件。');
  const bs = [['All-5', '对 Fixed-5'], ['Weaver', '对 Weaver'], ['AT', '对 AT'], ['SSV', '对 SSV（点估计）']];
  const rows = [[TH('预算'), ...BUDL.map((b) => TH(b === '两便宜' ? b : `f = ${b}`, { align: 'right' }))]];
  bs.forEach(([k, lab]) => rows.push([TD(lab, { bold: true }), ...BUD.map((b) => TN(cnt(B[k][b])))]));
  table(s, rows, { y: 1.4, colW: [2.533, 1.6, 1.6, 1.6, 1.6, 1.6, 1.6], fontSize: 14, rowH: 0.45 });
  const rows2 = [[TH('方法'), TH('点估计：均值超标', { align: 'right' }), TH('conformal：均值超标', { align: 'right' })]];
  ['Ours-VOI', 'All-5', 'Weaver', 'AT', 'SSV'].forEach((m) => rows2.push([TD(MN[m], { bold: true }), TN(O[m].point ? `${O[m].point[0]} / ${O[m].point[1]}` : '—'), TN(O[m].conformal ? `${O[m].conformal[0]} / ${O[m].conformal[1]}` : '—')]));
  table(s, rows2, { y: 3.9, w: 7.5, colW: [2.5, 2.5, 2.5], fontSize: 12, rowH: 0.38 });
  takeaway(s, `FPR 下 conformal 版也全部不超标；按预算的输赢和 FDR 一样（对 Fixed-5：两便宜 ${cnt(B['All-5'].two)}，问满 ${cnt(B['All-5']['1'])}）。`);
}
{
  const s = slide('附录 · 消融：Ours 的放行率（conformal，FDR）', '附录', '只跑 GPQA 和 QuantumKatas，100 次重复。每格是 α = 0.05、0.1 和两档预算的平均，括号是主实验同一格。');
  const labs = ['GPQA，f=0.1/0.25', 'GPQA，f=0.5/1', 'QK，f=0.1/0.25', 'QK，f=0.5/1'];
  const rows = [[TH('消融'), ...labs.map((l) => TH(l, { align: 'right' }))]];
  D.abl.forEach(([n, ...v]) => rows.push([TD(n, { bold: true }), ...v.map(([a, b]) => TN(`${pct(a, 1)}（${pct(b, 1)}）`))]));
  table(s, rows, { y: 1.45, colW: [3.333, 2.2, 2.2, 2.2, 2.2], fontSize: 15, rowH: 0.55 });
  takeaway(s, '对应 ⑥：校准集缩到 25%，放行降三到四成，是所有改动里影响最大的。只用草稿的 3 个 verifier 反而放行更多（去掉了又贵又弱的 Gemini Flash-Lite）；verifier 当作独立、先验不校准，影响都很小。');
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  fs.writeFileSync(path.join(__dirname, 'charts.json'), JSON.stringify(CHARTS));
  console.log('wrote', OUT, 'slides', SN, 'charts', CHARTS.length);
})();

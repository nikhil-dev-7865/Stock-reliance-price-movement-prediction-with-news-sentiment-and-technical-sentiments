/* StockSense page: draws /api/summary. No data is typed into this file and no page text is built as HTML
   (headlines come from the internet), only as plain text. */
"use strict";

const PAGES = {
  overview:    ["Market overview", "Latest signals, price, indicators and news for Reliance Industries."],
  technical:   ["Technical analysis", "Price against its 20-day average and the indicators the models use."],
  fundamental: ["Fundamental analysis", "Company financial statements."],
  sentiment:   ["News sentiment", "What the news around Reliance says, scored by FinBERT."],
  prediction:  ["ML prediction", "The two predictions, how reliable they were in tests, and the live forward test."],
};
const TARGETS = {
  Direction_1d: { title: "Next trading day", sub: "Will tomorrow's close be above today's close?" },
  Trend_Up:     { title: "Next 2 weeks", sub: "Will the 20-day average be higher in 10 trading days?" },
};
let DATA = null;
const rangeN = { "chart-overview": 250, "chart-tech": 250 };

/* ---------------- helpers ---------------- */
function el(tag, cls, text, kids) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined && text !== null) n.textContent = text;
  (kids || []).forEach(k => n.appendChild(k));
  return n;
}
const $ = id => document.getElementById(id);
const clear = n => { while (n.firstChild) n.removeChild(n.firstChild); return n; };
const pct = (x, d = 1) => (x === null || x === undefined) ? "–" : (x * 100).toFixed(d) + "%";
const spct = (x, d = 2) => (x === null || x === undefined) ? "–" : (x >= 0 ? "+" : "−") + Math.abs(x * 100).toFixed(d) + "%";
const num = (x, d = 2) => (x === null || x === undefined) ? "–" : x.toLocaleString("en-IN", { minimumFractionDigits: d, maximumFractionDigits: d });
const MODEL_NAMES = { logistic: "Logistic regression", random_forest: "Random forest", adaboost: "AdaBoost", bagging: "Bagging", lightgbm: "LightGBM",
  calibrated_rule: "Calibrated rule", nested_selection: "Nested selection (honest estimate)", ridge: "Ridge", always_up: "Always UP", simple_rule: "Simple rule", logistic_shuffled: "Logistic (shuffled labels)", zero: "Predict 0 %", train_mean: "Predict average" };
const mname = m => MODEL_NAMES[m] || String(m || "").replace(/_/g, " ");
const tpct = x => spct(x, x !== null && Math.abs(x) < 0.01 ? 1 : 0);
const signalClass = s => s === "UP" ? "up" : s === "DOWN" ? "down" : "unsure";
function toast(msg) { const t = $("toast"); t.textContent = msg; t.classList.add("show"); setTimeout(() => t.classList.remove("show"), 2600); }

/* ---------------- navigation ---------------- */
function setPage(name) {
  document.querySelectorAll(".page").forEach(p => { p.hidden = p.id !== "page-" + name; });
  document.querySelectorAll(".nav").forEach(b => b.classList.toggle("active", b.dataset.page === name));
  $("crumb").textContent = PAGES[name][0];
  $("title").textContent = PAGES[name][0];
  $("subtitle").textContent = PAGES[name][1];
  document.getElementById("sidebar").classList.remove("open");
  if (DATA) drawCharts();
  window.scrollTo(0, 0);
}

/* ---------------- price chart (SVG) ---------------- */
function drawChart(id, n) {
  const box = clear($(id));
  const series = DATA && DATA.price ? DATA.price.series.slice(-n) : [];
  if (series.length < 2) { box.appendChild(el("p", "caption", "No price data yet. Run python -m src.fetch_prices.")); return; }
  const W = Math.max(320, box.clientWidth || 760), H = Math.max(260, box.clientHeight || 300), padL = 56, padB = 22, padT = 8, padR = 8;
  const vals = series.flatMap(d => d.sma20 === null ? [d.close] : [d.close, d.sma20]);
  let lo = Math.min(...vals), hi = Math.max(...vals);
  const gap = (hi - lo) * 0.06 || 1; lo -= gap; hi += gap;
  const x = i => padL + (i / (series.length - 1)) * (W - padL - padR);
  const y = v => padT + (1 - (v - lo) / (hi - lo)) * (H - padT - padB);
  const NS = "http://www.w3.org/2000/svg";
  const s = document.createElementNS(NS, "svg");
  s.setAttribute("viewBox", `0 0 ${W} ${H}`); s.setAttribute("width", W); s.setAttribute("height", H); s.setAttribute("role", "img");
  s.setAttribute("aria-label", "Closing price and 20-day average");
  const mk = (tag, attrs, text) => { const e = document.createElementNS(NS, tag); Object.entries(attrs).forEach(([k, v]) => e.setAttribute(k, v)); if (text) e.textContent = text; return e; };
  for (let g = 0; g <= 3; g++) {
    const v = lo + (hi - lo) * g / 3, yy = y(v);
    s.appendChild(mk("line", { x1: padL, x2: W - padR, y1: yy, y2: yy, class: "grid" }));
    s.appendChild(mk("text", { x: padL - 8, y: yy + 3, class: "axis", "text-anchor": "end" }, "₹" + Math.round(v).toLocaleString("en-IN")));
  }
  [0, Math.floor((series.length - 1) / 2), series.length - 1].forEach((i, k) => {
    s.appendChild(mk("text", { x: x(i), y: H - 5, class: "axis", "text-anchor": k === 0 ? "start" : k === 2 ? "end" : "middle" }, series[i].date));
  });
  const path = (key) => series.map((d, i) => d[key] === null ? null : `${i && series[i - 1][key] !== null ? "L" : "M"}${x(i).toFixed(1)} ${y(d[key]).toFixed(1)}`).filter(Boolean).join(" ");
  s.appendChild(mk("path", { d: path("close") + ` L${x(series.length - 1)} ${H - padB} L${x(0)} ${H - padB}Z`, class: "area" }));
  s.appendChild(mk("path", { d: path("close"), class: "line" }));
  s.appendChild(mk("path", { d: path("sma20"), class: "avg" }));
  const cursor = mk("line", { y1: padT, y2: H - padB, class: "cursor", visibility: "hidden" }); s.appendChild(cursor);
  const dot = mk("circle", { r: 4, class: "dot-pt", visibility: "hidden" }); s.appendChild(dot);
  const tip = $("tip");
  s.addEventListener("mousemove", ev => {
    const r = s.getBoundingClientRect(), px = (ev.clientX - r.left) / r.width * W;
    const i = Math.max(0, Math.min(series.length - 1, Math.round((px - padL) / (W - padL - padR) * (series.length - 1))));
    const d = series[i];
    cursor.setAttribute("x1", x(i)); cursor.setAttribute("x2", x(i)); cursor.setAttribute("visibility", "visible");
    dot.setAttribute("cx", x(i)); dot.setAttribute("cy", y(d.close)); dot.setAttribute("visibility", "visible");
    tip.textContent = `${d.date}  ·  close ₹${num(d.close)}` + (d.sma20 !== null ? `  ·  20-day avg ₹${num(d.sma20)}` : "");
    tip.hidden = false; tip.style.left = (ev.clientX + 14) + "px"; tip.style.top = (ev.clientY + 14) + "px";
  });
  s.addEventListener("mouseleave", () => { cursor.setAttribute("visibility", "hidden"); dot.setAttribute("visibility", "hidden"); tip.hidden = true; });
  box.appendChild(s);
}
function drawCharts() { Object.entries(rangeN).forEach(([id, n]) => { if (!$(id).closest("[hidden]")) drawChart(id, n); }); }

/* ---------------- signals ---------------- */
function plainMeaning(p, thr) {
  const up = pct(p.p_up, 0);
  if (p.signal === "UP") return `The model puts the chance of UP at ${up}, above the ${pct(thr, 0)} needed to make a call.`;
  if (p.signal === "DOWN") return `The model puts the chance of UP at only ${up}, below the ${pct(1 - thr, 0)} needed to call DOWN.`;
  return `The chance of UP is ${up}, between ${pct(1 - thr, 0)} and ${pct(thr, 0)}, so the model does not make a call.`;
}
function signalCard(target, p, detailed) {
  const t = TARGETS[target], thr = DATA.confidence_threshold;
  const card = el("div", "sig" + (detailed ? " big" : ""));
  card.appendChild(el("div", "sig-top", null, [
    el("div", null, null, [el("b", null, t.title), el("small", null, t.sub)]),
    el("span", "pill " + signalClass(p.signal), p.signal)]));
  const bar = el("div", "meter prob");
  const fill = el("span", signalClass(p.signal)); fill.style.width = (p.p_up * 100).toFixed(1) + "%"; bar.appendChild(fill);
  [1 - thr, thr].forEach(v => { const m = el("i", "mark"); m.style.left = (v * 100) + "%"; bar.appendChild(m); });
  card.appendChild(el("div", "prob-row", null, [el("span", null, "Chance of UP"), el("b", null, pct(p.p_up, 1))]));
  card.appendChild(bar);
  card.appendChild(el("p", "sig-text", plainMeaning(p, thr)));
  const facts = [["Model", mname(p.model)],
    ["Accuracy in past tests", pct(p.walk_forward_accuracy)],
    ["Always guessing UP", pct(p.always_up_accuracy)]];
  if (p.nested_accuracy !== undefined && p.nested_accuracy !== null)
    facts.push(["Honest estimate (algorithm chosen on earlier years only)", pct(p.nested_accuracy)]);
  if (p.simple_rule_accuracy !== undefined && p.simple_rule_accuracy !== null) facts.push(["Simple rule (no learning)", pct(p.simple_rule_accuracy)]);
  if (p.accuracy_when_confident !== null && p.accuracy_when_confident !== undefined)
    facts.push(["When it makes a call", `${pct(p.accuracy_when_confident)} right on ${pct(p.share_of_days_confident, 0)} of days`]);
  const dl = el("dl", "facts");
  (detailed ? facts : facts.slice(0, 3)).forEach(([k, v]) => { dl.appendChild(el("dt", null, k)); dl.appendChild(el("dd", null, v)); });
  card.appendChild(dl);
  if (p.note) card.appendChild(el("p", "warn", p.note));
  return card;
}
function renderSignals() {
  const L = DATA.latest, cards = clear($("pred-cards")), detail = clear($("pred-detail"));
  if (!L) { cards.appendChild(el("p", "caption", "No prediction yet. Run python -m src.predict_next_day.")); return; }
  $("pred-asof").textContent = `Data to the close of ${L.as_of_close} · for ${L.next_trading_day}`;
  Object.entries(L.predictions).forEach(([t, p]) => { cards.appendChild(signalCard(t, p, false)); detail.appendChild(el("article", "panel", null, [signalCard(t, p, true)])); });
  const d = L.predictions.Direction_1d, tr = L.predictions.Trend_Up;
  if (d) { $("m-dir").textContent = d.signal; $("m-dir").className = "pill " + signalClass(d.signal); $("m-dir-p").textContent = "P(up) " + pct(d.p_up, 0); }
  if (tr) { $("m-trend").textContent = tr.signal; $("m-trend").className = "pill " + signalClass(tr.signal); $("m-trend-p").textContent = "P(up) " + pct(tr.p_up, 0); }
}

/* ---------------- indicators and news ---------------- */
function indicatorRow(i) {
  const good = /Above|Positive|UP|Normal|Inside/.test(i.label), bad = /Below|Negative|DOWN|Overbought|Oversold/.test(i.label);
  return el("div", "indicator", null, [
    el("div", "indicator-text", null, [el("b", null, i.name), el("small", null, i.hint)]),
    el("div", "reading", null, [el("b", null, i.text), el("span", good ? "good" : bad ? "bad" : "neutral", i.label)])]);
}
function newsRow(n) {
  const cls = n.label === "Positive" ? "good" : n.label === "Negative" ? "bad" : "neutral";
  return el("div", "news", null, [
    el("div", "news-text", null, [el("b", null, n.title), el("small", null, `${n.source || "unknown source"} · ${n.time} · ${n.topic}`)]),
    el("strong", cls + "-text", (n.score >= 0 ? "+" : "−") + Math.abs(n.score).toFixed(2))]);
}
function renderIndicators() {
  const all = DATA.indicators, a = clear($("ind-all")), s = clear($("ind-short"));
  if (!all.length) { a.appendChild(el("p", "caption", "No indicators yet.")); s.appendChild(el("p", "caption", "No indicators yet.")); return; }
  all.forEach(i => a.appendChild(indicatorRow(i)));
  all.slice(0, 3).forEach(i => s.appendChild(indicatorRow(i)));
}
function renderNews() {
  const S = DATA.sentiment, short = clear($("news-short")), all = clear($("news-all"));
  if (!S) { short.appendChild(el("p", "caption", "No scored news yet. Run python -m src.sentiment_scorer.")); return; }
  S.headlines.forEach(n => all.appendChild(newsRow(n)));
  S.headlines.slice(0, 3).forEach(n => short.appendChild(newsRow(n)));
  const f = v => v === null ? "–" : (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(2);
  $("m-sent").textContent = f(S.sent_5d); $("m-sent-label").textContent = S.label; $("m-sent-n").textContent = S.headlines_total.toLocaleString("en-IN") + " headlines scored";
  $("s-1d").textContent = f(S.sent_1d); $("s-5d").textContent = f(S.sent_5d); $("s-label").textContent = S.label; $("s-total").textContent = S.headlines_total.toLocaleString("en-IN");
}

/* ---------------- tables ---------------- */
function table(node, head, rows, rowClass) {
  clear(node);
  node.appendChild(el("thead", null, null, [el("tr", null, null, head.map(h => el("th", null, h)))]));
  node.appendChild(el("tbody", null, null, rows.map((r, i) => el("tr", rowClass ? rowClass(i) : "", null, r.map(c => el("td", null, c))))));
}
const BASE = new Set(["always_up", "simple_rule", "logistic_shuffled"]);
const BASE_NOTE = { always_up: "baseline: always guess UP", simple_rule: "baseline: no learning (gap > 0)", logistic_shuffled: "control" };
function renderWalkForward(target) {
  const rows = (DATA.models.walk_forward || []).filter(r => r.target === target);
  document.querySelectorAll("#wf-tabs button").forEach(b => b.classList.toggle("on", b.dataset.t === target));
  if (!rows.length) { clear($("wf-table")); $("wf-note").textContent = "No results yet. Run python -m src.train_model."; return; }
  table($("wf-table"), ["Model", "Accuracy", "95% range (block bootstrap)", "ROC-AUC", "Right when sure", "Days it is sure", "vs always UP"],
    rows.map(r => [mname(r.model) + (BASE.has(r.model) ? "  (" + BASE_NOTE[r.model] + ")" : r.note ? "  (" + r.note + ")" : ""), pct(r.accuracy), `${pct(r.acc_ci_low)} – ${pct(r.acc_ci_high)}`,
      r.roc_auc === null ? "–" : r.roc_auc.toFixed(3), pct(r.confident_accuracy), pct(r.confident_share_of_days, 0), spct(r.edge_vs_always_up, 1)]),
    i => BASE.has(rows[i].model) ? "base" : "");
  const au = rows.find(r => r.model === "always_up"), sr = rows.find(r => r.model === "simple_rule"), ns = rows.find(r => r.model === "nested_selection");
  const nestedNote = ns ? ` The live model was picked because it scored best on these same test years, so its row is a little optimistic. "Nested selection" picks the algorithm for each year using only the years before it: ${pct(ns.accuracy)}, the honest estimate.` : "";
  $("wf-note").textContent = (target === "Direction_1d"
    ? `Tomorrow's direction is close to a coin flip: always guessing UP scores ${pct(au.accuracy)} and no model is clearly better. Treat a 1-day call as weak evidence.`
    : `The no-learning rule (UP when the close is above the prices about to drop out of the 20-day average) scores ${sr ? pct(sr.accuracy) : "–"}. The models re-learn that rule; the calibrated rule adds a probability so the page can say when it is sure.`) + nestedNote;
  const block = rows[0].ci_block_days;
  $("wf-ci-note").textContent = `The range is a 95% block-bootstrap confidence interval for the accuracy, not a prediction interval for any single forecast. ` +
    (block > 1 ? `Days are resampled in blocks of ${block} because each answer looks ${block} trading days ahead, so neighbouring days share the same outcome window and are not independent. A plain binomial (Wilson) range would be too narrow here; it is kept in the CSV as acc_wilson_low / acc_wilson_high.`
               : `Each answer covers one day, so days are resampled one at a time (block length 1); the result is close to the plain Wilson range, which is kept in the CSV as acc_wilson_low / acc_wilson_high.`);
  renderYearly(target); renderRobust(target); renderPaired(target);
}
const pts = x => (x === null || x === undefined) ? "–" : (x >= 0 ? "+" : "−") + Math.abs(x * 100).toFixed(1) + " pts";
const cell = (acc, lo, hi) => acc === null || acc === undefined ? "–" : `${pct(acc, 0)} (${pct(lo, 0)}–${pct(hi, 0)})`;
function renderYearly(target) {
  const rows = (DATA.models.yearly || []).filter(r => r.target === target);
  if (!rows.length) { clear($("wf-year")); $("wf-year-note").textContent = "Run python -m src.train_model (or --metrics-only) to fill this in."; return; }
  const years = [...new Set(rows.map(r => r.fold_year))].sort(), models = [...new Set(rows.map(r => r.model))];
  table($("wf-year"), ["Model", ...years], models.map(m => [mname(m) + (BASE.has(m) ? "  (baseline)" : ""),
    ...years.map(y => { const r = rows.find(x => x.model === m && x.fold_year === y); return r ? cell(r.accuracy, r.acc_ci_low, r.acc_ci_high) : "–"; })]),
    i => BASE.has(models[i]) ? "base" : "");
  const n = rows.filter(r => r.model === models[0]).map(r => `${r.fold_year}: ${r.n_days}`).join(", ");
  $("wf-year-note").textContent = `Accuracy (95% block-bootstrap range) when each year is looked at alone. One year has fewer days, so its range is wider. Days per year: ${n}. A model that is only good in some years is not reliable across market conditions.`;
}
function renderRobust(target) {
  const box = $("wf-robust-box"), rows = (DATA.models.nonoverlap || []).filter(r => r.target === target);
  box.hidden = !rows.length;
  if (!rows.length) return;
  table($("wf-robust"), ["Model", "Mean accuracy (10 start days)", "Offset sensitivity (min – max)", "Observations per start day", "95% range (one start day's observations)", "Daily block-bootstrap range"],
    rows.map(r => [mname(r.model) + (BASE.has(r.model) ? "  (baseline)" : ""), pct(r.nonoverlap_accuracy_mean), `${pct(r.offset_acc_min)} – ${pct(r.offset_acc_max)}`,
      r.n_per_offset_min === r.n_per_offset_max ? r.n_per_offset_min : `${r.n_per_offset_min}–${r.n_per_offset_max}`, `${pct(r.nonoverlap_ci_low)} – ${pct(r.nonoverlap_ci_high)}`,
      `${pct(r.daily_ci_low)} – ${pct(r.daily_ci_high)}`]), i => BASE.has(rows[i].model) ? "base" : "");
  $("wf-robust-note").textContent = `Only every ${rows[0].step_days}th day is used, so outcome windows do not overlap, and this is repeated for each of the ${rows[0].step_days} possible start days. ` +
    `"Offset sensitivity" is the lowest and highest accuracy over those start days; it is not a confidence interval. The 95% range is calculated from the observations of one start day, and the ${rows[0].step_days} start days are never pooled as if they were independent. ` +
    `It is a robustness check next to the daily block-bootstrap range, not a replacement for it.`;
}
function renderPaired(target) {
  const rows = (DATA.models.paired || []).filter(r => r.target === target);
  if (!rows.length) { clear($("wf-paired")); $("wf-paired-note").textContent = ""; return; }
  const BN = { always_up: "always guess UP", simple_rule: "no-learning rule" };
  table($("wf-paired"), ["Model", "Compared with", "Accuracy difference", "95% range of the difference", "Clearly different?"],
    rows.map(r => [mname(r.model), BN[r.baseline] || r.baseline, pts(r.diff), `${pts(r.diff_ci_low)} to ${pts(r.diff_ci_high)}`, r.excludes_zero ? "yes (range excludes 0)" : "no (range includes 0)"]));
  $("wf-paired-note").textContent = "Each model and its baseline are scored on exactly the same days and the same resampled blocks, so the difference is a paired block-bootstrap difference. A range that includes 0 means the data cannot tell the two apart.";
}
function renderModels() {
  const tabs = clear($("wf-tabs"));
  Object.keys(TARGETS).forEach(t => { const b = el("button", null, TARGETS[t].title); b.dataset.t = t; b.addEventListener("click", () => renderWalkForward(t)); tabs.appendChild(b); });
  renderWalkForward("Trend_Up");
  const F = DATA.forward_test, plain = clear($("fwd-plain"));
  (F.plain.length ? F.plain.map(t => t.replace("[Direction_1d]", "Next trading day:").replace("[Trend_Up]", "Next 2 weeks:")) : ["No signal has been logged yet. python -m src.predict_next_day logs one automatically after the close."]).forEach(t => plain.appendChild(el("p", null, t)));
  if (F.rows.length) table($("fwd-table"), ["As of close", "For", "Question", "Model", "P(up)", "Signal", "Status", "Result"],
    F.rows.map(r => [r.as_of_close, r.next_trading_day, TARGETS[r.target] ? TARGETS[r.target].title : r.target, mname(r.model), pct(r.p_up, 0), r.signal,
      r.status === "scored" ? "answered " + r.outcome_date : r.trading_days_left ? `waiting (${Math.round(r.trading_days_left)} trading days)` : "waiting",
      r.status !== "scored" ? "–" : r.signal === "NOT SURE" ? "not scored (no call)" : r.call_correct === 1 ? "✓ right" : "✗ wrong"]));
  else clear($("fwd-table"));
  const oc = clear($("other-checks")), R = DATA.models.regression, B = DATA.models.backtest;
  if (R) {
    oc.appendChild(el("p", null, "Return regression (predicting the size of the move, not just up or down). A score of 0 means no better than predicting 0 %:"));
    const real = R.filter(r => r.model !== "zero" && r.model !== "train_mean");
    const t = el("table"); table(t, ["Question", "Model", "Error vs predicting 0 %", "R² out of sample", "Correlation"],
      real.map(r => [r.target === "fwd_ret_1d" ? "Next-day return" : "10-day return", mname(r.model), r.rmse_vs_zero.toFixed(3), spct(r.r2_oos, 1), r.corr === null ? "–" : r.corr.toFixed(2)]));
    oc.appendChild(el("div", "table-wrap", null, [t]));
    oc.appendChild(el("p", "caption", "An error ratio above 1 and a negative R² mean no model beats predicting 0 %; there is no usable return forecast."));
  }
  if (B) {
    oc.appendChild(el("p", null, "Backtest, long-only, after Indian trading costs (out-of-sample), live model of each question:"));
    const STRAT = { A1_daily: "A1: daily signal, tomorrow's direction", A2_daily: "A2: daily signal, 2-week trend",
      B_cohorts_netted: "B: hold 10 days, cohorts, orders netted", B_cohorts_each_trade: "B: hold 10 days, cohorts, every trade costed" };
    const best = (DATA.models.registry || {}).best || {};
    const live = B.filter(r => !r.strategy || !best[r.target] || r.model === best[r.target]);
    const t = el("table"); table(t, ["Question", "Model", "Strategy", "Total return", "Max drawdown", "Trades", "Buy and hold (after costs)"],
      live.map(r => [TARGETS[r.target] ? TARGETS[r.target].title : r.target, mname(r.model), STRAT[r.strategy] || "daily signal", tpct(r.total_return), pct(r.max_drawdown, 0), r.trades,
        tpct(r.buy_hold_net_total_return !== undefined && r.buy_hold_net_total_return !== null ? r.buy_hold_net_total_return : r.buy_hold_total_return)]));
    oc.appendChild(el("div", "table-wrap", null, [t]));
    oc.appendChild(el("p", "caption", "A reads the signal every day and changes the position every day. B holds each 2-week UP signal for 10 trading days; overlapping signals are separate cohorts of 10 % of the account, so the account is invested in the share of the last 10 signals that said UP. Buy and hold pays one buy and one sale. All lines include costs; none is investment advice."));
  }
  if (!R && !B) oc.appendChild(el("p", "caption", "Run python -m src.regression and python -m src.backtest to fill this in."));
}

/* ---------------- main ---------------- */
function renderTop() {
  const P = DATA.price;
  if (P) {
    $("m-price").textContent = "₹" + num(P.last_close);
    const c = $("m-change"); c.textContent = spct(P.change_pct); c.className = P.change_pct >= 0 ? "positive" : "negative";
    $("m-date").textContent = "vs previous close · " + P.last_date;
    $("side-asof").textContent = "Data to " + P.last_date;
  }
  $("top-status").textContent = "Live from project files";
  const banner = $("banner"), msgs = [...DATA.notes];
  if (DATA.latest && DATA.latest.warning) msgs.push(DATA.latest.warning);
  if (P) {
    const days = Math.round((new Date(DATA.generated_at.slice(0, 10)) - new Date(P.last_date)) / 86400000);
    if (days > 4) msgs.push(`The newest price is from ${P.last_date} (${days} days ago). Run python -m src.predict_next_day --refresh to update it.`);
  }
  banner.hidden = !msgs.length; banner.textContent = msgs.join("  ");
}
async function load(showToast) {
  try {
    const r = await fetch("/api/summary", { cache: "no-store" });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.status);
    DATA = j;
  } catch (e) {
    $("top-status").textContent = "Cannot reach the server";
    const b = $("banner"); b.hidden = false;
    b.textContent = "The page needs its small local server: run python -m src.serve in the project folder, then open http://127.0.0.1:8000. (" + e.message + ")";
    return;
  }
  renderTop(); renderSignals(); renderIndicators(); renderNews(); renderModels(); drawCharts();
  if (showToast) toast("Numbers reloaded from the project files");
}
window.addEventListener("resize", () => { if (DATA) drawCharts(); });
document.querySelectorAll(".nav").forEach(b => b.addEventListener("click", () => setPage(b.dataset.page)));
document.querySelectorAll("[data-goto]").forEach(b => b.addEventListener("click", () => setPage(b.dataset.goto)));
document.querySelectorAll(".range").forEach(g => g.querySelectorAll("button").forEach(b => b.addEventListener("click", () => {
  g.querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b)); rangeN[g.dataset.chart] = +b.dataset.n; drawChart(g.dataset.chart, +b.dataset.n);
})));
$("refresh").addEventListener("click", () => load(true));
$("menu").addEventListener("click", () => $("sidebar").classList.toggle("open"));
setPage("overview"); load(false);

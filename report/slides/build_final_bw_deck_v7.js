// SVC final presentation v7: v6 plus a backup section answering 13 questions (one slide each) and plainer
// wording on the dead-end slides. v6 and its builder are untouched.
// (v6 header follows)
// SVC final presentation v6: the v5 content retold as one story for an audience seeing the project for the first
// time. No dates, no internal version names; the "how it evolved" slides become design rationale (each estimator
// block answers a question) and "what didn't work" lessons. More worked examples in "Why this?", comparison charts
// instead of tables, flow charts for the idea, the estimator, the system and the test protocol, the second
// imitation network (ViLT), and a blunt scorecard. Every number is read from the result files or copied from v5.
// v5 and its builder are untouched. Build:
//   SP=<scratchpad>; NODE_PATH=$SP/deck/node_modules APPLY_THEME=<pptx skill>/scripts/apply_theme.js \
//     node report/slides/build_final_bw_deck_v6.js     -> report/slides/SVC_final_presentation_v6.pptx (+ _notes.md)
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const { applyTheme } = require(process.env.APPLY_THEME);

const ROOT = path.resolve(__dirname, "..", "..");
const P = (...a) => path.join(ROOT, ...a);
const OUT = path.join(__dirname, "SVC_final_presentation_v7.pptx");
const NOTES_OUT = path.join(__dirname, "SVC_final_presentation_v7_notes.md");
const MEDIA = (n) => P("report", "media", n);

const THEME = {
  name: "SVC Mono",
  headFontFace: "Arial",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "111111", lt1: "FFFFFF", dk2: "4D4D4D", lt2: "F2F2F2",
    accent1: "111111", accent2: "6F6F6F", accent3: "A3A3A3", accent4: "D2D2D2",
    accent5: "2E2E2E", accent6: "8C8C8C", hlink: "111111", folHlink: "4D4D4D",
  },
};
const HEX = THEME.colors;
const GRAY = { g1: "6F6F6F", g2: "A3A3A3", g3: "D2D2D2", g4: "E6E6E6" };

// ------------------------------------------------------------------ data readers
const readJSON = (f) => { try { return JSON.parse(fs.readFileSync(P(f), "utf8").replace(/\bNaN\b|-?\bInfinity\b/g, "null")); } catch (e) { return null; } };
const fmt = (x, d = 2) => (x === undefined || x === null || Number.isNaN(x) ? "-" : Number(x).toFixed(d));
const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;
const avg = (xs) => (xs.length ? mean(xs) : null);
const r2 = (x) => (x === null ? null : Number(x.toFixed(2)));

const WS = "data/rl_tasks/weight_sort/vx300s";
const PEG = "data/rl_tasks/peg_insert_v2/vx300s";
const evalv2 = (obs, seeds = [0, 1, 2, 3, 4]) => seeds.map((k) => readJSON(`${WS}/${obs}-residualgripperTrue_s${k}/eval_v2.json`)).filter(Boolean);
const realism = (obs, cond) => [0, 1, 2, 3, 4].map((k) => readJSON(`${WS}/${obs}-residualgripperTrue_s${k}/eval_realism/${cond}.json`))
  .filter((e) => e && e.n === 150);
const pegRealism = (o, k, c) => readJSON(`${PEG}/${o}-peg_search_s${k}/eval_realism/${c}.json`);
const trayAcc = (E) => avg(E.filter((e) => e.placed + e.wrong_bin > 0).map((e) => e.placed / (e.placed + e.wrong_bin)));
// peg insertion: final test if present, otherwise the latest training value (flagged)
function pegCell(o, k) {
  const e = readJSON(`${PEG}/${o}-peg_search_s${k}/eval_v2.json`) || readJSON(`${PEG}/${o}-peg_search_s${k}/eval.json`);
  if (e && e.inserted !== undefined) return { v: e.inserted, training: false };
  try {
    const L = fs.readFileSync(P(`${PEG}/${o}-peg_search_s${k}/progress.csv`), "utf8").trim().split("\n");
    const h = L[0].split(","), r = L[L.length - 1].split(",");
    return { v: Number(r[h.indexOf("inserted")]), training: true };
  } catch (err) { return { v: null, training: true }; }
}
// second imitation network (LIBERO ViLT): mean success over the 10 tasks, from the job logs; cell = condition*3 + seed
function vilt() {
  const dir = P("outputs", "slurm");
  const files = fs.existsSync(dir) ? fs.readdirSync(dir).filter((f) => /^arch_bc_vilt_policy_\d+_\d+\.log$/.test(f)) : [];
  const best = {};
  for (const f of files) {
    const [, cell, job] = f.match(/_(\d+)_(\d+)\.log$/).map(Number);
    const lines = fs.readFileSync(path.join(dir, f), "utf8").split("\n").filter((l) => l.includes("All task succ"));
    if (!lines.length) continue;
    const v = (lines[lines.length - 1].match(/[01]\.\d\d/g) || []).map(Number);
    if (v.length !== 10) continue;
    if (!best[cell] || best[cell].job < job) best[cell] = { job, v: mean(v) };
  }
  const out = {};
  ["plain", "svc_point", "oracle"].forEach((c, i) => { out[c] = [0, 1, 2].map((k) => best[i * 3 + k]).filter(Boolean).map((b) => b.v); });
  return out;
}

async function icon(Icon, color, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Icon, { color: "#" + color, size }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

async function main() {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE";   // 13.333 x 7.5 in
  pres.title = "SVC: feeling touch through motor current";
  pres.author = "BTP, IIT Dharwad";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;

  // ------------------------------------------------------------------ layouts
  pres.defineSlideMaster({
    title: "Mono Title", background: { color: C.text1 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.0, w: 11.7, h: 1.5, fontSize: 46, bold: true,
        color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 2.65, w: 11.2, h: 1.45, fontSize: 20,
        color: C.accent4, valign: "top", align: "left", margin: 0 }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "Mono Section", background: { color: C.text1 },
    objects: [
      { placeholder: { options: { name: "kicker", type: "body", x: 0.8, y: 2.25, w: 11.7, h: 0.5, fontSize: 16,
        color: C.accent3, valign: "bottom", align: "left", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.8, w: 11.7, h: 1.2, fontSize: 40, bold: true,
        color: C.background1, valign: "top", align: "left", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.15, w: 11.0, h: 1.4, fontSize: 18,
        color: C.accent4, valign: "top", align: "left", margin: 0 }, text: "" } },
    ],
    slideNumber: { x: 12.2, y: 6.98, w: 0.6, h: 0.3, fontSize: 9, color: C.accent3, align: "right" },
  });
  pres.defineSlideMaster({
    title: "Mono Content", background: { color: C.background1 },
    margin: [0.5, 0.6, 0.6, 0.6],
    objects: [
      { placeholder: { options: { name: "kicker", type: "body", x: 0.6, y: 0.3, w: 9.0, h: 0.3, fontSize: 11, bold: true,
        color: C.accent2, valign: "middle", align: "left", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.62, w: 12.1, h: 0.75, fontSize: 28, bold: true,
        color: C.text1, valign: "middle", align: "left", margin: 0 }, text: "" } },
      { text: { text: "SVC  ·  Feeling touch through motor current  ·  BTP final presentation", options: { x: 0.6, y: 6.98, w: 7, h: 0.3,
        fontSize: 9, color: C.accent3, margin: 0 } } },
    ],
    slideNumber: { x: 12.2, y: 6.98, w: 0.6, h: 0.3, fontSize: 9, color: C.accent3, align: "right" },
  });

  // ------------------------------------------------------------------ helpers
  const ic = {};
  for (const [k, I] of [
    ["eyeslash", fa.FaEyeSlash], ["money", fa.FaHandHoldingUsd], ["bolt", fa.FaBolt], ["plug", fa.FaPlug],
    ["atom", fa.FaAtom], ["sync", fa.FaSyncAlt], ["flask", fa.FaFlask], ["ruler", fa.FaRulerCombined],
    ["image", fa.FaImage], ["check", fa.FaCheck], ["times", fa.FaTimes], ["robot", fa.FaRobot], ["weight", fa.FaWeightHanging],
    ["cam", fa.FaCamera], ["brain", fa.FaBrain], ["cogs", fa.FaCogs], ["chart", fa.FaChartBar], ["wave", fa.FaWaveSquare],
    ["arrows", fa.FaCompressArrowsAlt], ["hand", fa.FaHandPaper], ["thermo", fa.FaThermometerHalf], ["layers", fa.FaLayerGroup],
  ]) { ic[k] = await icon(I, HEX.lt1); ic[k + "_dark"] = await icon(I, HEX.dk1); }

  const NOTES = [];
  let curTitle = "";
  const notes = (s, t) => { s.addNotes(t); NOTES.push([curTitle, t]); };
  const text = (s, t, o) => s.addText(t, Object.assign({ isTextBox: true, margin: 0, fontSize: 14, color: C.text1, valign: "top" }, o));
  const bullets = (items, o = {}) => items.map((t, i) => ({ text: t, options: Object.assign({ bullet: { indent: 14 }, breakLine: i < items.length - 1, paraSpaceAfter: 6 }, o) }));
  const rich = (parts) => parts.map(([t, opt], i) => ({ text: t, options: Object.assign({ breakLine: i < parts.length - 1 }, opt) }));
  const content = (kicker, title, section) => {
    const s = pres.addSlide({ masterName: "Mono Content", sectionTitle: section });
    s.addText(kicker, { placeholder: "kicker" });
    s.addText(title, { placeholder: "title" });
    curTitle = title;
    return s;
  };
  const divider = (num, title, body, section) => {
    pres.addSection({ title: section });
    const s = pres.addSlide({ masterName: "Mono Section", sectionTitle: section });
    s.addText(num, { placeholder: "kicker" });
    s.addText(title, { placeholder: "title" });
    if (body) s.addText(body, { placeholder: "body" });
    curTitle = title + " (section)";
    return s;
  };
  const sizes = {};
  async function imgSize(f) {
    if (!sizes[f]) { const m = await sharp(f).metadata(); sizes[f] = [m.width, m.height]; }
    return sizes[f];
  }
  async function fitBox(file, x, y, maxW, maxH, align = "center") {
    const [iw, ih] = await imgSize(file);
    const r = Math.min(maxW / iw, maxH / ih);
    const w = iw * r, h = ih * r;
    return { x: align === "left" ? x : x + (maxW - w) / 2, y, w, h };
  }
  const frame = (s, b, name) => s.addShape(pres.shapes.RECTANGLE, { x: b.x, y: b.y, w: b.w, h: b.h,
    fill: { color: HEX.lt1, transparency: 100 }, line: { color: HEX.dk1, width: 0.75 }, objectName: name + " frame" });
  async function image(s, file, x, y, maxW, maxH, name, o = {}) {
    if (!fs.existsSync(file)) { text(s, "missing: " + path.relative(ROOT, file), { x, y, w: maxW, h: 0.4, fontSize: 11, color: C.accent2 }); return null; }
    const b = await fitBox(file, x, y, maxW, maxH, o.align);
    s.addImage({ path: file, ...b, objectName: name, altText: o.alt || name });
    if (o.frame !== false) frame(s, b, name);
    return b;
  }
  async function video(s, name, x, y, maxW, maxH, caption, o = {}) {
    const mp4 = MEDIA(name + ".mp4"), jpg = MEDIA(name + ".jpg");
    const b = await fitBox(jpg, x, y, maxW, maxH, o.align);
    const cover = "data:image/png;base64," + (await sharp(jpg).png().toBuffer()).toString("base64");
    s.addMedia({ type: "video", path: mp4, ...b, cover, objectName: name + " video" });
    frame(s, b, name);
    if (caption) text(s, caption, { x: b.x, y: b.y + b.h + 0.06, w: Math.max(b.w, 2.5), h: 0.5, fontSize: 12, color: C.text2 });
    return b;
  }
  const card = (s, x, y, w, h, name, style = "light") =>
    s.addShape(pres.shapes.RECTANGLE, { x, y, w, h,
      fill: { color: style === "dark" ? HEX.dk1 : style === "outline" ? HEX.lt1 : HEX.lt2 },
      line: { color: style === "outline" ? HEX.dk1 : style === "dark" ? HEX.dk1 : HEX.lt2, width: style === "outline" ? 0.75 : 0 }, objectName: name });
  const circleIcon = (s, key, x, y, d, name, dark = true) => {
    s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: dark ? HEX.dk1 : HEX.lt1 }, line: { color: HEX.dk1, width: dark ? 0 : 1 }, objectName: name + " circle" });
    const p = d * 0.26;
    s.addImage({ data: ic[dark ? key : key + "_dark"], x: x + p, y: y + p, w: d - 2 * p, h: d - 2 * p, objectName: name + " icon", altText: name });
  };
  const stat = (s, x, y, w, big, label, name, o = {}) => {
    text(s, big, { x, y, w, h: 0.62, fontSize: o.size || 34, bold: true, color: o.light ? C.background1 : C.text1, fontFace: THEME.headFontFace, objectName: name + " value" });
    text(s, label, { x, y: y + (o.gap || 0.64), w, h: o.lh || 0.6, fontSize: o.ls || 12, color: o.light ? C.accent4 : C.text2, objectName: name + " label" });
  };
  const box = (s, x, y, w, h, title, sub, style, name, fs = [13, 11]) => {
    card(s, x, y, w, h, name, style);
    const col = style === "dark" ? C.background1 : C.text1, col2 = style === "dark" ? C.accent4 : C.text2;
    s.addText([{ text: title, options: { bold: true, fontSize: fs[0], color: col, breakLine: !!sub } },
      ...(sub ? [{ text: sub, options: { fontSize: fs[1], color: col2 } }] : [])],
    { isTextBox: true, x: x + 0.08, y, w: w - 0.16, h, align: "center", valign: "middle", margin: 0, objectName: name + " text" });
  };
  const arrowR = (s, x1, y, x2, name) => s.addShape(pres.shapes.LINE, { x: x1, y, w: x2 - x1, h: 0, line: { color: HEX.dk1, width: 1.25, endArrowType: "triangle" }, objectName: name });
  const arrowD = (s, x, y1, y2, name) => s.addShape(pres.shapes.LINE, { x, y: y1, w: 0, h: y2 - y1, line: { color: HEX.dk1, width: 1.25, endArrowType: "triangle" }, objectName: name });
  const lineH = (s, x1, y, x2, name, o = {}) => s.addShape(pres.shapes.LINE, { x: x1, y, w: x2 - x1, h: 0, line: { color: o.color || HEX.dk1, width: o.width || 1.25, dashType: o.dash }, objectName: name });
  const lineV = (s, x, y1, y2, name, o = {}) => s.addShape(pres.shapes.LINE, { x, y: y1, w: 0, h: y2 - y1, line: { color: o.color || HEX.dk1, width: o.width || 1.25, dashType: o.dash }, objectName: name });
  const table = (s, head, rows, o) => {
    const hdr = head.map((h) => ({ text: h, options: { bold: true, color: HEX.lt1, fill: { color: HEX.dk1 }, fontSize: o.fontSize || 12 } }));
    const body = rows.map((r, i) => r.map((c) => ({ text: String(c), options: { fontSize: o.fontSize || 12, color: HEX.dk1,
      bold: (o.emph || []).includes(i), fill: { color: (o.emph || []).includes(i) ? HEX.lt2 : HEX.lt1 } } })));
    s.addTable([hdr, ...body], Object.assign({ x: 0.6, y: 1.55, w: 12.1, border: { type: "solid", pt: 0.5, color: GRAY.g3 },
      margin: [3, 5, 3, 5], valign: "middle", fontFace: THEME.bodyFontFace, autoPage: false }, o));
  };
  const chartBase = (o) => Object.assign({
    catAxisLabelColor: HEX.dk2, valAxisLabelColor: HEX.dk2, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 11, valAxisLabelFontSize: 10, valGridLine: { color: GRAY.g4, size: 0.5 }, catGridLine: { style: "none" },
    dataLabelFontFace: "+mn-lt", dataLabelFontSize: 11, dataLabelColor: HEX.dk1, showValue: true, dataLabelPosition: "outEnd",
    dataLabelFormatCode: "0.00", showLegend: false, legendFontFace: "+mn-lt", legendFontSize: 11, legendColor: HEX.dk2,
    showTitle: true, titleFontFace: "+mn-lt", titleFontSize: 12, titleColor: HEX.dk1, valAxisLineShow: false,
    catAxisLineColor: GRAY.g2,
  }, o);
  // grouped bars: series = [[name, values], ...]
  const bars = (s, cats, series, o) => s.addChart(pres.charts.BAR, series.map((x) => ({ name: x[0], labels: cats, values: x[1] })),
    chartBase(Object.assign({ barDir: "col", barGapWidthPct: 60, chartColors: series.length > 1 ? [HEX.dk1, GRAY.g2, GRAY.g3] : [HEX.dk1],
      valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, showLegend: series.length > 1, legendPos: "t" }, o)));
  // one series, one colour per bar (ours black, the rest grey)
  const solo = (s, cats, values, colors, o) => s.addChart(pres.charts.BAR, [{ name: o.seriesName || "value", labels: cats, values }],
    chartBase(Object.assign({ barDir: "col", barGapWidthPct: 45, chartColors: colors, valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25 }, o)));
  const takeaway = (s, t, y = 6.25) => {
    card(s, 0.6, y, 12.1, 0.6, "takeaway", "dark");
    text(s, t, { x: 0.85, y, w: 11.6, h: 0.6, fontSize: 15, bold: true, color: C.background1, valign: "middle", objectName: "takeaway text" });
  };
  // a horizontal flow of boxes joined by arrows; items: [title, sub, style]
  const flow = (s, items, x0, y, w, h, gap, name, fsz = [14, 11.5]) => {
    items.forEach(([t, sub, st], i) => {
      const x = x0 + i * (w + gap);
      box(s, x, y, w, h, t, sub, st || "light", `${name} ${i}`, fsz);
      if (i < items.length - 1) arrowR(s, x + w + 0.03, y + h / 2, x + w + gap - 0.03, `${name} arrow ${i}`);
    });
  };

  let s;

  // =========================================================================================== TITLE
  pres.addSection({ title: "Title" });
  s = pres.addSlide({ masterName: "Mono Title", sectionTitle: "Title" });
  curTitle = "Title";
  s.addText("Feeling touch through motor current", { placeholder: "title" });
  s.addText("A robot's motors already feel every push. SVC (Sensorless Visible Contact) turns that signal into touch: "
    + "is something touching, where, how hard, and how sure. We show that learning robots can use it in place of force and touch sensors.", { placeholder: "body" });
  {
    const imgs = [["rl_grasp_vx300s_svc_placed.jpg", "ViperX 300 S arm and gripper"], ["rl_grasp_ur5e_leap_current_placed.jpg", "LEAP four-fingered hand on a UR5e arm"],
      ["libero_agentview.jpg", "Franka Panda in the LIBERO benchmark"]];
    for (let i = 0; i < 3; i++) {
      const b = await image(s, MEDIA(imgs[i][0]), 0.8 + i * 3.98, 4.35, 3.78, 2.13, "title image " + i, { frame: false });
      if (b) text(s, imgs[i][1], { x: b.x, y: b.y + b.h + 0.06, w: b.w, h: 0.3, fontSize: 11, color: C.accent3 });
    }
  }
  text(s, "B.Tech Project  ·  IIT Dharwad  ·  Simulation study (MuJoCo physics)", { x: 0.8, y: 0.45, w: 11.7, h: 0.35, fontSize: 12, color: C.accent3 });
  notes(s, "Good morning. My project is about giving robots a sense of touch without adding any sensor. "
    + "Every electric motor draws a current that is proportional to the force it produces. So when the robot touches something, the current already changes: "
    + "the robot already 'feels' the contact, we just don't read it. SVC turns that current into a contact estimate: is something touching, where on the robot, how hard, and how sure we are. "
    + "Then I test whether robot-learning methods can use it instead of expensive force and touch sensors. "
    + "These are the three robots I used: a ViperX arm with a gripper, a four-fingered LEAP hand, and the Franka Panda in the LIBERO benchmark. "
    + "Everything I show is in simulation, in the MuJoCo physics engine, with a deliberately realistic motor model.");

  // ------------------------------------------------------------------ the talk in one slide
  {
    s = content("THE TALK IN ONE SLIDE", "Motor current can stand in for force and touch sensors", "Title");
    const ilAll = [0.719, 0.914];
    const W = [
      ["0", "added sensors", "Only the current that every servo motor already reports, plus its joint angles."],
      ["0.72 → 0.91", "imitation-learning success", "10 LIBERO tasks: drawing the felt contact into the camera image raises success, matching a perfect contact sensor."],
      ["2 of 2", "force tasks learned on every run", "Reinforcement learning: weight sorting and peg insertion. No other current-based input does this."],
    ];
    W.forEach(([big, lab, body], i) => {
      const x = 0.6 + i * 4.1;
      card(s, x, 1.6, 3.85, 2.6, "headline card " + i, i === 0 ? "dark" : "light");
      const dk = i === 0;
      stat(s, x + 0.3, 1.8, 3.3, big, lab, "headline " + i, { size: 36, light: dk, ls: 13, lh: 0.35 });
      text(s, body, { x: x + 0.3, y: 2.85, w: 3.3, h: 1.5, fontSize: 13, color: dk ? C.accent4 : C.text2 });
    });
    text(s, "HOW THE TALK FLOWS", { x: 0.6, y: 4.75, w: 6, h: 0.3, fontSize: 11, bold: true, color: C.accent2 });
    const agenda = ["Problem", "Why it matters", "Prior work", "Approach", "Dead ends", "Architecture", "Results", "Realism", "Limits"];
    const cw = 12.1 / agenda.length;
    agenda.forEach((t, i) => {
      s.addShape(pres.shapes.CHEVRON, { x: 0.6 + i * cw, y: 5.15, w: cw + 0.05, h: 0.75, fill: { color: i % 2 ? HEX.lt2 : GRAY.g4 },
        line: { color: HEX.lt1, width: 1.5 }, objectName: "agenda " + i });
      text(s, t, { x: 0.6 + i * cw + 0.25, y: 5.15, w: cw - 0.3, h: 0.75, fontSize: 12, bold: true, align: "center", valign: "middle", objectName: "agenda text " + i });
    });
    text(s, "All results are in simulation, measured on test episodes never used for tuning or training.", { x: 0.6, y: 6.15, w: 12.1, h: 0.4, fontSize: 12, color: C.text2 });
    notes(s, "Here is the whole talk in one slide. The claim: motor current can replace force and touch sensors for learning robots. "
      + `Three numbers back it. Zero added sensors: we only use the current every servo already reports. In imitation learning, drawing the felt contact into the camera image raises success from ${ilAll[0]} to ${ilAll[1]} over ten tasks, which matches a perfect contact sensor. `
      + "In reinforcement learning, SVC is the only current-based input that learns both force tasks, weight sorting and peg insertion, on every training run. "
      + "The talk follows the arrow at the bottom: the problem, why it matters, what others did, my approach, what did not work, the final architecture, results, how realistic it is, and the limits.");
  }

  // =========================================================================================== 1. PROBLEM
  s = divider("01", "Problem statement", "Robots succeed or fail at the moment of contact, and most robots cannot feel it.", "1 Problem");
  notes(s, "Section one: the problem.");
  s = content("PROBLEM STATEMENT", "Contact decides the task, but it is hidden and costly to sense", "1 Problem");
  {
    const items = [
      ["eyeslash", "Hidden", "Contact happens under a fingertip or behind the object. In the camera image it is almost invisible, and weight is not visible at all."],
      ["money", "Costly to sense", "Wrist force/torque sensors and touch skins are expensive, fragile and need extra wiring. Low-cost arms and hands have neither."],
      ["bolt", "Already measured", "Every motor reports its current, and current means force. The robot already feels the contact; nobody reads it."],
    ];
    items.forEach(([k, h, b], i) => {
      const x = 0.6 + i * 4.1;
      card(s, x, 1.6, 3.85, 3.4, "problem card " + i, "light");
      circleIcon(s, k, x + 0.3, 1.85, 0.75, "problem " + h);
      text(s, h, { x: x + 0.3, y: 2.75, w: 3.3, h: 0.45, fontSize: 20, bold: true, fontFace: THEME.headFontFace });
      text(s, b, { x: x + 0.3, y: 3.25, w: 3.3, h: 1.7, fontSize: 14, color: C.text2 });
    });
    card(s, 0.6, 5.3, 12.1, 1.25, "question card", "dark");
    text(s, "Question: can motor current act as a robot's sense of touch, and can learning robots use it instead of real force and touch sensors?",
      { x: 0.9, y: 5.3, w: 11.5, h: 1.25, fontSize: 19, bold: true, color: C.background1, valign: "middle" });
  }
  notes(s, "Most of manipulation is decided at the moment of contact: did I grasp it, how heavy is it, is the peg jammed. Three facts make this hard. "
    + "First, contact is hidden: it happens under a fingertip or behind the object, so a camera barely sees it, and a camera can never see weight. "
    + "Second, sensing it is expensive: wrist force sensors and touch skins cost a lot, break, and need wiring, so cheap robots don't have them. "
    + "Third, and this is the opportunity: every motor already reports its current, and current is proportional to torque. "
    + "So my question is: can motor current act as the robot's sense of touch, and can learning robots use it in place of real sensors?");

  s = content("THE KEY IDEA", "A push on the robot shows up in its motor current", "1 Problem");
  {
    flow(s, [
      ["Something pushes on the robot", "contact force F", "outline"],
      ["Every joint feels a torque", "τ_ext = Jᵀ F", "outline"],
      ["The motor pushes back to hold its position", "more motor torque", "outline"],
      ["Its current rises", "i = τ / kₜ", "outline"],
      ["The servo already reports it", "every 4 ms, in 2.69 mA steps", "dark"],
    ], 0.6, 1.65, 2.17, 1.35, 0.31, "idea flow", [14, 12]);
    text(s, "THE CATCH: CONTACT IS ONLY A SMALL PART OF THE CURRENT", { x: 0.6, y: 3.45, w: 12, h: 0.3, fontSize: 11, bold: true, color: C.accent2 });
    text(s, "kₜ · i  =", { x: 0.6, y: 3.9, w: 1.3, h: 1.0, fontSize: 22, bold: true, valign: "middle", fontFace: THEME.headFontFace });
    const parts = [["holding the arm up", "gravity", "light", 2.1], ["speeding up / slowing down", "inertia", "light", 2.1],
      ["joint friction", "changes with wear and heat", "light", 2.1], ["CONTACT", "what we want", "dark", 1.6], ["noise and offset", "sensor errors", "light", 1.75]];
    let x = 1.95;
    parts.forEach(([t, sub, st, w], i) => {
      box(s, x, 3.9, w, 1.0, t, sub, st, "current part " + i, [14, 11]);
      x += w;
      if (i < parts.length - 1) text(s, "+", { x, y: 3.9, w: 0.3, h: 1.0, fontSize: 22, bold: true, align: "center", valign: "middle", objectName: "plus " + i });
      x += 0.3;
    });
    text(s, "Raw current cannot tell a light touch from a fast swing or a sticky joint. The estimator must remove everything except the contact, using a model of the robot's own physics.",
      { x: 0.6, y: 5.1, w: 12.1, h: 0.7, fontSize: 14, color: C.text2 });
  }
  takeaway(s, "The job: peel away gravity, motion, friction and noise, and keep only the touch.");
  notes(s, "The key idea, as a chain. Something pushes on the robot with a force F. Through the robot's geometry, the Jacobian J, every joint feels a torque, J-transpose F. "
    + "Each motor is told to hold its position, so it pushes back, and to produce that torque it draws more current: current is torque divided by the torque constant k-t. "
    + "And the servo already reports that current, every 4 milliseconds, in steps of 2.69 milliamps. "
    + "The catch is in the bottom row. The current also contains the effort to hold the arm up against gravity, to accelerate it, to overcome joint friction, plus noise and offsets. "
    + "The contact is a small part of that. So raw current cannot tell a light touch from a fast swing or a sticky joint. "
    + "The whole estimator is about peeling away everything that is not contact, using a physics model of the robot.");

  // =========================================================================================== 2. WHY
  s = divider("02", "Why this?", "Touch decides whether many everyday tasks succeed, and reading it from current costs nothing.", "2 Why");
  notes(s, "Section two: why this matters, shown with our own results.");
  const wsBlind = evalv2("blind"), wsSvc = evalv2("svc");
  const trayBlind = trayAcc(wsBlind), traySvc = trayAcc(wsSvc);
  s = content("WHY THIS? · EXAMPLE 1", "Without touch, the robot cannot tell what it is holding", "2 Why");
  await video(s, "ws_vx300s_blind_wrong_tray", 0.6, 1.5, 5.9, 4.1, `No touch (camera + joint angles): right tray only ${fmt(trayBlind)} of the time, a coin flip`);
  await video(s, "ws_vx300s_svc_placed", 6.8, 1.5, 5.9, 4.1, `With SVC (motor current only): it feels the weight, right tray ${fmt(traySvc)} of the time`);
  takeaway(s, "Task: sort objects that look identical by their weight. No camera can solve it; only a sense of force can.");
  notes(s, "Here is the clearest example. The robot must sort objects that look identical into two trays by their weight. "
    + `On the left, the robot has only the camera and its joint angles. It picks the object up fine, but it cannot know the weight, so it chooses the right tray only ${fmt(trayBlind)} of the time: a coin flip. `
    + `On the right, the same robot with SVC: from the motor current alone it feels how heavy the object is, and chooses the right tray ${fmt(traySvc)} of the time. `
    + "No camera trick can solve this task. It needs force.");

  s = content("WHY THIS? · MORE EXAMPLES FROM OUR RESULTS", "Wherever force matters, feeling it changes the outcome", "2 Why");
  {
    const pegBlind = [0, 1, 2].map((k) => readJSON(`${PEG}/blind-peg_search_s${k}/eval.json`)).filter((e) => e && e.jammed !== undefined);
    const jam = pegBlind.length ? Math.round(100 * mean(pegBlind.map((e) => e.jammed))) : 54;
    const T = [
      ["ws_vx300s_svc_placed.jpg", null, "Sort look-alike objects by weight", "reinforcement learning · ViperX", `${fmt(trayBlind)} → ${fmt(traySvc)}`, "right tray: no touch → SVC"],
      [null, "arrows", "Insert a peg into a tight hole", "reinforcement learning · ViperX", `${jam} % jam → 0.97+`, "no touch jams the peg; SVC inserts it on every run"],
      ["ft_vx300s_steel_weight.jpg", null, "Weigh what it holds, with no scale", "software force sensor · ViperX", "± 17–38 g", "error weighing a 500 g steel weight"],
      ["ft_ur5e_leap_water_bottle.jpg", null, "Grasp and place with four fingers", "software force sensor · LEAP hand", "40 / 40", "objects placed; grip and release decided from current"],
      ["libero_overlay.jpg", null, "Learn tasks from demonstrations", "imitation learning · Panda, 10 tasks", "0.72 → 0.91", "success: camera only → camera + felt contact"],
      [null, "sync", "Keep working when a real sensor drifts", "imitation learning · ViperX", "0.73 vs 0.99", "right tray: real F/T sensor with 1 N drift vs SVC"],
    ];
    for (let i = 0; i < T.length; i++) {
      const [img, ik, title, kind, big, lab] = T[i];
      const col = i % 3, row = Math.floor(i / 3);
      const x = 0.6 + col * 4.1, y = 1.55 + row * 2.67, w = 3.9, h = 2.5;
      card(s, x, y, w, h, "example card " + i, "light");
      if (img) await image(s, MEDIA(img), x + 0.15, y + 0.15, 1.65, 0.93, "example image " + i, { align: "left" });
      else circleIcon(s, ik, x + 0.55, y + 0.12, 0.92, "example icon " + i);
      text(s, title, { x: x + 1.95, y: y + 0.12, w: 1.85, h: 0.95, fontSize: 14, bold: true, valign: "middle" });
      text(s, kind, { x: x + 0.15, y: y + 1.15, w: 3.6, h: 0.25, fontSize: 10, color: C.accent2, bold: true });
      text(s, big, { x: x + 0.15, y: y + 1.45, w: 3.6, h: 0.55, fontSize: 28, bold: true, fontFace: THEME.headFontFace });
      text(s, lab, { x: x + 0.15, y: y + 2.02, w: 3.6, h: 0.4, fontSize: 12, color: C.text2 });
    }
  }
  notes(s, "Weight sorting is the most obvious example, but it is not the only one. Here are six results from this project where feeling force changes the outcome. "
    + "One: weight sorting, from a coin flip to almost always the right tray. "
    + "Two: inserting a peg into a tight hole. Without touch the policy jams the peg in about half of the episodes; with SVC it inserts it on every training run. "
    + "Three: weighing what the robot holds, with no scale: a 500 gram steel weight is read within 17 to 38 grams, from current alone. "
    + "Four: a four-fingered hand grasped and placed 40 of 40 objects, deciding grip and release from current. "
    + "Five: learning from demonstrations on ten benchmark tasks: success goes from 0.72 to 0.91 when the felt contact is drawn into the camera image. "
    + "Six: real force sensors drift. A policy trained with a real wrist sensor whose zero drifts by 1 newton falls to 0.73 right-tray rate; SVC stays at 0.99. "
    + "I will come back to each of these in the results.");

  s = content("WHY THIS?", "Why read touch from motor current instead of adding a sensor", "2 Why");
  {
    const items = [
      ["$0", "extra hardware", "Dynamixel-class servos already report their current on the data bus. No sensor, no wiring, nothing to break or recalibrate."],
      ["3", "uses from one signal", "Drawn into the camera image for imitation learning, used as a software force sensor, and given to reinforcement learning."],
      ["3", "different robots, one method", "A gripper, a four-fingered hand and an industrial arm. Only one detection threshold changes per robot."],
    ];
    items.forEach(([big, lab, body], i) => {
      const x = 0.6 + i * 4.1;
      card(s, x, 1.6, 3.85, 4.35, "why card " + i, "outline");
      stat(s, x + 0.3, 1.85, 3.3, big, lab, "why " + i, { size: 48, ls: 15, gap: 0.8, lh: 0.4 });
      text(s, body, { x: x + 0.3, y: 3.3, w: 3.3, h: 2.5, fontSize: 17, color: C.text2 });
    });
  }
  takeaway(s, "Touch for robots that cannot afford a force sensor, and a backup for those that have one.");
  notes(s, "Why current, instead of just adding a sensor? Three reasons. One: it costs nothing. The servos used in low-cost robots, like Dynamixels, already report current over their data bus. "
    + "Two: one signal gives three uses, which I show later: an overlay on the camera image for imitation learning, a software force sensor that can weigh things, and an input for reinforcement learning. "
    + "Three: the same method works on three very different robots, a gripper, a four-fingered hand and an industrial arm; only one detection threshold changes per robot. "
    + "So this gives touch to robots that cannot afford a force sensor, and a drift-free backup to those that have one.");

  // =========================================================================================== 3. RELATED WORK
  s = divider("03", "What others have done", "Others add a sensor, or learn a mapping that is tied to one robot and one task.", "3 Related work");
  notes(s, "Section three: related work.");
  s = content("WHAT OTHERS HAVE DONE", "Ways to give a robot a sense of touch", "3 Related work");
  table(s, ["approach", "extra hardware", "where is the contact?", "how hard?", "how sure?", "main limitation"],
    [
      ["Wrist force/torque sensor", "F/T sensor", "no: one total force at the wrist", "yes", "no", "expensive, drifts"],
      ["Touch skin (e.g. Visible Touch)", "tactile pads + wiring", "only on the pads", "yes", "no", "sensor needed in training and use"],
      ["Collision observers (Haddadin, De Luca)", "torque sensing / precise drives", "only which link", "yes", "no", "industrial arms"],
      ["Contact particle filter (Manuelli & Tedrake)", "joint torque sensors", "yes", "yes", "yes", "needs torque sensors"],
      ["Current as Touch (Ma et al.)", "none", "no", "only implicitly", "no", "raw current learned per hand and task"],
      ["SVC (this work)", "none", "yes, 19–28 mm", "yes: force, grip, mass", "yes", "simulation only, so far"],
    ], { emph: [5], fontSize: 14, colW: [3.2, 1.95, 2.25, 1.6, 1.25, 1.85], y: 1.6, margin: [6, 6, 6, 6] });
  takeaway(s, "SVC combines the physics of contact observers with the cheap signal of Current as Touch, in a form any policy can use.");
  notes(s, "How have others given robots touch? The usual answer is to add a sensor: a wrist force/torque sensor, which only gives the total force at the wrist and drifts, "
    + "or touch skin, as in Visible Touch, which needs the sensor both in training and in use. "
    + "Industrial robotics has collision observers from Haddadin and De Luca, but they rely on precise drives or torque sensors and only say which link was hit. "
    + "Manuelli and Tedrake's contact particle filter does locate contact with a confidence, but needs joint torque sensors. "
    + "The closest work is Current as Touch by Ma and colleagues: no extra hardware, but they feed raw current into a learned policy, which is tied to one hand and one task. "
    + "SVC sits in the last row: no hardware, and it explicitly says where, how hard and how sure, which any policy can then use. Its limitation is that it is simulation only so far. "
    + "Current as Touch is also one of my baselines, so we compare against it directly.");

  // =========================================================================================== 4. APPROACH
  s = divider("04", "How I tackled this problem", "Simulate the motor honestly, estimate contact with physics, use it three ways, compare fairly.", "4 Approach");
  notes(s, "Section four: my approach.");
  s = content("HOW I TACKLED IT", "Four steps", "4 Approach");
  {
    const steps = [
      ["1", "Simulate the motor honestly", "MuJoCo physics, plus the current a real Dynamixel servo would report: 2.69 mA steps, noise, a wrong torque constant, friction."],
      ["2", "Estimate contact with physics", "Turn current into the outside torque on each joint, then into where the robot is touched and how hard, with a confidence. No neural network."],
      ["3", "Use it three ways", "Draw it into the camera image (imitation learning), weigh objects (software force sensor), give it to reinforcement learning."],
      ["4", "Compare fairly", "Same robot, task and test episodes for every input: no force, raw current, Current as Touch, SVC, a perfect sensor."],
    ];
    steps.forEach(([n, h, b], i) => {
      const x = 0.6 + i * 3.08;
      const dark = i === 1;
      card(s, x, 1.65, 2.85, 4.35, "step " + n, dark ? "dark" : "light");
      text(s, n, { x: x + 0.25, y: 1.85, w: 1, h: 0.8, fontSize: 44, bold: true, color: dark ? C.background1 : C.text1, fontFace: THEME.headFontFace });
      text(s, h, { x: x + 0.25, y: 2.75, w: 2.4, h: 0.9, fontSize: 17, bold: true, color: dark ? C.background1 : C.text1 });
      text(s, b, { x: x + 0.25, y: 3.7, w: 2.4, h: 2.2, fontSize: 15, color: dark ? C.accent4 : C.text2 });
      if (i < 3) arrowR(s, x + 2.88, 3.85, x + 3.05, "step arrow " + i);
    });
  }
  takeaway(s, "Only the touch input changes between experiments; robot, controller and test episodes stay the same.");
  notes(s, "The approach has four steps. Step one: simulate the motor honestly. MuJoCo gives the physics, and on top I model what a real Dynamixel would report: "
    + "current in 2.69 milliamp steps, noise, a torque constant that is off, and friction. "
    + "Step two, the core: estimate contact with physics, not with a neural network. Current becomes the outside torque on each joint, and that becomes a location and a force on the robot's surface, with a confidence. "
    + "Step three: use the estimate in three ways. Step four: compare fairly. Every touch input is tested on the same robot, the same task and the same test episodes, "
    + "against no force, raw current, the Current as Touch method, and a perfect sensor.");

  s = content("HOW I TACKLED IT · THE ESTIMATOR", "Five questions, five physics blocks", "4 Approach");
  {
    const B = [
      ["How much outside push is on each joint?", "Momentum observer", "outside torque per joint"],
      ["Is it only friction?", "Online friction learning", "friction removed while running"],
      ["Which push, and where, explains it?", "Friction-cone fit", "best force at every surface point"],
      ["Where exactly, and how sure?", "Particle filter", "location, force, uncertainty"],
      ["Is it real contact or noise?", "Detection", "chance of contact per part"],
    ];
    const w = 2.25, gap = 0.21, y = 2.05, h = 1.45;
    B.forEach(([q, name, out], i) => {
      const x = 0.6 + i * (w + gap);
      text(s, q, { x, y: 1.5, w, h: 0.5, fontSize: 12, italic: true, color: C.text2, align: "center", valign: "bottom" });
      box(s, x, y, w, h, name, out, i === 0 ? "dark" : "light", "est block " + i, [15, 12]);
      if (i < B.length - 1) arrowR(s, x + w + 0.02, y + h / 2, x + w + gap - 0.02, "est arrow " + i);
    });
    text(s, "WHY EACH BLOCK IS NEEDED", { x: 0.6, y: 3.75, w: 6, h: 0.3, fontSize: 11, bold: true, color: C.accent2 });
    const why = [
      "Current mixes contact with the effort to move the arm. The observer subtracts the robot's own dynamics, without measuring acceleration.",
      "Joint friction is large and changes. Learned only while nothing touches the robot, so contact is never learned away.",
      "Torque tells how hard, not where. Contact can only push, inside a friction cone; that rules out most places.",
      "One reading is ambiguous. Hundreds of candidate points slide over the surface and keep the ones that fit over time.",
      "A single threshold gave false alarms on one robot and misses on another, so each robot has its own.",
    ];
    why.forEach((t, i) => text(s, t, { x: 0.6 + i * (w + gap), y: 4.1, w, h: 1.5, fontSize: 12, color: C.text1 }));
    card(s, 0.6, 5.65, 12.1, 0.5, "camera card", "outline");
    text(s, [{ text: "Optional camera:  ", options: { bold: true } }, { text: "vision may confirm a contact the current nearly supports, but never create one. Location error drops 35–43 %." }],
      { x: 0.8, y: 5.65, w: 11.8, h: 0.5, fontSize: 13, valign: "middle" });
  }
  takeaway(s, "Each block exists because the estimator without it failed a test.", 6.3);
  notes(s, "The estimator answers five questions in a row, and each block exists because the version without it failed. "
    + "First, how much outside push is on each joint? Current mixes contact with the effort of moving the arm, so a momentum observer subtracts the robot's own dynamics, and it does so without differentiating velocity to get acceleration, which would be very noisy. "
    + "Second, is it only friction? Joint friction is large and changes, so it is learned online, but only while nothing is touching, so the contact itself is never learned away. "
    + "Third, which push, and where? Torque tells how hard, not where. A contact can only push, never pull, and must lie inside a friction cone. Fitting that at every surface point rules out most places. "
    + "Fourth, where exactly and how sure? One reading is ambiguous, so hundreds of candidate points slide over the surface and keep the ones that explain the data over time. "
    + "Fifth, is it real? A single detection threshold gave false alarms on one robot and misses on another, so each robot has its own. "
    + "Optionally a camera can help, but under one rule: it can confirm a contact the current nearly supports, never create one. That cut the location error by 35 to 43 percent.");

  s = content("HOW I TACKLED IT · THE MATHS", "The equations behind each block", "4 Approach");
  table(s, ["block", "key equation", "in words"],
    [
      ["Momentum observer", "r = K · ( p(t) − p(0) − ∫ (τ_motor + Ṁq̇ − b + r) dt ),   so   ṙ = K (τ_ext − r)",
        "r follows the true outside torque with a 25 ms lag (K = 40 /s); p = M q̇ is the momentum, b is gravity and Coriolis"],
      ["Friction learning", "τ_f = − F_c · tanh(q̇ / ε) − F_v · q̇",
        "Coulomb + viscous friction per joint, fitted by recursive least squares on contact-free motion"],
      ["Friction-cone fit", "min over λ ≥ 0 of  ‖ J(x)ᵀ E λ − r ‖²,   f = E λ",
        "best pushing force at surface point x; E = 6 edges of the friction cone (μ = 0.6); error e(x) = fit residual"],
      ["Particle filter", "weight(x) ∝ exp( − e(x) / 2σ² )",
        "300 candidate points per part; σ = calibrated current noise; points hop to surface neighbours"],
      ["Detection", "Δ = e_no contact − min e(x),   P(contact) = Δᵏ / (Δᵏ + θᵏ)",
        "how much better 'contact' explains the data than 'no contact'; θ = 16 ViperX, 4 LEAP, 64 Panda"],
    ], { fontSize: 13, colW: [1.9, 6.0, 4.2], y: 1.55, margin: [9, 8, 9, 8] });
  takeaway(s, "Everything is model-based: the only learned quantities are friction coefficients, fitted online.");
  notes(s, "For those who want the maths, here are the equations behind each block. "
    + "The momentum observer: r is K times the change in momentum minus the integral of the known torques and r itself. Differentiating shows that r follows the true outside torque as a first-order filter, r-dot equals K times tau-ext minus r. With K equal to 40 per second, that is a 25 millisecond lag. "
    + "Friction: Coulomb plus viscous friction per joint, fitted online with recursive least squares, only during contact-free motion. "
    + "The cone fit: for each candidate surface point x, find the non-negative combination of the six cone edges whose joint torques best match r. The leftover error e(x) says how well a push at x explains the data. "
    + "The particle filter weights 300 candidate points by exp of minus e over 2 sigma squared, where sigma is the calibrated noise. "
    + "Detection compares the best contact explanation against 'no contact'; the gap goes through a Hill curve with a robot-specific threshold. "
    + "There is no neural network in the estimator: the only learned numbers are the friction coefficients, fitted online.");

  s = content("HOW I TACKLED IT", "From motor current to a contact the policy can see", "4 Approach");
  await image(s, P("figures", "fig_concept.png"), 0.6, 1.5, 12.1, 4.6, "concept figure", { frame: false });
  takeaway(s, "Left: elbow current. Middle: estimated vs true outside torque. Right: the estimate drawn into the camera image.");
  notes(s, "This figure shows the whole idea on one real episode. Top row: the pipeline. Bottom left: the raw elbow current, the only input; you cannot see the contact in it by eye. "
    + "Middle: the estimated outside torque, in blue, follows the true one, in grey, closely, even though the estimator never sees the truth. "
    + "Right: the estimate is drawn into the camera image as a green marker and arrow, so an ordinary image-based policy can 'see' the touch.");

  // =========================================================================================== 5. WHAT DIDN'T WORK
  s = divider("05", "What didn't work", "Dead ends that shaped the final design.", "5 What failed");
  notes(s, "Section five: what didn't work. These dead ends explain why the final design looks the way it does.");
  const deadEnds = (s, rows, name) => {
    const y0 = 1.95, rh = 0.8;
    text(s, "WE TRIED", { x: 0.6, y: 1.55, w: 4, h: 0.3, fontSize: 11, bold: true, color: C.accent2 });
    text(s, "RESULT", { x: 5.15, y: 1.55, w: 3, h: 0.3, fontSize: 11, bold: true, color: C.accent2 });
    text(s, "SO THE FINAL DESIGN USES", { x: 8.6, y: 1.55, w: 4, h: 0.3, fontSize: 11, bold: true, color: C.accent2 });
    rows.forEach(([a, b, c], i) => {
      const y = y0 + i * rh;
      card(s, 0.6, y, 4.25, rh - 0.12, `${name} tried ${i}`, "light");
      text(s, a, { x: 0.75, y, w: 4.0, h: rh - 0.12, fontSize: 13.5, valign: "middle" });
      circleIcon(s, "times", 4.95, y + (rh - 0.12) / 2 - 0.15, 0.3, `${name} cross ${i}`, false);
      text(s, b, { x: 5.35, y, w: 2.75, h: rh - 0.12, fontSize: 13, color: C.text2, valign: "middle" });
      arrowR(s, 8.22, y + (rh - 0.12) / 2, 8.55, `${name} arrow ${i}`);
      card(s, 8.6, y, 4.1, rh - 0.12, `${name} kept ${i}`, "outline");
      text(s, c, { x: 8.75, y, w: 3.85, h: rh - 0.12, fontSize: 13.5, bold: true, valign: "middle" });
    });
  };
  s = content("WHAT DIDN'T WORK · SENSING", "Dead ends in the estimator", "5 What failed");
  deadEnds(s, [
    ["A neural network instead of the physics model", "same data: could not tell contact from a held load (0.49 vs 0.96); a learned force guard doubled the weighing error", "physics only, no neural network"],
    ["Letting the camera decide contact alone", "it invented contacts that were not there", "camera may confirm, never create"],
    ["One detection threshold for every robot", "false alarms on one robot, misses on another", "one threshold per robot"],
    ["Add-ons: skip suspicious friction updates, keep the contact points through short dropouts, learn the current offset",
      "same score (0.811 vs 0.811); offset learning only +0.02", "the simpler estimator"],
    ["Moving the arm to poses chosen to locate the contact better", "only 0–16 % better than random poses", "dropped"],
  ], "sense");
  takeaway(s, "The estimator stays simple and fully physical: every extra learned or clever part failed to beat it.");
  notes(s, "First, the dead ends on the sensing side. A learned contact model overfit, and a learned guard on the force channel doubled the weighing error, so the estimator stayed pure physics. "
    + "Letting the camera decide contact on its own invented contacts, which is where the 'confirm, never create' rule came from. "
    + "One detection threshold for every robot gave false alarms on one and misses on another, so each robot got its own. "
    + "I also tried several refinements to the estimator: a friction gate, freezing the candidate points during contact, and learning the current offset online. "
    + "They scored the same, 0.811 against 0.811 on the palm, or gained only 0.02 under offset, so I kept the simpler estimator. "
    + "And choosing special probing poses to sharpen the location was only 0 to 16 percent better than random, so I dropped it.");

  s = content("WHAT DIDN'T WORK · LEARNING", "Dead ends in how the robot learns", "5 What failed");
  deadEnds(s, [
    ["Drawing a blob as big as our uncertainty into the image", "hid the gripper and object: 0.819 vs 0.914", "a single contact marker"],
    ["RL discovering the whole motion by itself (no base motion)", "learned nothing on 0 of 15 runs, even with a perfect sensor", "RL learns the contact decisions on a base motion (residual RL)"],
    ["Tasks no input could learn (hand weight sorting, wiping)", "0 success even with a perfect sensor", "tasks where a perfect sensor can learn"],
    ["A peg task that could be solved without force", "no touch did as well as touch", "a tight peg task where force matters"],
    ["Plain grasping as a test of touch", "no touch 0.55 ties every sensor", "tasks whose outcome depends on force"],
  ], "learn");
  takeaway(s, "Touch only shows its value on tasks whose outcome depends on force, so those are the tasks we test.");
  notes(s, "Now the learning side. Drawing the full uncertainty cloud into the image confused the imitation policy: 0.819 against 0.914 for a single marker, so the overlay is a single point and arrow. "
    + "Reinforcement learning that steers every joint from zero learned nothing on 0 of 15 runs. So, following standard residual reinforcement learning, the policy learns the contact decisions, "
    + "how hard to grip, when to release, which tray, how to correct an insertion, on top of a base motion. "
    + "Some hand tasks, weight sorting with the hand and wiping, were too hard for reinforcement learning with any input, even a perfect sensor, so they cannot tell sensors apart. "
    + "A first peg task turned out to be solvable without force, so I built a tighter one where force matters. "
    + "And plain grasping is not a good test of touch: with no touch the success, 0.55, ties every sensor. Touch only helps when the outcome depends on force, so the tests focus on those tasks.");

  // =========================================================================================== 6. ARCHITECTURE
  s = divider("06", "My architecture", "Current in, contact out, used three ways.", "6 Architecture");
  notes(s, "Section six: the final architecture.");
  s = content("MY ARCHITECTURE", "Current in, contact out, used three ways", "6 Architecture");
  {
    const y1 = 1.8, h1 = 1.05, w = 1.85;
    const top = [["MuJoCo physics", "every 2 ms"], ["Motor model", "i = τ / kₜ + offset + noise, rounded to 2.69 mA"], ["Momentum observer", "current → joint torque"],
      ["Friction learning", "online, contact-free only"], ["Friction-cone fit", "which push explains it"], ["Particle filter + detection", "where, how hard, how sure"]];
    top.forEach(([t, sub], i) => {
      const x = 0.6 + i * 2.05;
      box(s, x, y1, w, h1, t, sub, i < 2 ? "outline" : "light", "arch top " + i, [13, 10.5]);
      if (i < 5) arrowR(s, x + w, y1 + h1 / 2, x + 2.05, "arch arrow " + i);
    });
    text(s, "SIMULATED ROBOT (the truth is hidden)", { x: 0.6, y: 1.48, w: 3.9, h: 0.28, fontSize: 10, bold: true, color: C.accent2 });
    text(s, "ESTIMATOR: physics, no learning, every 4 ms", { x: 4.7, y: 1.48, w: 8, h: 0.28, fontSize: 10, bold: true, color: C.accent2 });
    box(s, 3.3, 3.2, 6.7, 0.95, "Contact estimate", "chance of contact · location · force · held mass · uncertainty", "dark", "arch estimate", [16, 12]);
    lineV(s, 11.85, y1 + h1, 3.67, "arch down");
    s.addShape(pres.shapes.LINE, { x: 10.03, y: 3.67, w: 1.82, h: 0, line: { color: HEX.dk1, width: 1.25, beginArrowType: "triangle" }, objectName: "arch join" });
    const uses = [["Drawn into the camera image", "imitation learning (LIBERO, 10 tasks)"], ["Software force sensor", "weight, grip force, when to release"],
      ["11-number touch summary for RL", "wrist force & torque, grip, held mass, onset, P(contact), uncertainty"]];
    uses.forEach(([t, sub], i) => box(s, 0.6 + i * 4.1, 4.8, 3.85, 1.05, t, sub, "outline", "arch use " + i, [15, 11.5]));
    lineH(s, 2.52, 4.47, 10.77, "arch use bus");
    lineV(s, 6.65, 4.15, 4.47, "arch use stem");
    [2.52, 6.65, 10.77].forEach((x, i) => arrowD(s, x, 4.47, 4.8, "arch use arrow " + i));
    text(s, "The policy acts every 40 ms and moves the robot through inverse kinematics. The true force is used only to score results and for the perfect-sensor baseline.",
      { x: 0.6, y: 6.1, w: 12.1, h: 0.6, fontSize: 13, color: C.text2 });
  }
  notes(s, "This is the final system. On the left, the simulated robot: MuJoCo physics every 2 milliseconds, and the motor model, which turns the motor torque into current: "
    + "torque divided by the torque constant, plus offset and noise, rounded to the real register steps. The estimator never sees the true force. "
    + "Then the estimator, which runs every 4 milliseconds and is all physics: momentum observer, online friction learning, friction-cone fit, then the particle filter and detection. "
    + "The output, in black, is the contact estimate: the chance of contact, where, how hard, the held object's mass, and how uncertain we are. "
    + "It feeds three uses: an overlay on the camera image for imitation learning; a software force sensor that weighs objects and decides when to release; "
    + "and an 11-number touch summary for reinforcement learning: the wrist force and torque, grip force, held mass, contact onset, chance of contact and force uncertainty. "
    + "The policy acts every 40 milliseconds through inverse kinematics. The true force is only used to score the results and for the perfect-sensor baseline.");

  s = content("MY ARCHITECTURE", "Inside the estimator, on one episode", "6 Architecture");
  await image(s, P("figures", "fig_process_vx300s.png"), 0.6, 1.5, 6.4, 5.3, "process figure", { frame: false });
  {
    const steps = [["a", "Motor current, as the servo reports it: rounded and noisy"], ["b", "Estimated outside torque (thin) vs the truth (thick)"],
      ["c", "Chance of contact per jaw and palm; grey bands = true contact"], ["d", "Distance from the estimated to the true contact point"]];
    steps.forEach(([k, t], i) => {
      text(s, k, { x: 7.4, y: 1.8 + i * 1.05, w: 0.5, h: 0.6, fontSize: 28, bold: true, fontFace: THEME.headFontFace });
      text(s, t, { x: 8.0, y: 1.85 + i * 1.05, w: 4.7, h: 0.9, fontSize: 15, color: C.text2 });
    });
    card(s, 7.4, 6.0, 5.3, 0.8, "timing card", "dark");
    text(s, "Every 4 ms: read current → torque → cone fit → move 300 points. Every 40 ms the policy acts.",
      { x: 7.55, y: 6.0, w: 5.0, h: 0.8, fontSize: 13, bold: true, color: C.background1, valign: "middle" });
  }
  notes(s, "Here is the estimator on one episode, top to bottom. (a) The motor current as the servo reports it, rounded and noisy. "
    + "(b) The estimated outside torque, thin line, against the truth, thick line. "
    + "(c) The chance of contact for each jaw and the palm; the grey bands show when contact really happened. "
    + "(d) How far the estimated contact point is from the true one. "
    + "Timing: every 4 milliseconds the estimator reads current, updates torque, fits the cone and moves 300 candidate points; every 40 milliseconds the policy acts.");

  // =========================================================================================== 7. RESULTS
  s = divider("07", "Results", "Does it sense contact? Does it help robots learn? Does it beat real sensors?", "7 Results");
  notes(s, "Section seven: results, answering three questions: does current sense contact, does it help robots learn, and how does it compare with real sensors.");

  s = content("RESULTS · HOW WE COMPARE", "Every touch input gets exactly the same test", "7 Results");
  {
    flow(s, [
      ["Same robot, same task", "same controller and reward", "light"],
      ["One touch input at a time", "5 inputs, listed below", "light"],
      ["3–5 independent training runs", "different random seeds", "light"],
      ["Same 150 unseen test episodes", "never used in training", "light"],
      ["Rank test across runs", "Mann–Whitney U", "dark"],
    ], 0.6, 1.6, 2.17, 1.15, 0.31, "protocol", [14, 11.5]);
    const inputs = [
      ["No force", "camera + joint angles only"],
      ["Raw current", "the motor currents as numbers"],
      ["Current as Touch", "published method: raw current, learned"],
      ["SVC (ours)", "the physics contact estimate"],
      ["Perfect F/T + touch", "simulated ideal sensor: best case"],
    ];
    inputs.forEach(([t, d], i) => {
      const x = 0.6 + i * 2.48;
      box(s, x, 3.2, 2.17, 1.0, t, d, i === 3 ? "dark" : "outline", "input " + i, [14, 11]);
    });
    text(s, "HOW TO READ THE NUMBERS", { x: 0.6, y: 4.5, w: 6, h: 0.3, fontSize: 11, bold: true, color: C.accent2 });
    text(s, bullets([
      "Detection score (F1): 0 = useless, 1 = perfect. False alarm = contact reported when there is none.",
      "Success rates are shares of the 150 test episodes, averaged over the training runs.",
      "p = 0.004 with 5 runs each means every SVC run beat every run of the other input. With 3 runs each, the smallest possible p is 0.05.",
    ]), { x: 0.6, y: 4.85, w: 12.1, h: 1.4, fontSize: 14, color: C.text2 });
  }
  notes(s, "Before the numbers, how we compare. For each task, the robot, controller, reward and test episodes are fixed; only the touch input changes. "
    + "There are five inputs: no force at all, just camera and joint angles; raw current as numbers; Current as Touch, the published method; SVC; and a perfect force-and-touch sensor, simulated, which is the best case and not something a real robot has. "
    + "Each is trained 3 to 5 times with different random seeds, and every trained policy is tested on the same 150 unseen episodes. "
    + "Then a rank test across runs. A detail worth knowing: with 5 runs each, p = 0.004 means every SVC run beat every run of the competitor; with only 3 runs each, the smallest p possible is 0.05.");

  s = content("RESULTS · SENSING", "Current alone detects and locates contact", "7 Results");
  {
    const E = (readJSON("figures/numbers.json") || {}).estimator || {};
    const groups = [
      ["ViperX gripper", "ViperX 300s gripper", [["left_jaw", "left jaw"], ["right_jaw", "right jaw"], ["palm", "palm"]]],
      ["LEAP hand", "LEAP hand", [["index", "index"], ["middle", "middle"], ["ring", "ring"], ["thumb", "thumb"]]],
      ["Panda (LIBERO)", "Panda in LIBERO", [["left_finger", "left finger"], ["right_finger", "right finger"], ["hand", "hand body"]]],
    ];
    const ws = [2.75, 3.55, 2.75];
    let x = 0.6;
    groups.forEach(([lab, key, parts], i) => {
      const g = E[key] || {};
      const vals = parts.map(([k]) => (g[k] ? r2(g[k].f1[0]) : 0));
      solo(s, parts.map((p) => p[1]), vals, vals.map(() => (i === 1 ? HEX.dk1 : GRAY.g1)), { x, y: 1.5, w: ws[i], h: 3.65, title: lab,
        seriesName: "detection score (F1)", valAxisHidden: i > 0, valGridLine: { color: GRAY.g4, size: 0.5 }, catAxisLabelFontSize: 10 });
      x += ws[i] + 0.1;
    });
    const st = [["≤ 2.6 %", "false alarms on every robot"], ["19–28 mm", "location error on the ViperX"], ["13 mm", "with the camera confirming"]];
    st.forEach(([b, l], i) => stat(s, 10.0, 1.6 + i * 1.2, 2.7, b, l, "est stat " + i, { size: 30, lh: 0.4, gap: 0.6 }));
    text(s, "Weak spots: the ViperX jaws and the Panda's hand body are light parts that are rarely touched, so a touch there barely changes the current.",
      { x: 0.6, y: 5.3, w: 12.1, h: 0.6, fontSize: 13, color: C.text2 });
  }
  takeaway(s, "Measured on test episodes never used for tuning. Fingers and palms: 0.76–0.96. Thin or rarely touched parts: lower.");
  notes(s, "First question: can current alone sense contact? These are detection scores per robot part, on test episodes never used for tuning. "
    + "The LEAP hand's fingers score 0.94 to 0.96, the Panda's fingers 0.91 to 0.94, and the ViperX palm 0.76. "
    + "The weak spots are the ViperX jaws, 0.62 to 0.69, and the Panda's hand body, 0.35: these are thin or rarely touched parts, so a touch there barely changes the current. "
    + "False alarms stay at or below 2.6 percent on every robot. The contact location on the ViperX is found within 19 to 28 millimetres, and 13 millimetres when the camera confirms it.");

  s = content("RESULTS · SOFTWARE FORCE SENSOR", "Weighing a held object with motor current alone", "7 Results");
  await video(s, "ft_vx300s_steel_weight", 0.6, 1.55, 8.4, 4.75, "ViperX lifts a 500 g steel weight; its weight and the grip force come from motor current only");
  stat(s, 9.4, 1.8, 3.3, "17–38 g", "error weighing the held object", "ft stat 1");
  stat(s, 9.4, 3.2, 3.3, "± 0.06 N", "grip force error", "ft stat 2");
  stat(s, 9.4, 4.6, 3.3, "0.98–0.995", "jaw contact detection while holding (F1)", "ft stat 3");
  notes(s, "The first use: a software force sensor. Here the ViperX lifts a 500 gram steel weight, and the weight and grip force are computed only from motor current. "
    + "The weighing error is 17 to 38 grams, the grip force is within 0.06 newtons, and while holding, jaw contact detection scores 0.98 to 0.995.");

  s = content("RESULTS · IMITATION LEARNING", "Drawing the felt contact into the image raises success", "7 Results");
  solo(s, ["camera only", "+ perfect contact, all parts", "+ perfect contact, fingers", "+ SVC (ours)"], [0.719, 0.804, 0.898, 0.914],
    [GRAY.g2, GRAY.g2, GRAY.g2, HEX.dk1], { x: 0.6, y: 1.55, w: 6.2, h: 4.5, title: "task success, LIBERO, 10 tasks × 5 training runs", seriesName: "success" });
  await video(s, "libero_overlay", 7.1, 1.6, 5.6, 4.1, "Left: camera only. Middle: contact from motor current. Right: perfect contact.");
  takeaway(s, "0.72 → 0.91 (p = 0.004: every SVC run above every camera-only run). Equal to perfect contact on the same parts.");
  notes(s, "Second question: does it help a robot learn? First, imitation learning on the LIBERO benchmark: ten pick-and-place tasks with a Franka Panda, five training runs each. "
    + "With the camera image only, the policy succeeds 0.719 of the time. Drawing SVC's contact estimate into the image raises that to 0.914, with p = 0.004: every SVC run is above every camera-only run. "
    + "Drawing perfect contact on all robot parts gives 0.804, and on the fingers only 0.898. So SVC equals perfect contact drawn on the same parts: 0.914 against 0.898 is not a significant difference, p = 0.69. "
    + "To be precise: it matches perfect contact; it does not beat it. The video shows the three overlays side by side.");

  {
    const V = vilt();
    const vm = (c) => (V[c] && V[c].length ? r2(mean(V[c])) : null);
    const rng = (c) => (V[c] && V[c].length ? `${fmt(Math.min(...V[c]))}–${fmt(Math.max(...V[c]))}` : "-");
    s = content("RESULTS · IMITATION LEARNING", "The gain holds on a second, different policy network", "7 Results");
    bars(s, [`BC-Transformer (5 runs)`, `ViLT (${V.svc_point.length} runs)`], [["camera only", [0.719, vm("plain")]], ["+ SVC (ours)", [0.914, vm("svc_point")]],
      ["+ perfect contact, all parts", [0.804, vm("oracle")]]],
    { x: 0.6, y: 1.55, w: 7.4, h: 4.5, title: "task success, LIBERO, 10 tasks", chartColors: [GRAY.g2, HEX.dk1, GRAY.g3] });
    text(s, rich([
      ["ViLT, per run", { bold: true, fontSize: 16 }],
      [`camera only ${rng("plain")}  ·  SVC ${rng("svc_point")}  ·  perfect ${rng("oracle")}${V.oracle.length < 3 ? ` (${V.oracle.length} runs finished)` : ""}`, { fontSize: 13, color: C.text2 }], [" ", { fontSize: 8 }],
      ["SVC helps both networks", { bold: true, fontSize: 16 }],
      [`about +0.2 on each (ViLT: ${fmt(vm("plain"))} → ${fmt(vm("svc_point"))})`, { fontSize: 13, color: C.text2 }], [" ", { fontSize: 8 }],
      ["Not yet settled on ViLT", { bold: true, fontSize: 16 }],
      ["one camera-only run scored high, so 3 runs do not give a significant test; perfect contact is ahead here", { fontSize: 13, color: C.text2 }],
    ]), { x: 8.4, y: 1.7, w: 4.3, h: 4.4 });
    takeaway(s, "The benefit is not tied to one network, but on ViLT perfect contact is still ahead of SVC.");
    notes(s, "Is the benefit tied to one network? I trained a second, quite different imitation network, ViLT, on the same data and conditions. "
      + `On ViLT, camera only averages ${fmt(vm("plain"))}, SVC ${fmt(vm("svc_point"))}, and perfect contact ${fmt(vm("oracle"))}. So SVC helps both networks by about 0.2. `
      + `Two honest caveats. One camera-only ViLT run scored unusually high, ${fmt(V.plain.length ? Math.max(...V.plain) : null)}, so with three runs the difference is not yet significant. `
      + `And on ViLT, unlike the first network, perfect contact stays ahead of SVC. ${V.oracle.length < 3 ? "One perfect-contact run is still training, so that bar is the mean of the finished runs." : ""}`);
  }

  {
    const obs = [["blind", "no force"], ["current", "raw current"], ["cat", "Current as Touch"], ["oracle", "perfect F/T + touch"],
      ["svc", "SVC (ours)"], ["oracle_plus", "true force + mass"]];
    const placed = obs.map(([o]) => r2(avg(evalv2(o).map((e) => e.placed))));
    const tray = obs.map(([o]) => r2(trayAcc(evalv2(o))));
    s = content("RESULTS · REINFORCEMENT LEARNING", "Weight sorting: SVC is the only realistic input that learns it", "7 Results");
    bars(s, obs.map((x) => x[1]), [["placed on the right tray", placed], ["right tray, when put down", tray]],
      { x: 0.6, y: 1.55, w: 7.2, h: 4.5, title: "ViperX, 5 training runs × 150 test episodes", dataLabelFontSize: 10, chartColors: [HEX.dk1, GRAY.g2] });
    await video(s, "ws_vx300s_svc_placed_force", 8.0, 1.6, 4.7, 3.2, "What the SVC policy feels: estimated force (solid) vs the true force (dashed)");
    takeaway(s, "Every SVC run beats every run of every other input (p = 0.004). SVC ties the ceiling given the true force and mass.");
    notes(s, "Next, reinforcement learning, on weight sorting with the ViperX: 5 training runs, 150 test episodes each. "
      + "Black bars: the share of all episodes where the object ended on the right tray. Grey bars: of the objects put down, how many were on the right tray. "
      + `SVC reaches ${fmt(placed[4])} placed and ${fmt(tray[4])} right tray. No force, raw current and Current as Touch stay around 0.1 placed and near a coin flip on the tray. `
      + `The perfect force-and-touch sensor gets ${fmt(placed[3])} and ${fmt(tray[3])}: for reinforcement learning, raw force readings are harder to learn from than SVC's estimate of the held mass. `
      + "Every SVC run beats every run of every other input, p = 0.004, and SVC ties the ceiling that is handed the true force and mass. "
      + "The caveat: this is one task on one robot, which is why the next results add a second task. The video shows what the SVC policy feels: its force estimate against the true force, dashed.");
  }

  s = content("RESULTS · AGAINST A REAL FORCE SENSOR", "With few demonstrations, SVC beats a real F/T sensor", "7 Results");
  bars(s, ["25 demos", "50 demos", "100 demos", "400 demos"], [["SVC (ours)", [0.96, 0.98, 0.95, 0.99]], ["real F/T + touch", [0.71, 0.89, 0.97, 0.99]], ["no force", [0.52, 0.46, 0.59, 0.72]]],
    { x: 0.6, y: 1.55, w: 7.4, h: 4.5, title: "imitation learning, weight sorting: right tray (3 training runs)", dataLabelFontSize: 10 });
  stat(s, 8.5, 1.75, 4.2, "0.99 vs 0.73", "SVC vs a real F/T sensor whose zero drifts by 1 N after taring", "drift stat", { size: 32 });
  stat(s, 8.5, 3.25, 4.2, "0.96 vs 0.71", "with only 25 demonstrations (p = 0.05)", "few stat", { size: 32 });
  stat(s, 8.5, 4.75, 4.2, "0.41 vs 0.42", "placed, with clean data and many demonstrations: a tie", "tie stat", { size: 32 });
  takeaway(s, "SVC wins when data is scarce or the real sensor drifts, and ties it otherwise.");
  notes(s, "How does SVC compare with a real force sensor? Imitation learning on weight sorting, against the number of demonstrations. "
    + "With only 25 demonstrations SVC picks the right tray 0.96 of the time against 0.71 for the real force-and-touch sensor, p = 0.05 with 3 runs each, the smallest possible. "
    + "With 400 demonstrations both reach 0.99. No force stays between 0.46 and 0.72. "
    + "If the real sensor's zero drifts by 1 newton after taring, as real wrist sensors do, it falls to 0.73 while SVC stays at 0.99. "
    + "With clean data and many demonstrations it is a tie, 0.41 against 0.42 placed. So SVC wins when data is scarce or the sensor drifts, and ties otherwise.");

  {
    const rows = [["blind", "no force"], ["current", "raw current"], ["cat", "Current as Touch"], ["oracle", "perfect F/T + touch"], ["svc", "SVC (ours)"]];
    const cells = rows.map(([o]) => [0, 1, 2].map((k) => pegCell(o, k)));
    const training = [];
    cells.forEach((cs, i) => cs.forEach((c, k) => { if (c.training) training.push(`${rows[i][1]} run ${k + 1}`); }));
    s = content("RESULTS · SECOND FORCE TASK", "Peg insertion: only SVC succeeds on every run", "7 Results");
    bars(s, rows.map((r) => r[1]), [0, 1, 2].map((k) => [`run ${k + 1}`, cells.map((cs) => r2(cs[k].v))]),
      { x: 0.6, y: 1.55, w: 8.2, h: 4.4, title: "ViperX, tight peg-in-hole: share of episodes with the peg inserted", chartColors: [HEX.dk1, GRAY.g1, GRAY.g3], dataLabelFontSize: 10 });
    text(s, rich([
      ["SVC", { bold: true, fontSize: 16 }], ["0.97–0.98 on all three runs", { fontSize: 13, color: C.text2 }], [" ", { fontSize: 8 }],
      ["Every other input", { bold: true, fontSize: 16 }], ["fails completely on at least one run, even the perfect sensor", { fontSize: 13, color: C.text2 }], [" ", { fontSize: 8 }],
      ["No force", { bold: true, fontSize: 16 }], ["jams the peg in about half of the episodes", { fontSize: 13, color: C.text2 }],
    ]), { x: 9.1, y: 1.7, w: 3.6, h: 3.6 });
    text(s, training.length ? `${training.length} of 15 bars show the latest training score; their final 150-episode tests are still running (${training.filter((t) => t.startsWith("SVC")).length} of them SVC).` : "All bars are final 150-episode tests.",
      { x: 9.1, y: 5.25, w: 3.6, h: 0.85, fontSize: 10.5, color: C.accent2 });
    takeaway(s, "A second task where force matters, and SVC is the only input that is reliable across training runs.");
    notes(s, "One task is weak evidence, so here is a second task where force matters: inserting a peg into a tight hole. The bars are the share of episodes where the peg goes in, one bar per training run. "
      + "SVC is at 0.97 to 0.98 on all three runs. The perfect sensor reaches 0.99 on two runs but fails completely on the third. Current as Touch and raw current each work on one run only. "
      + "Without force the policy jams the peg in about half of the episodes. "
      + "Reinforcement learning is known to vary a lot between runs; the point here is that SVC is the input that makes it reliable. "
      + (training.length ? "Some runs are still finishing their final test, as noted on the slide; their bars show the latest training score." : ""));
  }

  s = content("RESULTS · SCORECARD", "What the results show, and what they do not", "7 Results");
  {
    card(s, 0.6, 1.55, 5.95, 4.55, "shown card", "dark");
    circleIcon(s, "check", 0.85, 1.75, 0.5, "shown", false);
    text(s, "Shown", { x: 1.5, y: 1.75, w: 4, h: 0.5, fontSize: 20, bold: true, color: C.background1, valign: "middle" });
    text(s, bullets([
      "Current alone detects contact (F1 up to 0.96, ≤ 2.6 % false alarms) and weighs a held object within 17–38 g.",
      "Imitation: 0.72 → 0.91 (p = 0.004), equal to perfect contact on the same parts; helps a second network too.",
      "RL: the only input that learns weight sorting (p = 0.004) and peg insertion on every run.",
      "Beats a real F/T sensor with few demonstrations (0.96 vs 0.71) or when it drifts (0.99 vs 0.73).",
    ]), { x: 0.85, y: 2.4, w: 5.5, h: 3.6, fontSize: 16, color: C.background1 });
    card(s, 6.75, 1.55, 5.95, 4.55, "not shown card", "outline");
    circleIcon(s, "times", 7.0, 1.75, 0.5, "not shown");
    text(s, "Not shown", { x: 7.65, y: 1.75, w: 4, h: 0.5, fontSize: 20, bold: true, valign: "middle" });
    text(s, bullets([
      "Beating perfect contact: SVC matches it (0.914 vs 0.898, p = 0.69); on the second network perfect contact is ahead.",
      "Beating a real F/T sensor with plenty of clean data: a tie (0.99 vs 0.99).",
      "Many RL tasks: the RL claim rests on two tasks on one robot.",
      "Any result on real hardware.",
    ]), { x: 7.0, y: 2.4, w: 5.5, h: 3.6, fontSize: 16, color: C.text2 });
  }
  takeaway(s, "Claim: current-based contact estimation can stand in for F/T + touch sensing on force-dependent tasks.");
  notes(s, "To be clear about what these results mean, here is the scorecard. Shown: current alone detects contact and weighs held objects. "
    + "In imitation it raises success from 0.72 to 0.91, equal to perfect contact on the same parts, and it helps a second network too. "
    + "In reinforcement learning it is the only input that learns weight sorting and peg insertion on every run. And it beats a real force sensor when demonstrations are few or the sensor drifts. "
    + "Not shown: SVC does not beat perfect contact, it matches it, and on the second network perfect contact is ahead. With plenty of clean data, it ties a real force sensor. "
    + "The reinforcement-learning claim rests on two tasks on one robot. And there is no hardware result yet. "
    + "So the claim I defend is: current-based contact estimation can stand in for force and touch sensing on force-dependent tasks.");

  // =========================================================================================== 8. REALISM
  s = divider("08", "Realism: proof it actually works", "Every error a real motor makes, switched on, and pushed past real levels.", "8 Realism");
  notes(s, "Section eight: realism. With no hardware, the most important question is whether this would survive a real motor. "
    + "My answer is to simulate every error a real servo makes, and push them past real levels.");
  s = content("REALISM", "What the simulated motor gets wrong on purpose", "8 Realism");
  {
    const L = ["current rounded to 2.69 mA steps (the real register)", "5 mA noise, ×0.5–2 per episode", "torque constant off by ±10 %",
      "joint friction ×0.5–2, damping ±30 %, link mass ±10 %", "the estimator uses the nominal model: it never knows the truth"];
    const R = ["current lag and stale data-bus reads", "current offset (bias) with a slow random walk", "torque constant drifting as the motor heats",
      "encoder zero offset, friction that grows with load", "gear backlash, the servo's own PID oscillating, gearbox warm-up"];
    card(s, 0.6, 1.6, 5.9, 4.4, "always card", "outline");
    text(s, "Always on, in every result", { x: 0.9, y: 1.8, w: 5.4, h: 0.5, fontSize: 18, bold: true });
    text(s, bullets(L, { paraSpaceAfter: 10 }), { x: 0.9, y: 2.4, w: 5.4, h: 3.5, fontSize: 17, color: C.text2 });
    card(s, 6.8, 1.6, 5.9, 4.4, "stress card", "dark");
    text(s, "Stress tests, at and beyond real levels", { x: 7.1, y: 1.8, w: 5.4, h: 0.5, fontSize: 18, bold: true, color: C.background1 });
    text(s, bullets(R, { paraSpaceAfter: 10 }), { x: 7.1, y: 2.4, w: 5.4, h: 3.5, fontSize: 17, color: C.accent4 });
  }
  takeaway(s, "The policy never sees the true torque: only rounded, noisy current read through a deliberately wrong model.");
  notes(s, "On the left are errors that are always on, in every result you have seen: current rounded to the real 2.69 milliamp register steps, 5 milliamp noise whose level changes per episode, "
    + "a torque constant that is off by up to 10 percent, and friction, damping and mass all randomised. The estimator uses the nominal model, so it never knows the truth. "
    + "On the right are stress tests, switched on one at a time and then all together: lag and stale reads, a current offset that wanders, the torque constant drifting with heat, "
    + "encoder offset, friction that grows with load, gear backlash, the servo's own PID controller oscillating, and gearbox friction rising as it warms up.");

  s = content("REALISM · THE ESTIMATE", "Which motor errors hurt the contact estimate", "8 Realism");
  {
    const WC = readJSON("report/review/wave_c_summary.json");
    const dc = (k) => (WC && WC[k] && WC.vx_clean ? Math.max(0, Number((100 * (WC.vx_clean.palm.f1 - WC[k].palm.f1)).toFixed(1))) : null);
    // one error at a time, change in palm detection score (points); first five from the one-at-a-time study (fig_wave_a_ladder)
    const E = [["current lag 5 ms", 0.1], ["stale bus reads 2 %", 0.2], ["torque-constant drift 5 %", 0.0], ["encoder offset ±0.5°", 0.5],
      ["gear backlash 30 ms", dc("vx_backlash30")], ["gearbox warm-up +300 %/min", dc("vx_temp_fric3")], ["servo PID oscillation 15 mA", dc("vx_hunt15")],
      ["current offset 5 mA", 9.9], ["friction growing with load", 10.8], ["everything at once", dc("vx_stack_c")]];
    s.addChart(pres.charts.BAR, [{ name: "drop in palm detection score", labels: E.map((e) => e[0]), values: E.map((e) => e[1]) }],
      chartBase({ x: 0.6, y: 1.5, w: 8.0, h: 4.6, barDir: "bar", barGapWidthPct: 40, catAxisOrientation: "maxMin", valAxisMinVal: 0, valAxisMaxVal: 30,
        valAxisMajorUnit: 10, dataLabelFormatCode: "0.0", chartColors: E.map((e) => (e[1] >= 5 ? HEX.dk1 : GRAY.g2)),
        title: "drop in palm detection score (points out of 100), ViperX, 60 test episodes", catAxisLabelFontSize: 11 }));
    const fa = WC && WC.vx_stack_c ? (100 * WC.vx_stack_c.palm.false_alarm).toFixed(1) : "14.9";
    text(s, rich([["Harmless", { bold: true, fontSize: 18 }], ["lag, stale reads, torque-constant drift, encoder offset, backlash, warm-up", { fontSize: 14, color: C.text2 }],
      [" ", { fontSize: 10 }], ["Harmful", { bold: true, fontSize: 18 }],
      ["a constant current offset, and friction that grows with load", { fontSize: 14, color: C.text2 }],
      [" ", { fontSize: 10 }], ["Everything at once", { bold: true, fontSize: 18 }],
      [`palm detection 0.79 → ${WC && WC.vx_stack_c ? fmt(WC.vx_stack_c.palm.f1) : "0.54"}, false alarms ${fa} %: deliberately beyond a real servo`, { fontSize: 14, color: C.text2 }]]),
    { x: 8.9, y: 1.6, w: 3.8, h: 4.5 });
  }
  takeaway(s, "Timing and gear errors barely matter. A current offset is the one error that really hurts.");
  notes(s, "Here each motor error is switched on alone, and we measure how much the palm detection score drops, in points out of 100, on 60 ViperX test episodes. "
    + "Grey bars are harmless: lag, stale reads, torque-constant drift, encoder offset, gear backlash and gearbox warm-up each cost less than 2 points. "
    + "The servo's own PID oscillating costs about 5 points. Two errors are clearly harmful: a constant current offset of 5 milliamps, about 10 points, and friction that grows with load, about 11. "
    + "With everything at once, palm detection drops from 0.79 to 0.54 and false alarms rise to about 15 percent. That stack is deliberately beyond what a real servo does. "
    + "So the current offset is the error to worry about; I come back to it in the limitations.");

  {
    const conds = [["clean", "no added error"], ["backlash30", "gear backlash 30 ms"], ["hunt15", "PID oscillation 15 mA"], ["bias20", "current offset 20 mA"],
      ["stack", "all errors together"]];
    const val = (o, c) => avg((c === "clean" ? evalv2(o) : realism(o, c)).map((e) => e.placed));
    const series = [["SVC (ours)", "svc"], ["Current as Touch", "cat"], ["raw current", "current"]]
      .map(([n, o]) => [n, conds.map(([c]) => val(o, c))]).filter((x) => x[1].every((v) => v !== null));
    s = content("REALISM · TRAINED POLICIES", "Trained policies under motor errors they never saw", "8 Realism");
    if (series.length) {
      bars(s, conds.map((c) => c[1]), series.map((x) => [x[0], x[1].map((v) => r2(v))]),
        { x: 0.6, y: 1.55, w: 7.6, h: 4.5, valAxisMaxVal: 0.5, valAxisMajorUnit: 0.1, title: "RL weight sorting: placed on the right tray (5 runs × 150 episodes)", dataLabelFontSize: 10 });
    }
    const cp = (c) => fmt(pegRealism("cat", 0, c) && pegRealism("cat", 0, c).inserted);
    text(s, rich([["Imitation, all errors on", { bold: true, fontSize: 16 }],
      ["right tray: SVC 0.93–0.98, raw current 0.76, Current as Touch 0.69", { fontSize: 13, color: C.text2 }], [" ", { fontSize: 8 }],
      ["Peg insertion, Current as Touch", { bold: true, fontSize: 16 }],
      [`inserted ${cp("clean_v3")} with no error → ${cp("stack")} with all errors on`, { fontSize: 13, color: C.text2 }], [" ", { fontSize: 8 }],
      ["Weak spot", { bold: true, fontSize: 16 }],
      ["a 20 mA current offset costs SVC about a quarter of its RL successes, yet it stays well ahead", { fontSize: 13, color: C.text2 }]]),
    { x: 8.6, y: 1.6, w: 4.1, h: 4.5 });
    takeaway(s, "Backlash and PID oscillation cost nothing. A current offset is the one error that still hurts.");
    notes(s, "Now the trained policies themselves, tested under motor errors they never saw in training. Weight sorting, 5 runs, 150 episodes each. "
      + `SVC places ${fmt(series[0] && series[0][1][0])} with no error, and the same under backlash and PID oscillation. A 20 milliamp current offset drops it to ${fmt(series[0] && series[0][1][3])}, about a quarter fewer successes; with everything on it is ${fmt(series[0] && series[0][1][4])}. `
      + "Current as Touch and raw current start around 0.1 and stay low, so SVC stays well ahead in every condition. "
      + "In imitation with all errors on, SVC still picks the right tray 0.93 to 0.98 of the time, against 0.76 for raw current and 0.69 for Current as Touch. "
      + `For peg insertion, the Current as Touch policy collapses from ${cp("clean_v3")} to ${cp("stack")} when all errors are on. The SVC peg policies are tested once their training finishes.`);
  }

  s = content("REALISM · ANOTHER ROBOT", "The same estimator on a four-fingered hand", "8 Realism");
  await video(s, "ft_ur5e_leap_water_bottle", 0.6, 1.55, 8.4, 4.75, "LEAP hand on a UR5e lifts a water bottle; contact and weight come from current only");
  stat(s, 9.4, 1.8, 3.3, "0.94–0.96", "detection score (F1) per finger", "leap stat 1");
  stat(s, 9.4, 3.2, 3.3, "40 / 40", "objects grasped and placed, grip and release from current", "leap stat 2");
  stat(s, 9.4, 4.6, 3.3, "20–70 g", "weighing error", "leap stat 3");
  notes(s, "The same estimator, with only its detection threshold changed, works on a very different robot: a four-fingered LEAP hand on a UR5e arm. "
    + "Contact detection per finger scores 0.94 to 0.96, the hand grasped and placed 40 of 40 objects with grip and release decided from current, and the weighing error is 20 to 70 grams. "
    + "One caveat: the force on each individual finger is not accurate, so I don't claim per-finger force.");

  // =========================================================================================== 9. LIMITATIONS
  s = divider("09", "Limitations", "What is not shown yet, and how each gap can be closed.", "9 Limitations");
  notes(s, "Section nine: limitations, and how each can be overcome.");
  s = content("LIMITATIONS", "What is not shown yet, and the way forward", "9 Limitations");
  table(s, ["limitation", "how to overcome it", "status"],
    [
      ["No hardware: every number is simulated", "run the same probing motions on a real ViperX, fit its motor model, compare", "next step"],
      ["A current offset is the weak spot", "learning it online gave only +0.01; next: calibrate at rest and model temperature", "partly tested"],
      ["RL learns the contact decisions on top of a base motion", "learn the whole motion end to end, starting from easy start states", "training"],
      ["The RL claim rests on two tasks on one robot", "more force tasks and robots", "future work"],
      ["Second imitation network: gain not yet significant", "more training runs", "future work"],
      ["Per-finger force on the hand is inaccurate", "calibrate each finger; avoid near-singular finger poses", "future work"],
      ["LIBERO's Panda has industrial motors, not hobby servos", "re-render LIBERO with the hobby-servo current model", "future work"],
    ], { fontSize: 14.5, colW: [4.4, 5.9, 1.8], y: 1.55, margin: [9, 8, 9, 8] });
  notes(s, "The biggest limitation: there is no hardware, every number is simulated. The way forward is to run the same probing motions on a real ViperX, fit its motor model, and compare. "
    + "Second, a current offset is the weak spot. Learning it online helped only slightly, plus 0.01, so the next idea is to calibrate at rest and add a temperature model. "
    + "Third, in reinforcement learning the policy learns the contact decisions on top of a base motion; learning the whole motion end to end, starting from easy start states, is training now. "
    + "Fourth, the RL claim rests on two tasks on one robot. Fifth, on the second imitation network the gain is not yet significant and needs more runs. "
    + "Sixth, force on each finger of the hand is inaccurate, which needs per-finger calibration. And LIBERO's Panda has industrial motors, not hobby servos, so it should be re-rendered with the hobby-servo model.");

  // =========================================================================================== REFERENCES
  pres.addSection({ title: "10 References" });
  s = pres.addSlide({ masterName: "Mono Content", sectionTitle: "10 References" });
  s.addText("REFERENCES", { placeholder: "kicker" });
  s.addText("References", { placeholder: "title" });
  curTitle = "References";
  text(s, bullets([
    "E. Todorov, T. Erez, Y. Tassa. MuJoCo: A physics engine for model-based control. IROS 2012.",
    "S. Haddadin, A. De Luca, A. Albu-Schäffer. Robot collisions: a survey on detection, isolation, and identification. IEEE T-RO 2017.",
    "L. Manuelli, R. Tedrake. Localizing external contact using proprioceptive sensors: the contact particle filter. IROS 2016.",
    "J. Liang, O. Kroemer. Contact localization for robot arms in motion without torque sensing. ICRA 2021.",
    "C. Ma, Y. Yao, Z. Wei, R. Li, D. Szafir, M. Ding. Current as Touch: proprioceptive contact feedback for compliant dexterous manipulation. 2026.",
    "B. Liu et al. LIBERO: benchmarking knowledge transfer for lifelong robot learning. NeurIPS Datasets and Benchmarks 2023.",
    "W. Kim, B. Son, I. Kim. ViLT: Vision-and-language transformer without convolution or region supervision. ICML 2021.",
    "K. Shaw, A. Agarwal, D. Pathak. LEAP Hand: low-cost, efficient, and anthropomorphic hand for robot learning. RSS 2023.",
    "T. Z. Zhao, V. Kumar, S. Levine, C. Finn. Learning fine-grained bimanual manipulation with low-cost hardware (ALOHA). RSS 2023.",
    "J. Schulman et al. Proximal policy optimization algorithms. arXiv 2017.",
    "A. Raffin et al. Stable-Baselines3: reliable reinforcement learning implementations. JMLR 2021.",
    "T. Johannink et al. Residual reinforcement learning for robot control. ICRA 2019.",
  ], { fontSize: 13 }), { x: 0.6, y: 1.55, w: 12.1, h: 5.2, color: C.text2 });
  notes(s, "These are the main references: MuJoCo for the physics; Haddadin and De Luca, Manuelli and Tedrake, and Liang and Kroemer for contact sensing without force sensors; "
    + "Current as Touch as the closest prior work; LIBERO, ViLT, LEAP Hand and ALOHA for the benchmarks, networks and hardware designs; and PPO, Stable-Baselines3 and residual reinforcement learning for the learning side.");

  // =========================================================================================== CLOSE
  pres.addSection({ title: "Close" });
  s = pres.addSlide({ masterName: "Mono Title", sectionTitle: "Close" });
  curTitle = "Thank you";
  s.addText("Thank you", { placeholder: "title" });
  s.addText("1. Motor current alone detects, locates and weighs contact.\n2. Drawn into the image, it raises imitation success from 0.72 to 0.91, matching perfect contact.\n"
    + "3. In reinforcement learning it is the only current-based input that learns weight sorting and peg insertion on every run.", { placeholder: "body" });
  await image(s, MEDIA("ws_vx300s_svc_placed_force.jpg"), 0.8, 4.5, 3.6, 2.0, "close image 1", { frame: false });
  await image(s, MEDIA("libero_overlay.jpg"), 4.8, 4.5, 3.6, 2.0, "close image 2", { frame: false });
  await image(s, MEDIA("ft_ur5e_leap_water_bottle.jpg"), 8.8, 4.5, 3.6, 2.0, "close image 3", { frame: false });
  notes(s, "To sum up in three points. One: motor current alone can detect, locate and weigh contact, with no added sensor. "
    + "Two: drawn into the camera image it raises imitation success from 0.72 to 0.91, matching perfect contact. "
    + "Three: in reinforcement learning it is the only current-based input that learns weight sorting and peg insertion on every run. "
    + "The caveat is that this is all simulation; the next step is a real ViperX. Thank you, I'm happy to take questions.");

  // =========================================================================================== 11. QUESTIONS ANSWERED (backup)
  // One slide per question asked about v6. Numbers come from README_BTP_ALL_RESULTS.md, report/defense/*.md
  // (held-out audits) and the eval JSONs; the weight-sort ones are read live.
  s = divider("Backup", "Questions, answered", "Thirteen questions about the method and the results, each with the evidence behind the answer.", "11 Questions");
  notes(s, "Backup section: answers to the questions people usually ask, one slide each.");
  const qa = (n, title, answer) => {
    const sl = content(`QUESTION ${n}`, title, "11 Questions");
    card(sl, 0.6, 1.5, 12.1, 0.62, `q${n} answer`, "dark");
    text(sl, answer, { x: 0.85, y: 1.5, w: 11.6, h: 0.62, fontSize: 15, bold: true, color: C.background1, valign: "middle", objectName: `q${n} answer text` });
    return sl;
  };
  const para = (sl, items, x, y, w, h, fsz = 13.5) => text(sl, bullets(items, { fontSize: fsz }), { x, y, w, h, color: C.text1 });

  // ---------- Q1 contact vs collision
  s = qa(1, "Does \"contact\" also include collisions and hits from outside?", "Yes. Any outside push looks the same to the motors; SVC reports WHERE it is, and the location tells a grasp from a hit.");
  flow(s, [["Something pushes the robot", "the object, an obstacle, a person", "light"], ["Same physics for all", "outside torque τ = Jᵀ F on the joints", "light"],
    ["SVC reports", "touching? which part? how hard? how sure?", "dark"], ["The task decides", "jaw on object = grasp; forearm = obstruction", "outline"]], 0.6, 2.35, 2.75, 1.05, 0.37, "q1 flow", [14, 11.5]);
  table(s, ["What touches the robot", "What SVC gives (held-out tests)"], [
    ["Object between the jaws / fingers / palm", "detection score 0.62–0.96 by part; 0.98–0.995 on the jaws during firm grasps"],
    ["A sudden hit (impact)", "detected in 12 ms (median)"],
    ["A push on the forearm (obstruction)", "detected (score 0.76 press, 0.52 push), but located only within 52–66 mm"],
    ["A push on the upper arm", "not detected (score ≈ 0): only the two shoulder joints feel it"],
    ["A push that drags sideways (outside the friction cone)", "more false alarms on the palm, up to 9.3 %"],
  ], { y: 3.65, colW: [4.6, 7.5], fontSize: 13 });
  notes(s, "Question one: does contact include collisions and outside hits? Yes. The motors cannot tell why a force is there: an object in the jaws, an obstacle, or a person pushing all add an outside torque J-transpose F to the joints. "
    + "SVC never judges intent. It reports whether something touches, which part, how hard and how sure, and the location is what separates a grasp from an obstruction: a force on the jaws while closing is a grasp, a force on the forearm during a reach is a collision. "
    + "We tested this separately: impacts are detected in 12 milliseconds, forearm pushes are detected but located poorly, 52 to 66 millimetres, and the upper arm is blind because only the shoulder joints sit upstream of it. "
    + "Pushes that drag sideways break the cone assumption and raise palm false alarms to 9.3 percent. In the learning tasks the policy only uses the gripper parts.");

  // ---------- Q2 friction learning
  s = qa(2, "Friction learning: moving and standing still?", "Moving: yes, it is learned. Standing still: friction cannot be measured, so it is treated as extra uncertainty instead.");
  {
    const cols = [
      ["Moving, nothing touching", "LEARNED", "Coulomb + viscous friction per joint, fitted by recursive least squares with about 10 s of memory. This is where friction can be measured.", "dark"],
      ["Moving, something touching", "PAUSED", "Updates stop as soon as any part has P(contact) > 0.2, so the push is never learned away as friction. The last friction estimate is kept.", "light"],
      ["Standing still (|q̇| < 0.04 rad/s)", "NOT LEARNABLE", "At rest friction can be anywhere in ± its breakaway value. The estimator trusts a still joint less (a larger noise σ), and when weighing it makes a tiny wiggle so the joints keep sliding: without it the weight was off by up to 390 g.", "light"],
    ];
    cols.forEach(([h, tag, body, st], i) => {
      const x = 0.6 + i * 4.1;
      card(s, x, 2.35, 3.85, 3.3, `q2 col ${i}`, st === "dark" ? "dark" : "light");
      text(s, tag, { x: x + 0.2, y: 2.5, w: 3.45, h: 0.35, fontSize: 12, bold: true, color: st === "dark" ? C.accent4 : C.accent2 });
      text(s, h, { x: x + 0.2, y: 2.85, w: 3.45, h: 0.7, fontSize: 16, bold: true, color: st === "dark" ? C.background1 : C.text1 });
      text(s, body, { x: x + 0.2, y: 3.6, w: 3.45, h: 2.0, fontSize: 12.5, color: st === "dark" ? C.background1 : C.text1 });
    });
    text(s, "Also skipped: steps within 5 mrad of a joint limit (the end stop would be learned as friction). Not covered: friction that grows with load. It is one of the two motor errors that clearly hurt (palm score −10.8 points).",
      { x: 0.6, y: 5.85, w: 12.1, h: 0.8, fontSize: 13, color: C.text2 });
  }
  notes(s, "Question two: when friction is learned only while nothing touches, does that cover both moving and stationary? Not both, and on purpose. "
    + "While a joint moves freely, Coulomb plus viscous friction is fitted online by recursive least squares, with about ten seconds of memory, so it follows temperature and wear. "
    + "As soon as any part's chance of contact goes above 0.2 the updates pause, so a contact is not learned as friction. "
    + "When a joint stands still, friction can be anywhere between plus and minus its breakaway value, so it is physically impossible to measure. We don't try. Instead the estimator gives that joint a larger noise level, so it counts less, "
    + "and when weighing we add a tiny wiggle so the joints keep sliding; without it the weight error was up to 390 grams. Steps next to a joint limit are skipped too. "
    + "What is not covered is friction that grows with load, which is one of the two errors that clearly hurt.");

  // ---------- Q3 NN vs physics
  s = qa(3, "Why physics, not a neural network?", "We trained a fair neural network on the same data. On the arm it could not tell contact from a held load; physics could.");
  s.addChart(pres.charts.BAR, [
    { name: "Physics (ours)", labels: ["ViperX arm", "LEAP hand"], values: [0.96, 0.969] },
    { name: "Neural network, same data", labels: ["ViperX arm", "LEAP hand"], values: [0.49, 0.988] },
  ], chartBase({ x: 0.6, y: 2.3, w: 5.6, h: 4.3, barDir: "col", barGapWidthPct: 60, chartColors: [HEX.dk1, GRAY.g2], valAxisMinVal: 0, valAxisMaxVal: 1,
    valAxisMajorUnit: 0.25, showLegend: true, legendPos: "t", title: "Contact detection, held-out episodes (AUC; 0.5 = guessing)" }));
  para(s, [
    "The test: an MLP on 8 steps of (joint angle, speed, current), trained on the same 50 contact-free episodes the physics model uses. Its torque estimate was 2–4× noisier on the arm, 2–8× on the hand.",
    "Why physics wins with little data: it already knows the robot's masses and geometry, and only fits a few friction and noise numbers. The network must learn all of the arm's dynamics from 50 episodes.",
    "A held object and a contact produce similar torques; the physics model separates them, the network did not (0.49).",
    "\"Overfit\" was an earlier learned contact model: it looked better only because training and test windows came from the same episodes. With a clean split it did not beat physics.",
    "A better model can exist: physics + a learned correction is sensible on light fingers (0.988). Our rule: a learned part is switched on only when it beats physics on a clean split.",
  ], 6.5, 2.35, 6.2, 4.4, 13);
  notes(s, "Question three: is the learned model's failure just our modelling? We tested that directly with a fair baseline: a neural network on eight steps of joint angle, speed and current, trained on exactly the same fifty calibration episodes the physics model uses. "
    + "On the ViperX arm it cannot tell contact from a held load at all, AUC 0.49, which is guessing, against 0.96 for physics. On the light LEAP fingers it is slightly better, 0.988 against 0.969. "
    + "The reason is data efficiency: physics already knows the masses and geometry and fits only a handful of numbers; a network has to learn the full dynamics. "
    + "The word overfit on the dead-end slide refers to an earlier learned contact model that only looked good because train and test windows were cut from the same episodes. "
    + "So yes, a better learned model may exist with more data or as a correction on top of physics; that is future work, and the rule is that it must beat physics on a clean split first.");

  // ---------- Q4 refinements
  s = qa(4, "The extra refinements we tried, explained", "Three add-ons to protect the estimate. None changed the held-out score, so the simpler estimator was kept.");
  table(s, ["Add-on", "The worry it addresses", "What it does", "Held-out result"], [
    ["Friction gate", "A weak, undetected contact could be learned as friction and then subtracted forever", "Skips a friction update when the reading is much larger than expected",
      "Refused 19–73 updates per episode; score unchanged (≤ 0.003)"],
    ["Hold the contact points", "One weak step resets the particle filter and the location is lost", "Keeps the 300 candidate points for a few steps instead of resetting",
      "No gain; detection got slower on one jaw (184 → 233 ms)"],
    ["Learn the current offset online", "A constant current offset (5–20 mA) looks like a permanent push", "Adds an offset term to the online friction fit",
      "Small: +0.02 jaw score under offset; palm false alarms 12.3 → 7.4 % with every error on"],
  ], { y: 2.35, colW: [2.2, 3.5, 3.3, 3.1], fontSize: 13, margin: [7, 6, 7, 6] });
  text(s, "Why the friction gate does nothing: a contact too weak to be detected is also too weak to move a friction estimate with 10 s of memory, and a strong one is detected within a few steps, which stops friction learning anyway.",
    { x: 0.6, y: 5.75, w: 12.1, h: 0.9, fontSize: 13, color: C.text2 });
  notes(s, "Question four: what were the extra refinements? Three add-ons, each guarding against a specific failure. "
    + "The friction gate skips a friction update when the reading is far larger than expected, in case a weak contact is being learned as friction. It refused up to 73 updates per episode, but the score did not change: a contact that weak cannot move a friction estimate with ten seconds of memory, and a strong one is detected and stops friction learning anyway. "
    + "Holding the contact points keeps the particle filter's candidates for a few steps instead of resetting after one weak reading. It did not help and slowed detection on one jaw from 184 to 233 milliseconds, because the held points sit at the old contact. "
    + "Learning the current offset online helped a little under offsets, plus 0.02, and cut palm false alarms with every error on from 12 to 7 percent. Small gains for extra complexity, so we kept the simpler estimator and list the offset as the open weak spot.");

  // ---------- Q5 probing poses
  s = qa(5, "What are \"special probing poses\"?", "Moving the arm into poses chosen to make the contact easier to locate. It helped only 0–16 % over random poses, so we dropped it.");
  para(s, [
    "Locating a contact means asking: which point on the surface, pushed this way, would produce these joint torques?",
    "In some arm poses, different points produce almost the same torques, so they cannot be told apart. In others they differ clearly.",
    "Theory gives the best location accuracy any method could reach in a pose (the Cramér–Rao bound).",
    "Idea: while touching, move the arm to the poses where that bound is smallest (\"active probing\").",
    "Result: chosen poses were only 0–16 % better than random ones. Ordinary motion during contact already gives most of the gain, so the extra motion was not worth it.",
  ], 0.6, 2.35, 6.1, 4.4, 13.5);
  s.addChart(pres.charts.BAR, [
    { name: "Arm still", labels: ["ViperX jaws", "LEAP thumb"], values: [34, 31] },
    { name: "Arm moving during contact", labels: ["ViperX jaws", "LEAP thumb"], values: [25, 17] },
  ], chartBase({ x: 7.0, y: 2.3, w: 5.7, h: 4.3, barDir: "col", barGapWidthPct: 60, chartColors: [GRAY.g2, HEX.dk1], valAxisMinVal: 0, valAxisMaxVal: 40,
    valAxisMajorUnit: 10, showLegend: true, legendPos: "t", dataLabelFormatCode: "0", title: "Best possible location error (mm, lower is better)" }));
  notes(s, "Question five: what are probing poses? To locate a contact, the estimator asks which surface point, pushed in which direction, explains the measured joint torques. "
    + "In some arm poses, two different points produce almost identical torques, so no method can tell them apart; in other poses they differ clearly. "
    + "The Cramér–Rao bound computes, for each pose, the best location accuracy that is physically possible. The idea was to actively move the arm to the poses with the smallest bound, like moving your finger to feel where something is. "
    + "Simply moving during contact already helps a lot: the bound drops from 34 to 25 millimetres on the ViperX jaws and from 31 to 17 on the LEAP thumb. But choosing the poses cleverly was only 0 to 16 percent better than random poses, so we dropped it.");

  // ---------- Q6 uncertainty cloud
  s = qa(6, "What does \"drawing the full uncertainty cloud\" mean?", "Two ways to draw the contact into the camera image: a small dot at the best guess, or a blob as big as our uncertainty. The dot works better.");
  {
    card(s, 0.6, 2.35, 3.0, 1.95, "q6 dot", "light");
    s.addShape(pres.shapes.OVAL, { x: 1.95, y: 2.75, w: 0.3, h: 0.3, fill: { color: HEX.dk1 }, line: { color: HEX.dk1, width: 0 }, objectName: "q6 dot mark" });
    arrowR(s, 2.25, 2.9, 2.95, "q6 dot arrow");
    text(s, "Single marker (used)", { x: 0.75, y: 3.2, w: 2.7, h: 0.35, fontSize: 14, bold: true, align: "center" });
    text(s, "fixed-size dot at the most likely point, fainter when unsure, plus a force arrow", { x: 0.75, y: 3.55, w: 2.7, h: 0.7, fontSize: 11.5, color: C.text2, align: "center" });
    card(s, 3.8, 2.35, 3.0, 1.95, "q6 cloud", "light");
    s.addShape(pres.shapes.OVAL, { x: 4.75, y: 2.5, w: 1.1, h: 0.65, fill: { color: GRAY.g2, transparency: 40 }, line: { color: GRAY.g1, width: 0.5 }, objectName: "q6 cloud mark" });
    text(s, "Uncertainty cloud", { x: 3.95, y: 3.2, w: 2.7, h: 0.35, fontSize: 14, bold: true, align: "center" });
    text(s, "a blob whose size and shape show where the contact could be (particle spread + physical limit)", { x: 3.95, y: 3.55, w: 2.7, h: 0.7, fontSize: 11.5, color: C.text2, align: "center" });
    para(s, [
      "The cloud is large and changes size every frame, so it covers the gripper and the object the policy needs to see.",
      "Our uncertainty is also over-confident (a 90 % region holds the truth 70–80 % of the time), so its size is noisy information.",
      "A stable, small dot is easier for the network to use.",
    ], 0.6, 4.55, 6.2, 2.2, 13);
    solo(s, ["Camera only", "Uncertainty cloud", "Single marker"], [0.719, 0.819, 0.914], [GRAY.g3, GRAY.g2, HEX.dk1],
      { x: 7.1, y: 2.3, w: 5.6, h: 4.3, title: "Imitation success, LIBERO, 5 runs each" });
  }
  notes(s, "Question six: what is the uncertainty cloud? The contact estimate is drawn into the camera image so an ordinary image-based policy can see it. We tried two drawings. "
    + "The one we use is a small fixed-size dot at the most likely contact point, fainter when the estimator is unsure, plus an arrow for the force. "
    + "The alternative drew the full uncertainty: a blob whose size and shape show everywhere the contact could be. "
    + "It scored 0.819 against 0.914 for the dot. The blob is big and changes size every frame, so it hides the gripper and object, and our uncertainty is somewhat over-confident, so its size is noisy information.");

  // ---------- Q7 RL from zero
  s = qa(7, "What does \"RL steering every joint from zero\" mean?", "The policy had to discover the whole motion (reach, grasp, lift, carry, place) by trial and error. It never did, with any input.");
  {
    text(s, "TRIED: LEARN THE WHOLE MOTION", { x: 0.6, y: 2.35, w: 6, h: 0.3, fontSize: 11, bold: true, color: C.accent2 });
    flow(s, [["Policy", "every 40 ms", "outline"], ["Gripper motion + grip", "x, y, z speed, open/close", "light"], ["Robot", "", "outline"]], 0.6, 2.75, 1.75, 0.95, 0.35, "q7 free", [13, 10.5]);
    text(s, "No input learned it: 0 of 15 runs (5 inputs × 3 runs). Longer training (30 M steps) and starting most episodes near the object: still 0 objects placed for every input, including the perfect sensor.",
      { x: 0.6, y: 3.85, w: 6.0, h: 1.0, fontSize: 13 });
    text(s, "FINAL: RESIDUAL RL", { x: 6.9, y: 2.35, w: 6, h: 0.3, fontSize: 11, bold: true, color: C.accent2 });
    box(s, 6.9, 2.75, 2.2, 0.95, "Base motion", "a planned reach-lift-carry path", "light", "q7 base", [13, 10.5]);
    box(s, 6.9, 3.9, 2.2, 0.95, "RL policy", "uses touch", "dark", "q7 pol", [13, 10.5]);
    box(s, 10.4, 3.3, 2.3, 0.95, "Robot", "", "outline", "q7 robot", [13, 10.5]);
    s.addShape(pres.shapes.OVAL, { x: 9.45, y: 3.55, w: 0.45, h: 0.45, fill: { color: HEX.lt1 }, line: { color: HEX.dk1, width: 1.25 }, objectName: "q7 sum" });
    text(s, "+", { x: 9.45, y: 3.55, w: 0.45, h: 0.45, fontSize: 18, bold: true, align: "center", valign: "middle" });
    arrowR(s, 9.1, 3.22, 9.5, "q7 a1"); arrowR(s, 9.1, 4.37, 9.5, "q7 a2"); arrowR(s, 9.9, 3.77, 10.4, "q7 a3");
    text(s, "The policy decides what touch matters for: grip strength and rate, when to release, which tray, path offsets up to ±7 cm and speed along the path.",
      { x: 6.9, y: 5.0, w: 5.8, h: 0.9, fontSize: 13 });
    takeaway(s, "The hard part without a base motion is exploration, not sensing: even a perfect sensor learns nothing. Listed as a limitation.", 6.05);
  }
  notes(s, "Question seven: what does steering from zero mean? In that version the policy outputs the gripper's motion and grip every 40 milliseconds and must find the whole task, reach, grasp, lift, carry and place, by trial and error from a reward. "
    + "No input learned it, 0 of 15 runs. We also tried much longer training, 30 million steps, and starting most episodes close to the object; still zero objects placed for every input, including the perfect sensor. "
    + "Since even perfect force fails, the problem is exploration, not sensing. So, following standard residual reinforcement learning, a base motion carries the arm along a planned path and the policy adds corrections and makes the decisions that depend on touch: grip, release, which tray, and path offsets. "
    + "Learning the whole motion end to end is listed as a limitation.");

  // ---------- Q8 tasks too hard
  s = qa(8, "\"Force tasks too hard for RL\": what does that mean?", "On some tasks no input learned anything, not even a perfect sensor. Those tasks cannot compare sensors, so they are not used as evidence.");
  para(s, [
    "Weight sorting with the four-fingered LEAP hand: 0 objects placed for every input, on two different arms. 16 finger joints make the search much harder than a two-jaw gripper.",
    "Wiping: press a plate of unknown height and tilt with 5–15 N while sweeping 18 cm. Reinforcement learning did not learn it. On the UR5e arm, its stiff position control reaches 37 N within 1 mm, so it needs a different (compliant) controller first.",
    "Is force useful there at all? Yes: a hand-written rule using SVC wipes 50 % of the plate against 2 % without force, and sorts weights perfectly (1.00 vs 0.62).",
    "So the failure is in learning, not in sensing.",
  ], 0.6, 2.35, 6.3, 4.4, 13.5);
  solo(s, ["No force", "SVC", "Perfect sensor"], [0.02, 0.50, 0.98], [GRAY.g3, HEX.dk1, GRAY.g2],
    { x: 7.2, y: 2.3, w: 5.5, h: 4.3, title: "Wiping with a hand-written rule: share of plate wiped" });
  notes(s, "Question eight: what does too hard for RL mean? It means no input learned the task, including the perfect sensor. "
    + "Weight sorting with the four-fingered hand gave zero placements for every input on two arms; the hand has sixteen finger joints, which makes exploration much harder. "
    + "Wiping needs a steady 5 to 15 newtons on a plate of unknown height; reinforcement learning did not learn it, and on the UR5e the stiff position servos jump to 37 newtons within a millimetre, so it needs compliant control first. "
    + "Force is clearly useful on these tasks: a hand-written rule using SVC wipes half the plate against 2 percent without force. But if even a perfect sensor gets zero with learning, the task cannot tell sensors apart, so we do not use it as evidence.");

  // ---------- Q9 page 22 figure
  s = qa(9, "Reading the \"inside the estimator\" figure", "One 13-second episode with three contacts. Raw current hides them; the estimate finds all three, with some flicker on the light jaw contacts.");
  await image(s, P("figures", "fig_process_vx300s.png"), 0.6, 2.25, 5.5, 4.65, "q9 process figure", { frame: false });
  table(s, ["Panel", "What it shows", "What to notice"], [
    ["a", "Current of 4 motors (input)", "Big swings (elbow ±10 A) come from moving the arm, not from contact. Contacts are invisible here."],
    ["b", "Outside torque: estimate (thin) vs truth (thick, simulator)", "2–3 s: jaw contact on the finger joint. 6–7.7 s: a palm press on shoulder, elbow and wrist. The estimate follows the truth."],
    ["c", "Chance of contact per part; shading = true contact", "Palm press: clean on/off. Jaws at 2–3 s: found, released slightly early. 10.3–11.6 s: a light jaw contact flickers; this is why jaw scores are lower."],
    ["d", "Distance from estimated to true point", "About 20–25 mm while detected; spikes at onset, when the filter has just started."],
  ], { x: 6.3, y: 2.3, w: 6.4, colW: [0.6, 2.2, 3.6], fontSize: 11.5, margin: [5, 5, 5, 5] });
  notes(s, "Question nine: how to read the estimator figure. It is one ViperX episode, 13 seconds, with three contacts. "
    + "Panel a is the input: the current of four motors. The big swings, the elbow going to minus 10 amps, are just the arm moving. You cannot see the contacts here, which is the whole problem. "
    + "Panel b is the outside torque on each joint: thin lines are our estimate, thick faint lines the simulator's truth, which the estimator never sees. At 2 to 3 seconds the jaw touches, and the finger joint shows it; at 6 to 7.7 seconds the palm is pressed and the shoulder, elbow and wrist all feel it. The estimate tracks the truth. "
    + "Panel c is the chance of contact per part, with the true contact shaded. The palm press is clean. The first jaw contact is found and released slightly early. The last one, a light jaw contact, flickers on and off, which is exactly why the jaw detection scores are the lowest. "
    + "Panel d is the location error while detected: about 20 to 25 millimetres, with spikes right at onset.");

  // ---------- Q10 F1
  s = qa(10, "Why is F1 low on the ViperX jaws and Panda hand?", "A part is easy when many motors feel a touch on it. Firm contacts are always detected; light ones on poorly sensed parts are missed.");
  table(s, ["Part", "Score", "Why"], [
    ["LEAP fingers", "0.94–0.96", "4 light, low-noise motors behind every fingertip"],
    ["Panda fingers", "0.91–0.94", "7 arm joints feel them; finger contacts are firm"],
    ["ViperX palm", "0.76", "whole arm feels it, but arm motors are noisy"],
    ["ViperX jaws", "0.62–0.69", "one motor drives both jaws (one equation, two contacts); light presses under 2 N sit below the noise. Firm grasps: 0.98–0.995"],
    ["Panda hand body", "0.35", "touched in few frames and lightly: 28 % of those are caught. When it says \"contact\" it is right; it misses weak ones"],
  ], { x: 0.6, y: 2.3, w: 7.3, colW: [1.6, 1.1, 4.6], fontSize: 12, margin: [5, 5, 5, 5] });
  text(s, "F1 per 4 ms step = balance of \"found the contact\" and \"no false alarm\". False alarms ≤ 2.6 % on every part. The physical best-case bound ranks the parts in the same order, so the low scores are a sensing limit, not a bug.",
    { x: 0.6, y: 5.05, w: 7.3, h: 1.1, fontSize: 12.5, color: C.text2 });
  text(s, "WHY NO SIDE-BY-SIDE WITH OTHER METHODS?", { x: 8.2, y: 2.3, w: 4.5, h: 0.3, fontSize: 11, bold: true, color: C.accent2 });
  para(s, [
    "Published estimators need joint torque sensors (contact particle filter) or report on other robots and contacts; their numbers are not comparable to a hobby-servo gripper.",
    "Current as Touch gives no contact estimate at all; it feeds raw current to a policy. We compare with it on the tasks instead.",
    "Same-robot baseline we did run: a neural network on current, AUC 0.49 vs ours 0.96 (question 3).",
    "Honest gap: a re-implementation of a published estimator on our robots is future work.",
  ], 8.2, 2.7, 4.5, 4.1, 12.5);
  notes(s, "Question ten: why is F1 high on fingers but low on the ViperX jaws and Panda hand body? F1 is computed every 4 milliseconds and balances finding the contact against false alarms. "
    + "A part is easy when many motors sit behind it and feel the push. The LEAP fingertips have four light, quiet motors each. The ViperX jaws are driven by one motor for both jaws, and the arm motors are noisy, so light presses under 2 newtons sit below the noise. "
    + "It does detect contact there: during firm grasps the jaw score is 0.98 to 0.995. The Panda hand body is touched rarely and lightly in the demonstrations; when the estimator says contact it is right, but it catches only 28 percent of those weak touches. "
    + "The theoretical bound ranks the parts in the same order, so this is a sensing limit. On comparison: published estimators need torque sensors or use other robots, so their numbers aren't comparable, and Current as Touch gives no contact estimate at all; we compare with it on the tasks. The one same-robot baseline is the neural network, 0.49 against 0.96. Re-implementing a published estimator on our robots is future work.");

  // ---------- Q11 LIBERO too good
  s = qa(11, "SVC 0.91 vs perfect 0.80: too good to be true?", "No: SVC does not beat perfect contact. Drawn the same way, perfect contact scores 0.90, a tie. The 0.80 version drew more clutter.");
  solo(s, ["Camera only", "Perfect, all parts", "Perfect, fingers only", "SVC"], [0.719, 0.804, 0.898, 0.914], [GRAY.g3, GRAY.g2, GRAY.g1, HEX.dk1],
    { x: 0.6, y: 2.3, w: 5.6, h: 4.4, title: "LIBERO imitation success, 5 runs each" });
  para(s, [
    "Why \"perfect, all parts\" is lower: it also drew the Panda hand body in 22 % of frames (SVC: 6 %), covered 3.1 % of the image (SVC: 0.85 %), and its arrows used the raw simulator force, which spikes. More clutter over the gripper; runs varied ±0.09 (SVC ±0.03).",
    "Same drawing, fingers only: 0.898 vs 0.914, no real difference (p = 0.69).",
    "Not overfitting: every run is tested by running the robot in the simulator from LIBERO's 200 fixed test starts, not on training data. Estimator settings were tuned on separate demonstrations.",
    "The policy learned contact, not our estimator's quirks: trained on SVC and shown perfect contact at test time, it scores 0.911 (no loss). Removing the overlay drops it by 0.52–0.59.",
    "On the second network (ViLT) perfect contact is ahead of SVC, so we only claim a match.",
  ], 6.5, 2.35, 6.2, 4.5, 12.5);
  notes(s, "Question eleven: is 0.91 against 0.80 too good to be true? It would be, if we claimed SVC beats a perfect sensor. We don't. "
    + "The 0.80 perfect-contact overlay was not drawn the same way: it also marked the Panda hand body in 22 percent of frames, against 6 percent for SVC, covered almost four times as many pixels, and used the raw simulator force for the arrows, which spikes. "
    + "When perfect contact is drawn on the fingers only, the way SVC effectively draws it, it scores 0.898, a tie with 0.914. "
    + "On overfitting: success is measured by running each trained policy in the simulator from LIBERO's 200 fixed test starts, not on the training demonstrations, and the estimator was tuned on separate demonstrations. "
    + "And a policy trained with SVC still scores 0.911 when shown perfect contact instead, so it learned the contact, not quirks of our estimator. On the second network perfect contact stays ahead, which is why the claim is a match, not a win.");

  // ---------- Q12 BC-T and ViLT
  s = qa(12, "What are BC-Transformer and ViLT, and how are they trained?", "Two standard LIBERO imitation networks. Both copy human demonstrations; they differ in how they combine image and instruction.");
  {
    text(s, "BC-TRANSFORMER (main network)", { x: 0.6, y: 2.35, w: 6, h: 0.3, fontSize: 11, bold: true, color: C.accent2 });
    flow(s, [["2 camera images", "with our overlay", "light"], ["CNN encoder", "per image", "light"], ["+ instruction, joints", "one token each", "light"], ["Transformer", "over recent steps", "dark"], ["Action", "mixture of Gaussians", "outline"]],
      0.6, 2.7, 2.1, 0.95, 0.4, "q12 bct", [12.5, 10.5]);
    text(s, "VILT (second network)", { x: 0.6, y: 3.9, w: 6, h: 0.3, fontSize: 11, bold: true, color: C.accent2 });
    flow(s, [["2 camera images", "with our overlay", "light"], ["Image patches + words", "into ONE transformer", "light"], ["+ joints", "per step", "light"], ["Transformer", "over recent steps", "dark"], ["Action", "mixture of Gaussians", "outline"]],
      0.6, 4.25, 2.1, 0.95, 0.4, "q12 vilt", [12.5, 10.5]);
    para(s, [
      "Training (both): behaviour cloning. Supervised learning that predicts the human's next action (gripper motion + open/close) from what the robot sees. LIBERO-Object: 10 pick-and-place tasks × 50 human demonstrations, one network for all tasks, 50 epochs, LIBERO's own unchanged trainer.",
      "Testing: 20 runs per task in the simulator from fixed start states = 200 per trained network. Each condition is trained 3–5 times.",
    ], 0.6, 5.4, 12.1, 1.4, 12.5);
  }
  notes(s, "Question twelve: what are the two networks? Both are the standard imitation-learning networks that come with the LIBERO benchmark, and we use them unchanged, so nobody can say we tuned the network for our overlay. "
    + "BC-Transformer encodes each camera image with a small convolutional network, adds tokens for the language instruction and the joint state, and a transformer looks over the last few time steps to output the next action as a mixture of Gaussians, which lets it represent demonstrations that solve a task in different ways. "
    + "ViLT is different in where the fusion happens: the image is cut into patches and the patches and words go into one transformer together, with no convolutional encoder. "
    + "Both are trained by behaviour cloning: supervised learning to predict the human demonstrator's action from what the robot sees, on 10 tasks with 50 demonstrations each, 50 epochs. Our contact overlay is simply drawn into the images, in training and at test time. "
    + "They are tested by running the robot 20 times per task from fixed start states.");

  // ---------- Q13 weight sort 0.97
  {
    const E = evalv2("svc");
    const m = (k) => avg(E.map((e) => e[k] || 0));
    const ood = [0, 1, 2].map((k) => readJSON(`${WS}/svc-residualgripperTrue_s${k}/eval_ood_mass.json`)).filter(Boolean);
    const oa = (k) => r2(avg(ood.map((d) => d[k] && d[k].tray_acc).filter((x) => x !== undefined)));
    s = qa(13, "Weight sorting: how can SVC be so close to the best possible?", `Because 0.97 measures only the tray choice, which is easy once the weight is felt. The whole task succeeds only ${fmt(m("placed"))} of the time.`);
    solo(s, ["Right tray", "Wrong tray", "Crushed", "Dropped", "Lost", "Ran out of time"],
      [m("placed"), m("wrong_bin"), m("crushed"), m("dropped"), m("lost"), m("timeout")].map(r2), [HEX.dk1, GRAY.g2, GRAY.g2, GRAY.g2, GRAY.g2, GRAY.g2],
      { x: 0.6, y: 2.3, w: 6.0, h: 3.0, valAxisMaxVal: 0.5, title: "What happens in all SVC test episodes (5 runs × 150)" });
    solo(s, ["Trained masses", "Lighter lights", "Heavier heavies", "Narrower gap"], [oa("train"), oa("light_lighter"), oa("heavy_heavier"), oa("gap_narrow")],
      [HEX.dk1, GRAY.g1, GRAY.g1, GRAY.g2], { x: 6.9, y: 2.3, w: 5.8, h: 3.0, valAxisMinVal: 0, title: "Right-tray rate on masses never seen in training (3 runs)" });
    para(s, [
      "The decision: light 50–120 g vs heavy 250–350 g, a gap of at least 130 g. SVC weighs to within about 17–38 g, so the two classes rarely overlap.",
      "The ceiling agrees: a policy handed the TRUE mass gets the same 0.97. No input can do much better on this choice.",
      "Not memorised: it holds on lighter and heavier objects never seen in training, and drops to about 0.79 when the gap is narrowed, as expected from a real weighing error.",
    ], 0.6, 5.45, 12.1, 1.4, 12.5);
    notes(s, `Question thirteen: how can weight sorting be so close to optimal? Because 0.97 measures only one decision, which tray, among objects that were put down. The whole task succeeds only ${fmt(m("placed"))} of the time; `
      + `the rest are crushed (${fmt(m("crushed"))}), dropped, lost or run out of time. That part is far from perfect. `
      + "The tray decision itself is easy once you can feel weight: light objects are 50 to 120 grams and heavy ones 250 to 350, at least 130 grams apart, and SVC weighs to within about 17 to 38 grams. "
      + "A policy given the true mass gets the same 0.97, so this is the ceiling. And it is not memorised: on lighter and heavier objects never seen in training it stays near 0.97, and when we narrow the mass gap it falls to about 0.79, exactly what a real weighing error predicts.");
  }

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  const md = ["# SVC final presentation v7: speaker notes", "", "One section per slide, in order. The same notes are in the deck's notes pane.", ""];
  NOTES.forEach(([t, n], i) => md.push(`## Slide ${i + 1}: ${t}`, "", n, ""));
  fs.writeFileSync(NOTES_OUT, md.join("\n"));
  console.log("wrote", OUT, "and", NOTES_OUT, "slides:", NOTES.length);
}

main().catch((e) => { console.error(e); process.exit(1); });

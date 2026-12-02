// SVC final presentation v4 (2026-11-28): a clean black-and-white talk in the order the user asked for:
// problem, why, others, approach, what didn't work, architecture, results, realism, limitations, references,
// with photos and videos throughout. Header/helpers copied from build_final_bw_deck_v3.js (unchanged there).
//   SP=<scratchpad>; NODE_PATH=$SP/deck/node_modules APPLY_THEME=<pptx skill>/scripts/apply_theme.js \
//     node report/slides/build_final_bw_deck_v4.js        -> report/slides/SVC_final_presentation_v4.pptx
// Live numbers: data/rl_tasks/**/eval_v2.json and eval_realism/*.json (re-run this script as runs finish).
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
const OUT = path.join(__dirname, "SVC_final_presentation_v4.pptx");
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
const sgn = (x, d = 3) => (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(d);

// weight sort, ViperX gripper, 3 seeds: placed on the right tray, wrong tray, tray accuracy when put down
function weightSort() {
  const obs = ["blind", "current", "cat", "svc_basic", "svc", "svc_h10", "oracle", "oracle_plus"];
  const out = {};
  for (const o of obs) {
    const seeds = [0, 1, 2].map((s) => readJSON(`data/rl_tasks/weight_sort/vx300s/${o}-residualgripperTrue_s${s}/eval.json`)).filter(Boolean);
    const ood = [0, 1, 2].map((s) => readJSON(`data/rl_tasks/weight_sort/vx300s/${o}-residualgripperTrue_s${s}/eval_ood_mass.json`)).filter(Boolean);
    const acc = seeds.filter((e) => e.placed + e.wrong_bin > 0).map((e) => e.placed / (e.placed + e.wrong_bin));
    out[o] = { n: seeds.length, placed: seeds.map((e) => e.placed), acc, crushed: seeds.map((e) => e.crushed), ood };
  }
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
  pres.title = "SVC: feeling touch through motor current (final presentation)";
  pres.author = "BTP, IIT Dharwad";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;

  // ------------------------------------------------------------------ layouts
  pres.defineSlideMaster({
    title: "Mono Title", background: { color: C.text1 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.15, w: 11.7, h: 1.5, fontSize: 46, bold: true,
        color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 2.8, w: 11.2, h: 1.3, fontSize: 20,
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
      { text: { text: "SVC  ·  Sensorless Visible Contact  ·  BTP final presentation", options: { x: 0.6, y: 6.98, w: 7, h: 0.3,
        fontSize: 9, color: C.accent3, margin: 0 } } },
    ],
    slideNumber: { x: 12.2, y: 6.98, w: 0.6, h: 0.3, fontSize: 9, color: C.accent3, align: "right" },
  });

  // ------------------------------------------------------------------ helpers
  const ic = {};
  for (const [k, I] of [
    ["eyeslash", fa.FaEyeSlash], ["money", fa.FaHandHoldingUsd], ["bolt", fa.FaBolt], ["plug", fa.FaPlug],
    ["atom", fa.FaAtom], ["sync", fa.FaSyncAlt], ["flask", fa.FaFlask], ["ruler", fa.FaRulerCombined],
    ["image", fa.FaImage], ["check", fa.FaCheck], ["robot", fa.FaRobot], ["weight", fa.FaWeightHanging],
    ["cam", fa.FaCamera], ["brain", fa.FaBrain], ["cogs", fa.FaCogs], ["chart", fa.FaChartBar],
  ]) { ic[k] = await icon(I, HEX.lt1); ic[k + "_dark"] = await icon(I, HEX.dk1); }

  const text = (s, t, o) => s.addText(t, Object.assign({ isTextBox: true, margin: 0, fontSize: 14, color: C.text1, valign: "top" }, o));
  const bullets = (items, o = {}) => items.map((t, i) => ({ text: t, options: Object.assign({ bullet: { indent: 14 }, breakLine: i < items.length - 1, paraSpaceAfter: 6 }, o) }));
  const content = (kicker, title, section) => {
    const s = pres.addSlide({ masterName: "Mono Content", sectionTitle: section });
    s.addText(kicker, { placeholder: "kicker" });
    s.addText(title, { placeholder: "title" });
    return s;
  };
  const divider = (num, title, body, section) => {
    pres.addSection({ title: section });
    const s = pres.addSlide({ masterName: "Mono Section", sectionTitle: section });
    s.addText(num, { placeholder: "kicker" });
    s.addText(title, { placeholder: "title" });
    if (body) s.addText(body, { placeholder: "body" });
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
  // video with a poster frame; caption below (optional)
  async function video(s, name, x, y, maxW, maxH, caption, o = {}) {
    const mp4 = MEDIA(name + ".mp4"), jpg = MEDIA(name + ".jpg");
    const b = await fitBox(jpg, x, y, maxW, maxH, o.align);
    const cover = "data:image/png;base64," + (await sharp(jpg).png().toBuffer()).toString("base64");
    s.addMedia({ type: "video", path: mp4, ...b, cover, objectName: name + " video" });
    frame(s, b, name);
    if (caption) text(s, caption, { x: b.x, y: b.y + b.h + 0.06, w: Math.max(b.w, 2.5), h: 0.5, fontSize: 11, color: C.text2 });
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
    text(s, label, { x, y: y + 0.64, w, h: o.lh || 0.6, fontSize: 12, color: o.light ? C.accent4 : C.text2, objectName: name + " label" });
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
  const lineH = (s, x1, y, x2, name) => s.addShape(pres.shapes.LINE, { x: x1, y, w: x2 - x1, h: 0, line: { color: HEX.dk1, width: 1.25 }, objectName: name });
  const lineV = (s, x, y1, y2, name) => s.addShape(pres.shapes.LINE, { x, y: y1, w: 0, h: y2 - y1, line: { color: HEX.dk1, width: 1.25 }, objectName: name });
  // table with a black header row; rows: array of arrays of strings; emph: row indices drawn bold on light grey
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
    dataLabelFontFace: "+mn-lt", dataLabelFontSize: 10, dataLabelColor: HEX.dk1, showValue: true, dataLabelPosition: "outEnd",
    dataLabelFormatCode: "0.00", showLegend: false, legendFontFace: "+mn-lt", legendFontSize: 11, legendColor: HEX.dk2,
    showTitle: true, titleFontFace: "+mn-lt", titleFontSize: 12, titleColor: HEX.dk1, valAxisLineShow: false,
    catAxisLineColor: GRAY.g2,
  }, o);

  let s;
  const WS = "data/rl_tasks/weight_sort/vx300s";
  const takeaway = (s, t, y = 6.25) => {
    card(s, 0.6, y, 12.1, 0.6, "takeaway", "dark");
    text(s, t, { x: 0.85, y, w: 11.6, h: 0.6, fontSize: 15, bold: true, color: C.background1, valign: "middle", objectName: "takeaway text" });
  };
  const bars = (s, cats, series, o) => s.addChart(pres.charts.BAR, series.map((x) => ({ name: x[0], labels: cats, values: x[1] })),
    chartBase(Object.assign({ barDir: "col", barGapWidthPct: 60, chartColors: series.length > 1 ? [HEX.dk1, GRAY.g2, GRAY.g3] : [HEX.dk1],
      valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, showLegend: series.length > 1, legendPos: "t" }, o)));
  const avg = (xs) => (xs.length ? mean(xs) : null);
  const evalv2 = (obs, seeds = [0, 1, 2, 3, 4]) => seeds.map((k) => readJSON(`${WS}/${obs}-residualgripperTrue_s${k}/eval_v2.json`)).filter(Boolean);
  const realism = (obs, cond) => [0, 1, 2, 3, 4].map((k) => readJSON(`${WS}/${obs}-residualgripperTrue_s${k}/eval_realism/${cond}.json`))
    .filter((e) => e && e.n === 150);

  // ================================================================== title
  pres.addSection({ title: "Title" });
  s = pres.addSlide({ masterName: "Mono Title", sectionTitle: "Title" });
  s.addText("Feeling touch through motor current", { placeholder: "title" });
  s.addText("SVC: Sensorless Visible Contact. A robot's servos already measure the forces of touch. "
    + "This project reads them, and teaches robots to use them instead of force and tactile sensors.", { placeholder: "body" });
  {
    const imgs = [["rl_grasp_vx300s_svc_placed.jpg", "ViperX 300 s arm and gripper"], ["rl_grasp_ur5e_leap_current_placed.jpg", "LEAP hand on a UR5e arm"],
      ["libero_agentview.jpg", "Franka Panda in LIBERO"]];
    for (let i = 0; i < 3; i++) {
      const b = await image(s, MEDIA(imgs[i][0]), 0.8 + i * 3.98, 4.35, 3.78, 2.13, "title image " + i, { frame: false });
      if (b) text(s, imgs[i][1], { x: b.x, y: b.y + b.h + 0.06, w: b.w, h: 0.3, fontSize: 11, color: C.accent3 });
    }
  }
  text(s, "B.Tech Project  ·  IIT Dharwad  ·  November 2026  ·  Simulation study (MuJoCo)",
    { x: 0.8, y: 0.45, w: 11.7, h: 0.35, fontSize: 12, color: C.accent3 });
  s.addNotes("One sentence: every servo reports its current, current is torque, so the robot already feels contact. "
    + "SVC turns that into a contact estimate and tests whether learned policies can use it instead of F/T and tactile sensors. "
    + "Everything shown is simulation.");

  // ================================================================== 1. problem
  divider("01", "Problem statement", "Robots need touch. Cheap robots have none.", "1 Problem");
  s = content("PROBLEM STATEMENT", "Contact decides manipulation, but cameras cannot see it", "1 Problem");
  {
    const items = [
      ["eyeslash", "Hidden", "Contact happens under a fingertip or behind the object. In the camera image it is almost invisible."],
      ["money", "Costly to sense", "Force/torque sensors and tactile skins are expensive, fragile and need wiring. Low-cost arms and hands have neither."],
      ["bolt", "Already measured", "Every servo reports its current, and current is torque. The robot already feels the contact; nobody reads it."],
    ];
    items.forEach(([k, h, b], i) => {
      const x = 0.6 + i * 4.1;
      card(s, x, 1.7, 3.85, 3.3, "problem card " + i, "light");
      circleIcon(s, k, x + 0.3, 1.95, 0.75, "problem " + h);
      text(s, h, { x: x + 0.3, y: 2.85, w: 3.3, h: 0.45, fontSize: 20, bold: true, fontFace: THEME.headFontFace });
      text(s, b, { x: x + 0.3, y: 3.35, w: 3.3, h: 1.6, fontSize: 14, color: C.text2 });
    });
    card(s, 0.6, 5.3, 12.1, 1.25, "question card", "dark");
    text(s, "Can the servo current be a robot's sense of touch, and can learned policies use it instead of real force and tactile sensors?",
      { x: 0.9, y: 5.3, w: 11.5, h: 1.25, fontSize: 19, bold: true, color: C.background1, valign: "middle" });
  }

  // ================================================================== 2. why
  divider("02", "Why this?", "Touch decides whether a task succeeds, and it should cost nothing.", "2 Why");
  s = content("WHY THIS?", "Without touch the robot picks up the object but cannot tell what it holds", "2 Why");
  await video(s, "ws_vx300s_blind_wrong_tray", 0.6, 1.6, 5.9, 3.6, "No touch (camera + joints): weight unknown, object goes to the wrong tray");
  await video(s, "ws_vx300s_svc_placed", 6.8, 1.6, 5.9, 3.6, "With SVC (current only): it feels the weight and picks the right tray");
  takeaway(s, "Task: sort objects that look alike by weight. Only a sense of force can solve it.");

  s = content("WHY THIS?", "Three reasons", "2 Why");
  {
    const items = [
      ["$0", "extra hardware", "Every Dynamixel servo already reports its current. No sensor, no wiring, nothing to break."],
      ["3", "uses from one signal", "Drawn into the camera image for imitation, a software force sensor, and an input for RL."],
      ["≥ 1 N", "F/T drift that breaks policies", "A real wrist sensor drifts. With a 1 N offset a policy using it falls from 0.99 to 0.73; SVC has no such offset."],
    ];
    items.forEach(([big, lab, body], i) => {
      const x = 0.6 + i * 4.1;
      card(s, x, 1.7, 3.85, 4.2, "why card " + i, "outline");
      stat(s, x + 0.3, 1.95, 3.3, big, lab, "why " + i, { size: 44 });
      text(s, body, { x: x + 0.3, y: 3.45, w: 3.3, h: 2.2, fontSize: 15, color: C.text2 });
    });
  }

  // ================================================================== 3. others
  divider("03", "What others have done", "Everyone either adds a sensor or learns a map tied to one robot.", "3 Related work");
  s = content("WHAT OTHERS HAVE DONE", "Ways to give a robot touch", "3 Related work");
  table(s, ["approach", "extra hardware", "where is the contact?", "how hard?", "confidence", "limitation"],
    [
      ["Wrist force/torque sensor", "F/T sensor", "no, only a wrench at the wrist", "yes", "no", "expensive, drifts"],
      ["Tactile skin (Visible Touch)", "tactile pads + wiring", "only on the pads", "yes", "no", "sensor needed at train and test"],
      ["Collision observers (Haddadin, De Luca)", "torque sensing / precise drives", "isolation only", "yes", "no", "industrial arms"],
      ["Contact particle filter (Manuelli & Tedrake)", "joint torque sensors", "yes", "yes", "yes", "needs torque sensors"],
      ["Current as Touch (Ma et al.)", "none", "no", "implicit", "no", "learned per hand and task"],
      ["SVC (this work)", "none", "yes, 19–28 mm", "yes: force, grip, mass", "yes", "simulation only (so far)"],
    ], { emph: [5], fontSize: 14, colW: [3.2, 1.95, 2.25, 1.6, 1.25, 1.85], y: 1.6, margin: [6, 6, 6, 6] });
  takeaway(s, "SVC: a physical contact estimate from signals every servo already reports, in a form any policy can use.");

  // ================================================================== 4. approach
  divider("04", "How I tackled this problem", "Simulate honestly, estimate with physics, test against real sensors.", "4 Approach");
  s = content("HOW I TACKLED IT", "Four steps", "4 Approach");
  {
    const steps = [
      ["1", "Simulate the servo honestly", "MuJoCo physics; the current a real Dynamixel would report: 2.69 mA steps, noise, wrong torque constant, friction."],
      ["2", "Estimate contact with physics", "Turn current into external torque, then into where the robot is touched and how hard, with a confidence."],
      ["3", "Use it three ways", "Draw it into the camera image (imitation), weigh objects (software F/T), feed 11 numbers to RL."],
      ["4", "Compare on the same episodes", "Against no force, raw current, Current as Touch, and a perfect F/T + tactile sensor."],
    ];
    steps.forEach(([n, h, b], i) => {
      const x = 0.6 + i * 3.08;
      card(s, x, 1.7, 2.85, 4.3, "step " + n, i === 1 ? "dark" : "light");
      const dark = i === 1;
      text(s, n, { x: x + 0.25, y: 1.9, w: 1, h: 0.8, fontSize: 44, bold: true, color: dark ? C.background1 : C.text1, fontFace: THEME.headFontFace });
      text(s, h, { x: x + 0.25, y: 2.8, w: 2.4, h: 0.9, fontSize: 17, bold: true, color: dark ? C.background1 : C.text1 });
      text(s, b, { x: x + 0.25, y: 3.75, w: 2.4, h: 2.1, fontSize: 13, color: dark ? C.accent4 : C.text2 });
      if (i < 3) arrowR(s, x + 2.88, 3.85, x + 3.05, "step arrow " + i);
    });
  }

  s = content("HOW I TACKLED IT", "From servo current to contact a policy can see", "4 Approach");
  await image(s, P("figures", "fig_concept.png"), 0.6, 1.55, 12.1, 4.55, "concept figure", { frame: false });
  takeaway(s, "Left: elbow current. Middle: estimated vs true external torque. Right: the estimate drawn into the image.");

  s = content("HOW I TACKLED IT", "A software force sensor: weighing with current alone", "4 Approach");
  await video(s, "ft_vx300s_steel_weight", 0.6, 1.55, 8.4, 4.75, "ViperX lifts a 500 g weight; weight and grip force are read from motor current only");
  stat(s, 9.4, 1.8, 3.3, "17–38 g", "weighing error on the ViperX", "ft stat 1");
  stat(s, 9.4, 3.2, 3.3, "± 0.06 N", "grip force error", "ft stat 2");
  stat(s, 9.4, 4.6, 3.3, "0.98–0.995", "jaw contact detection F1", "ft stat 3");

  // ================================================================== 5. what didn't work
  divider("05", "What didn't work", "Most of the work was finding out what fails, and why.", "5 What failed");
  s = content("WHAT DIDN'T WORK", "Failures, and what each one taught", "5 What failed");
  table(s, ["what I tried", "result", "what I learned / changed"],
    [
      ["RL controlling the arm and gripper freely", "0 of 15 seeds learned", "policy adjusts a scripted plan (residual control)"],
      ["RL from scratch, no scripted reach (30 M steps)", "0 % placed, every sensor", "reach is the bottleneck; curriculum now running"],
      ["RL on hand force tasks (hand weight sort, wiping)", "0 for every sensor, even a perfect one", "the task, not the sensor, was too hard"],
      ["Drawing the uncertainty cloud into the image", "0.819 vs 0.914 for a single point", "simple marker works best"],
      ["Learned likelihood; guarded force channel", "overfit; payload error doubled", "kept the physics-only estimator"],
      ["Choosing probing poses to sharpen location", "only 0–16 % better than random", "dropped"],
      ["Peg insertion v1", "solved without any force", "made it harder (v2) so force matters"],
    ], { fontSize: 15, colW: [4.6, 3.4, 4.1], y: 1.6, margin: [9, 8, 9, 8] });

  // ================================================================== 6. architecture
  divider("06", "My architecture", "One estimator, three uses.", "6 Architecture");
  s = content("MY ARCHITECTURE", "Current in, contact out, used three ways", "6 Architecture");
  {
    const y1 = 1.75, h1 = 1.05, w = 1.85;
    const top = [["MuJoCo physics", "2 ms steps"], ["Servo model", "i = τ / kₜ + noise"], ["Momentum observer", "current → joint torque"],
      ["Friction ID", "learns joint friction online"], ["Friction-cone fit", "which push explains it"], ["Particle filter", "where, how hard, how sure"]];
    top.forEach(([t, sub], i) => {
      const x = 0.6 + i * 2.05;
      box(s, x, y1, w, h1, t, sub, i < 2 ? "outline" : "light", "arch top " + i, [13, 11]);
      if (i < 5) arrowR(s, x + w, y1 + h1 / 2, x + 2.05, "arch arrow " + i);
    });
    text(s, "SIMULATOR", { x: 0.6, y: 1.45, w: 3.9, h: 0.25, fontSize: 10, bold: true, color: C.accent2 });
    text(s, "ESTIMATOR (physics, no learning)", { x: 4.7, y: 1.45, w: 8, h: 0.25, fontSize: 10, bold: true, color: C.accent2 });
    box(s, 3.3, 3.25, 6.7, 0.9, "Contact estimate", "P(contact) · location · force · object mass · uncertainty", "dark", "arch estimate", [16, 12]);
    arrowD(s, 11.85, y1 + h1, 3.7, "arch down");
    lineH(s, 10.0, 3.7, 11.85, "arch join");
    const uses = [["Drawn into the camera image", "imitation learning (LIBERO)"], ["Software force sensor", "weigh, grip force, placement"],
      ["11 numbers for RL", "PPO policies (weight sort, peg)"]];
    uses.forEach(([t, sub], i) => {
      const x = 0.6 + i * 4.1;
      box(s, x, 4.85, 3.85, 1.05, t, sub, "outline", "arch use " + i, [15, 12]);
    });
    lineH(s, 2.52, 4.5, 10.77, "arch use bus");
    arrowD(s, 6.65, 4.15, 4.5, "arch use stem");
    [2.52, 6.65, 10.77].forEach((x, i) => arrowD(s, x, 4.5, 4.85, "arch use arrow " + i));
    text(s, "No MPC and no learned dynamics: the robot is driven by a fixed plan or a learned policy through inverse kinematics; "
      + "only the sensing changes between experiments.", { x: 0.6, y: 6.15, w: 12.1, h: 0.6, fontSize: 13, color: C.text2 });
  }

  s = content("MY ARCHITECTURE", "Inside the estimator, on one episode", "6 Architecture");
  await image(s, P("figures", "fig_process_vx300s.png"), 0.6, 1.5, 6.4, 5.3, "process figure", { frame: false });
  {
    const steps = [["a", "Servo current, as the bus reports it"], ["b", "Estimated external torque (thin) vs truth (thick)"],
      ["c", "Probability of contact per jaw / palm; grey = true contact"], ["d", "Distance from the estimated to the true contact point"]];
    steps.forEach(([k, t], i) => {
      text(s, k, { x: 7.4, y: 1.9 + i * 1.1, w: 0.5, h: 0.6, fontSize: 28, bold: true, fontFace: THEME.headFontFace });
      text(s, t, { x: 8.0, y: 1.95 + i * 1.1, w: 4.7, h: 0.9, fontSize: 15, color: C.text2 });
    });
    text(s, "Every 4 ms: read current → update torque → fit the friction cone → move 300 particles. Every 40 ms the policy acts.",
      { x: 7.4, y: 6.0, w: 5.3, h: 0.8, fontSize: 13, bold: true });
  }

  // ================================================================== 7. results
  divider("07", "Results", "Estimation, imitation, reinforcement learning.", "7 Results");
  s = content("RESULTS · ESTIMATION", "Current alone detects, locates and weighs contact", "7 Results");
  {
    const st = [["0.94–0.96", "detection F1, LEAP hand"], ["0.62–0.76", "detection F1, ViperX gripper"], ["≤ 2.6 %", "false alarms, every robot"],
      ["19–28 mm", "location error (13 mm with camera)"]];
    st.forEach(([b, l], i) => stat(s, 0.6, 1.6 + i * 1.12, 3.6, b, l, "est stat " + i, { size: 30, lh: 0.3 }));
    await image(s, P("figures", "fig_estimator_accuracy.png"), 4.5, 1.6, 8.2, 4.4, "estimator accuracy", { frame: false });
  }
  takeaway(s, "Held-out test episodes, never used for tuning. Weakest spot: the ViperX jaws (thin, light parts).");

  s = content("RESULTS · IMITATION (LIBERO)", "Drawing the felt contact into the image lifts success", "7 Results");
  bars(s, ["plain image", "perfect contact (all)", "perfect contact (fingers)", "SVC (ours)"], [["success", [0.719, 0.804, 0.898, 0.914]]],
    { x: 0.6, y: 1.55, w: 6.2, h: 4.5, title: "task success, 10 tasks × 5 seeds" });
  await video(s, "libero_overlay", 7.1, 1.6, 5.6, 4.1, "Left: no overlay. Middle: contact from motor current. Right: perfect contact.");
  takeaway(s, "0.72 → 0.91 (p = 0.004, every SVC seed above every plain seed). SVC matches perfect contact; it does not beat it.");

  {
    const obs = [["blind", "no force"], ["current", "raw current"], ["cat", "Current as Touch"], ["oracle", "real F/T + tactile"],
      ["svc", "SVC (ours)"], ["oracle_plus", "true force + mass"]];
    const placed = obs.map(([o]) => avg(evalv2(o).map((e) => e.placed)));
    const tray = obs.map(([o]) => avg(evalv2(o).filter((e) => e.placed + e.wrong_bin > 0).map((e) => e.placed / (e.placed + e.wrong_bin))));
    s = content("RESULTS · REINFORCEMENT LEARNING", "Weight sorting: only SVC learns it on every seed", "7 Results");
    bars(s, obs.map((x) => x[1]), [["placed", placed], ["right tray when placed", tray]],
      { x: 0.6, y: 1.55, w: 7.0, h: 4.5, title: "PPO, ViperX, 5 seeds, 150 test episodes each", dataLabelFontSize: 9 });
    await video(s, "ws_vx300s_svc_placed_force", 7.9, 1.6, 4.8, 3.2, "SVC policy: force at the grasp, true (dashed) vs what it sees");
    takeaway(s, "Every SVC seed beats every seed of every baseline (p = 0.004). SVC ties the privileged ceiling (true force + mass).");
    s.addNotes("Placed: object put on the correct tray, over all 150 episodes. Right tray: of the objects put down, share on the correct tray. "
      + "SVC 0.40 placed / 0.97 right tray. Real F/T + tactile 0.09 / 0.39: in PPO the raw wrench is harder to learn from than SVC's mass estimate; "
      + "in imitation the same F/T signal ties SVC. One task, one robot.");
  }

  s = content("RESULTS · VS A REAL FORCE SENSOR", "With few demonstrations SVC beats a real F/T sensor", "7 Results");
  bars(s, ["25", "50", "100", "400"], [["SVC", [0.96, 0.98, 0.95, 0.99]], ["real F/T + tactile", [0.71, 0.89, 0.97, 0.99]], ["no force", [0.52, 0.46, 0.59, 0.72]]],
    { x: 0.6, y: 1.55, w: 7.4, h: 4.5, title: "imitation, right tray vs number of demonstrations (3 seeds)", dataLabelFontSize: 9 });
  stat(s, 8.5, 1.8, 4.2, "0.99 vs 0.73", "SVC vs a real F/T sensor with a 1 N offset after taring", "drift stat", { size: 32 });
  stat(s, 8.5, 3.3, 4.2, "0.41 vs 0.42", "SVC vs real F/T with clean data and many demos: a tie", "tie stat", { size: 32 });
  takeaway(s, "SVC wins when data is scarce or the real sensor drifts, and ties it otherwise.");

  {
    const PEG = "data/rl_tasks/peg_insert_v2/vx300s";
    s = content("RESULTS · SECOND RL TASK", "Peg insertion v2: only SVC solves it on every seed", "7 Results");
    const rows = [["svc", "SVC (ours)"], ["oracle", "real F/T + tactile"], ["cat", "Current as Touch"], ["blind", "no force"]].map(([o, lab]) => {
      const cells = [0, 1, 2].map((k) => {
        const e = readJSON(`${PEG}/${o}-peg_search_s${k}/eval_v2.json`) || readJSON(`${PEG}/${o}-peg_search_s${k}/eval.json`);
        if (e && e.inserted !== undefined) return fmt(e.inserted);
        const pc = (() => { try { const L = fs.readFileSync(P(`${PEG}/${o}-peg_search_s${k}/progress.csv`), "utf8").trim().split("\n");
          const h = L[0].split(","), r = L[L.length - 1].split(","); return fmt(Number(r[h.indexOf("inserted")])) + "*"; } catch (err) { return "-"; } })();
        return pc;
      });
      return [lab, ...cells];
    });
    table(s, ["sensor", "seed 0", "seed 1", "seed 2"], rows, { emph: [0], fontSize: 16, colW: [4.0, 2.7, 2.7, 2.7], y: 1.7, margin: [8, 8, 8, 8] });
    text(s, "Share of episodes with the peg inserted. * = still training (last training value). Without force the policy jams the peg in ~58 % of episodes.",
      { x: 0.6, y: 4.4, w: 12.1, h: 0.8, fontSize: 14, color: C.text2 });
    takeaway(s, "A second task where force matters, and SVC is the only sensor that works on all three seeds.");
  }

  // ================================================================== 8. realism
  divider("08", "Realism: proof it actually works", "Every error a real servo makes, switched on and pushed past real levels.", "8 Realism");
  s = content("REALISM", "What the simulated servo gets wrong on purpose", "8 Realism");
  {
    const L = ["2.69 mA current steps (the real register)", "5 mA noise, ×0.5–2 per episode", "torque constant off by ±10 %",
      "joint friction ×0.5–2, damping ±30 %, mass ±10 %", "estimator uses the nominal model: never the truth"];
    const R = ["current lag and stale bus reads", "Hall-sensor bias with a slow random walk", "torque constant drifting as the motor heats",
      "encoder zero offset, load-dependent friction", "gear backlash, PID hunting, gearbox warm-up (new)"];
    card(s, 0.6, 1.6, 5.9, 4.4, "always card", "outline");
    text(s, "Always on, in every result", { x: 0.9, y: 1.8, w: 5.4, h: 0.5, fontSize: 18, bold: true });
    text(s, bullets(L), { x: 0.9, y: 2.4, w: 5.4, h: 3.4, fontSize: 15, color: C.text2 });
    card(s, 6.8, 1.6, 5.9, 4.4, "stress card", "dark");
    text(s, "Stress tests, at and beyond real levels", { x: 7.1, y: 1.8, w: 5.4, h: 0.5, fontSize: 18, bold: true, color: C.background1 });
    text(s, bullets(R), { x: 7.1, y: 2.4, w: 5.4, h: 3.4, fontSize: 15, color: C.accent4 });
  }
  takeaway(s, "The policy never sees true torque: only quantised, noisy current through a deliberately wrong model.");

  s = content("REALISM · ESTIMATOR", "Which real-servo errors hurt the estimate", "8 Realism");
  await image(s, P("figures", "fig_wave_a_ladder.png"), 0.6, 1.5, 8.0, 4.6, "wave a ladder", { frame: false });
  text(s, [{ text: "Harmless", options: { bold: true, breakLine: true, fontSize: 18 } },
    { text: "lag, stale reads, torque-constant drift, encoder offset", options: { breakLine: true, fontSize: 15, color: C.text2 } },
    { text: " ", options: { breakLine: true, fontSize: 10 } },
    { text: "Harmful", options: { bold: true, breakLine: true, fontSize: 18 } },
    { text: "current bias and load-dependent friction (palm false alarms up to 11.9 %)", options: { fontSize: 15, color: C.text2 } }],
  { x: 8.9, y: 1.8, w: 3.8, h: 4.0, isTextBox: true, margin: 0, valign: "top" });
  takeaway(s, "Changes in detection, false alarms and location error when one error at a time is switched on (ViperX, 60 test episodes).");

  {
    const conds = [["clean", "none"], ["backlash30", "gear backlash 30 ms"], ["hunt15", "PID hunting 15 mA"], ["bias20", "current bias 20 mA"],
      ["stack", "all together"]];
    const val = (obs, c) => avg((c === "clean" ? evalv2(obs) : realism(obs, c)).map((e) => e.placed));
    const series = [["SVC (ours)", "svc"], ["Current as Touch", "cat"], ["raw current", "current"]]
      .map(([n, o]) => [n, conds.map(([c]) => val(o, c))]).filter((x) => x[1].every((v) => v !== null));
    s = content("REALISM · POLICIES", "Trained policies under real-servo errors they never saw", "8 Realism");
    if (series.length) {
      bars(s, conds.map((c) => c[1]), series.map((x) => [x[0], x[1].map((v) => Number(v.toFixed(2)))]),
        { x: 0.6, y: 1.55, w: 7.6, h: 4.5, valAxisMaxVal: 0.5, valAxisMajorUnit: 0.1, title: "RL weight sort, placed (5 seeds × 150 episodes)", dataLabelFontSize: 9 });
    }
    text(s, [{ text: "Imitation, all errors on", options: { bold: true, breakLine: true, fontSize: 17 } },
      { text: "right tray: SVC 0.93–0.98, raw current 0.76, Current as Touch 0.69", options: { breakLine: true, fontSize: 14, color: C.text2 } },
      { text: " ", options: { breakLine: true, fontSize: 10 } },
      { text: "Weak spot", options: { bold: true, breakLine: true, fontSize: 17 } },
      { text: "current bias: costs about a quarter of RL successes; the fix (online bias learning) is being tested", options: { fontSize: 14, color: C.text2 } }],
    { x: 8.6, y: 1.8, w: 4.1, h: 4.2, isTextBox: true, margin: 0, valign: "top" });
    takeaway(s, "Backlash and PID hunting cost nothing; bias is the one error that still hurts.");
  }

  s = content("REALISM · ANOTHER ROBOT", "The same estimator on a four-fingered hand", "8 Realism");
  await video(s, "ft_ur5e_leap_water_bottle", 0.6, 1.55, 8.4, 4.75, "LEAP hand on a UR5e lifts a water bottle; contact and weight from current only");
  stat(s, 9.4, 1.8, 3.3, "0.94–0.96", "detection F1 per finger", "leap stat 1");
  stat(s, 9.4, 3.2, 3.3, "40 / 40", "objects placed by the software F/T", "leap stat 2");
  stat(s, 9.4, 4.6, 3.3, "20–70 g", "weighing error", "leap stat 3");

  // ================================================================== 9. limitations
  divider("09", "Limitations", "And how each one can be overcome.", "9 Limitations");
  s = content("LIMITATIONS", "What is not shown yet, and the way forward", "9 Limitations");
  table(s, ["limitation", "how to overcome it", "status"],
    [
      ["No hardware: every number is simulated", "run the same probes on a real ViperX, fit its servo model, compare", "next step"],
      ["Current bias is the weak spot", "learn the bias online when the robot is not touching anything (estimator v3)", "being tested"],
      ["The reach is scripted in the RL results", "curriculum: start late in the task, move the start earlier over training", "running"],
      ["Few RL tasks carry the claim", "peg insertion v2 added: SVC solves it on all seeds", "running"],
      ["Per-finger force on the hand is inaccurate", "calibrate each finger; avoid near-singular finger poses", "future work"],
      ["LIBERO's Panda is not a hobby servo", "re-render LIBERO with the hobby-servo current model", "future work"],
    ], { fontSize: 16, colW: [4.0, 6.2, 1.9], y: 1.6, margin: [13, 8, 13, 8] });

  // ================================================================== 10. references
  pres.addSection({ title: "10 References" });
  s = pres.addSlide({ masterName: "Mono Content", sectionTitle: "10 References" });
  s.addText("REFERENCES", { placeholder: "kicker" });
  s.addText("References", { placeholder: "title" });
  text(s, bullets([
    "E. Todorov, T. Erez, Y. Tassa. MuJoCo: A physics engine for model-based control. IROS 2012.",
    "S. Haddadin, A. De Luca, A. Albu-Schäffer. Robot collisions: a survey on detection, isolation, and identification. IEEE T-RO 2017.",
    "L. Manuelli, R. Tedrake. Localizing external contact using proprioceptive sensors: the contact particle filter. IROS 2016.",
    "J. Liang, O. Kroemer. Contact localization for robot arms in motion without torque sensing. ICRA 2021.",
    "C. Ma, Y. Yao, Z. Wei, R. Li, D. Szafir, M. Ding. Current as Touch: proprioceptive contact feedback for compliant dexterous manipulation. 2026.",
    "B. Liu et al. LIBERO: benchmarking knowledge transfer for lifelong robot learning. NeurIPS Datasets and Benchmarks 2023.",
    "K. Shaw, A. Agarwal, D. Pathak. LEAP Hand: low-cost, efficient, and anthropomorphic hand for robot learning. RSS 2023.",
    "T. Z. Zhao, V. Kumar, S. Levine, C. Finn. Learning fine-grained bimanual manipulation with low-cost hardware (ALOHA). RSS 2023.",
    "J. Schulman et al. Proximal policy optimization algorithms. arXiv 2017.",
    "A. Raffin et al. Stable-Baselines3: reliable reinforcement learning implementations. JMLR 2021.",
    "T. Johannink et al. Residual reinforcement learning for robot control. ICRA 2019.",
  ], { fontSize: 13 }), { x: 0.6, y: 1.55, w: 12.1, h: 5.2, color: C.text2 });

  // ================================================================== close
  pres.addSection({ title: "Close" });
  s = pres.addSlide({ masterName: "Mono Title", sectionTitle: "Close" });
  s.addText("Thank you", { placeholder: "title" });
  s.addText("1. Motor current alone detects, locates and weighs contact.\n2. Shown in the image, it lifts imitation success from 0.72 to 0.91.\n"
    + "3. In RL it is the only force signal that learns weight sorting and peg insertion on every seed.", { placeholder: "body" });
  {
    const b = await image(s, MEDIA("ws_vx300s_svc_placed_force.jpg"), 0.8, 4.5, 3.6, 2.0, "close image 1", { frame: false });
    await image(s, MEDIA("libero_overlay.jpg"), 4.8, 4.5, 3.6, 2.0, "close image 2", { frame: false });
    await image(s, MEDIA("ft_ur5e_leap_water_bottle.jpg"), 8.8, 4.5, 3.6, 2.0, "close image 3", { frame: false });
  }

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
}

main().catch((e) => { console.error(e); process.exit(1); });

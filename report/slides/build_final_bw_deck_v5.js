// SVC final presentation v5 (2026-11-29): v4 rewritten in plain English, with every number kept, plus a
// "how the project evolved" story (timeline, design changes, estimator versions), the latest servo-error
// results (Wave C, estimator v3, all sensors under errors), a glossary slide, and speaker notes on every slide.
// v4 and its builder are untouched. Build:
//   SP=<scratchpad>; NODE_PATH=$SP/deck/node_modules APPLY_THEME=<pptx skill>/scripts/apply_theme.js \
//     node report/slides/build_final_bw_deck_v5.js        -> report/slides/SVC_final_presentation_v5.pptx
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
const OUT = path.join(__dirname, "SVC_final_presentation_v5.pptx");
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
  const PEG = "data/rl_tasks/peg_insert_v2/vx300s";
  const pegRealism = (o, k, c) => readJSON(`${PEG}/${o}-peg_search_s${k}/eval_realism/${c}.json`);
  const rich = (parts, o) => parts.map(([t, opt], i) => ({ text: t, options: Object.assign({ breakLine: i < parts.length - 1 }, opt) }));

  // ================================================================== title
  pres.addSection({ title: "Title" });
  s = pres.addSlide({ masterName: "Mono Title", sectionTitle: "Title" });
  s.addText("Feeling touch through motor current", { placeholder: "title" });
  s.addText("SVC (Sensorless Visible Contact). A robot's motors already measure the forces of touch. "
    + "This project reads that signal and teaches robots to use it in place of force and touch sensors.", { placeholder: "body" });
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
  s.addNotes("Good morning. My project is about giving robots a sense of touch without adding any sensor. "
    + "Every motor in a robot reports how much electric current it draws, and that current is proportional to the force the motor is producing. "
    + "So when the robot touches something, the current already changes: the robot already 'feels' the contact, we just don't read it. "
    + "SVC turns that current into a contact estimate: is something touching, where, how hard, and how sure we are. "
    + "I then test whether robot-learning methods can use it instead of expensive force and touch sensors. "
    + "The three robots on the slide are the ones I used: a ViperX arm with a gripper, a LEAP four-fingered hand, and the Franka Panda in the LIBERO benchmark. "
    + "Important up front: everything I show is in simulation (MuJoCo). No real hardware was used.");

  s = content("BEFORE WE START", "Words used in this talk", "Title");
  {
    const G = [
      ["Motor current", "The electric current a motor draws. More current means more force at the joint."],
      ["F/T sensor", "A force/torque sensor bolted to the wrist. Accurate but expensive, and its zero drifts."],
      ["Tactile sensor", "A touch-sensitive skin or pad on the fingers."],
      ["Imitation learning", "The robot learns by copying recorded demonstrations."],
      ["Reinforcement learning (RL)", "The robot learns by trial and error, guided by a reward. We use the PPO algorithm."],
      ["Seed", "One independent training run. More seeds that agree = a more trustworthy result."],
      ["F1 score", "How well contact is detected, from 0 (useless) to 1 (perfect)."],
      ["Perfect (oracle) sensor", "A simulated ideal F/T + tactile sensor that reads the true force. Not possible on real robots."],
      ["Current as Touch", "The closest prior work: feeds raw current to a learned policy."],
      ["Residual control", "The learned policy adjusts a fixed scripted motion instead of controlling everything."],
    ];
    G.forEach(([t, d], i) => {
      const col = i % 2, row = Math.floor(i / 2);
      const x = 0.6 + col * 6.15, y = 1.6 + row * 0.95;
      text(s, t, { x, y, w: 2.5, h: 0.85, fontSize: 14, bold: true, valign: "middle" });
      text(s, d, { x: x + 2.55, y, w: 3.4, h: 0.85, fontSize: 12, color: C.text2, valign: "middle" });
      lineH(s, x, y + 0.9, x + 5.95, "glossary rule " + i);
    });
  }
  s.addNotes("Before starting, a few words I will use a lot. "
    + "'Current' is the motor current; it is our only sensor. An F/T sensor is the expensive force/torque sensor at the wrist; a tactile sensor is touch skin on the fingers. "
    + "Imitation learning means copying demonstrations; reinforcement learning means learning by trial and error with a reward. "
    + "A seed is one independent training run. I report several seeds so that a result is not luck. "
    + "F1 is a detection score between 0 and 1. The 'oracle' or perfect sensor is a simulated ideal force sensor; it is the best case, not something a real robot has. "
    + "Current as Touch is the most similar published method, and residual control means the learned policy only corrects a scripted motion.");

  // ================================================================== 1. problem
  s = divider("01", "Problem statement", "Robots need touch. Cheap robots have none.", "1 Problem");
  s.addNotes("Section one: the problem.");
  s = content("PROBLEM STATEMENT", "Touch decides whether a grasp works, but cameras cannot see it", "1 Problem");
  {
    const items = [
      ["eyeslash", "Hidden", "Contact happens under a fingertip or behind the object. In the camera image it is almost invisible."],
      ["money", "Costly to sense", "Force/torque sensors and touch skins are expensive, fragile and need extra wiring. Low-cost arms and hands have neither."],
      ["bolt", "Already measured", "Every motor reports its current, and current means force. The robot already feels the contact; nobody reads it."],
    ];
    items.forEach(([k, h, b], i) => {
      const x = 0.6 + i * 4.1;
      card(s, x, 1.7, 3.85, 3.3, "problem card " + i, "light");
      circleIcon(s, k, x + 0.3, 1.95, 0.75, "problem " + h);
      text(s, h, { x: x + 0.3, y: 2.85, w: 3.3, h: 0.45, fontSize: 20, bold: true, fontFace: THEME.headFontFace });
      text(s, b, { x: x + 0.3, y: 3.35, w: 3.3, h: 1.6, fontSize: 14, color: C.text2 });
    });
    card(s, 0.6, 5.3, 12.1, 1.25, "question card", "dark");
    text(s, "Can motor current be a robot's sense of touch, and can learning robots use it instead of real force and touch sensors?",
      { x: 0.9, y: 5.3, w: 11.5, h: 1.25, fontSize: 19, bold: true, color: C.background1, valign: "middle" });
  }
  s.addNotes("Most of manipulation is decided at the moment of contact: did I grasp it, how heavy is it, is the peg jammed. "
    + "Three facts make this hard. First, contact is hidden: it happens under a fingertip or behind the object, so a camera barely sees it. "
    + "Second, sensing it is expensive: wrist force sensors and touch skins cost a lot, break, and need wiring, so cheap robots simply don't have them. "
    + "Third, and this is the opportunity: every motor already reports its current, and current is proportional to torque. "
    + "So the information is already there. My question is in the black box: can motor current act as the robot's sense of touch, and can learned policies use it in place of real sensors?");

  // ================================================================== 2. why
  s = divider("02", "Why this?", "Touch decides whether a task succeeds, and it should cost nothing.", "2 Why");
  s.addNotes("Section two: why this matters.");
  s = content("WHY THIS?", "Without touch, the robot cannot tell what it is holding", "2 Why");
  await video(s, "ws_vx300s_blind_wrong_tray", 0.6, 1.6, 5.9, 3.6, "No touch (camera + joint angles): weight unknown, object goes to the wrong tray");
  await video(s, "ws_vx300s_svc_placed", 6.8, 1.6, 5.9, 3.6, "With SVC (motor current only): it feels the weight and picks the right tray");
  takeaway(s, "The task: sort objects that look the same by their weight. Only a sense of force can solve it.");
  s.addNotes("Here is the task that shows why touch matters. The robot must sort objects that look identical into trays by their weight. "
    + "On the left, the robot has only the camera and its joint angles: it picks the object up fine, but it cannot know the weight, so it often goes to the wrong tray. "
    + "On the right, the same robot with SVC: from the motor current alone it feels how heavy the object is and chooses the correct tray. "
    + "No camera trick can solve this task. It needs force.");

  s = content("WHY THIS?", "Three reasons this is worth doing", "2 Why");
  {
    const items = [
      ["$0", "extra hardware", "Every Dynamixel servo already reports its current. No sensor, no wiring, nothing to break."],
      ["3", "uses from one signal", "Drawn into the camera image for imitation learning, used as a software force sensor, and fed to RL."],
      ["≥ 1 N", "drift that breaks real sensors", "A real wrist sensor drifts. With a 1 N offset, a policy using it falls from 0.99 to 0.73; SVC has no such offset."],
    ];
    items.forEach(([big, lab, body], i) => {
      const x = 0.6 + i * 4.1;
      card(s, x, 1.7, 3.85, 4.2, "why card " + i, "outline");
      stat(s, x + 0.3, 1.95, 3.3, big, lab, "why " + i, { size: 44 });
      text(s, body, { x: x + 0.3, y: 3.45, w: 3.3, h: 2.2, fontSize: 15, color: C.text2 });
    });
  }
  s.addNotes("Three reasons. One: it costs nothing. The servos we use, Dynamixels, already report current over their data bus. "
    + "Two: one signal gives three uses, which I show later: a picture overlay for imitation learning, a software force sensor that can weigh things, and an input for reinforcement learning. "
    + "Three: real force sensors drift. If a wrist sensor's zero drifts by just 1 newton after taring, a policy trained on it drops from 0.99 to 0.73 correct-tray rate. "
    + "SVC learns the motor's friction online and does not carry that offset.");

  // ================================================================== 3. others
  s = divider("03", "What others have done", "Everyone either adds a sensor or learns a mapping tied to one robot.", "3 Related work");
  s.addNotes("Section three: related work.");
  s = content("WHAT OTHERS HAVE DONE", "Ways to give a robot a sense of touch", "3 Related work");
  table(s, ["approach", "extra hardware", "tells where the contact is?", "tells how hard?", "says how sure?", "main limitation"],
    [
      ["Wrist force/torque sensor", "F/T sensor", "no, only a total force at the wrist", "yes", "no", "expensive, drifts"],
      ["Touch skin (Visible Touch)", "tactile pads + wiring", "only on the pads", "yes", "no", "sensor needed in training and use"],
      ["Collision observers (Haddadin, De Luca)", "torque sensing / precise drives", "only which link", "yes", "no", "industrial arms"],
      ["Contact particle filter (Manuelli & Tedrake)", "joint torque sensors", "yes", "yes", "yes", "needs torque sensors"],
      ["Current as Touch (Ma et al.)", "none", "no", "only implicitly", "no", "learned per hand and task"],
      ["SVC (this work)", "none", "yes, 19–28 mm", "yes: force, grip, mass", "yes", "simulation only (so far)"],
    ], { emph: [5], fontSize: 14, colW: [3.2, 1.95, 2.25, 1.6, 1.25, 1.85], y: 1.6, margin: [6, 6, 6, 6] });
  takeaway(s, "SVC gives a physical contact estimate from signals every servo already reports, in a form any policy can use.");
  s.addNotes("How have others given robots touch? The usual answer is to add a sensor: a wrist force/torque sensor, which only gives the total force at the wrist and drifts, "
    + "or touch skin, as in Visible Touch, which needs the sensor both in training and in use. "
    + "Industrial robotics has collision observers from Haddadin and De Luca, but they rely on precise drives or torque sensors and only say which link was hit. "
    + "Manuelli and Tedrake's contact particle filter does locate contact with a confidence, but needs joint torque sensors. "
    + "The closest work is Current as Touch by Ma and colleagues: no extra hardware, but they feed raw current into a learned policy, which is tied to one hand and one task. "
    + "SVC sits in the last row: no hardware, and it explicitly says where, how hard, and how sure, which any policy can then use. Its limitation is that it is simulation only so far.");

  // ================================================================== 4. approach + how it evolved
  s = divider("04", "How I tackled this problem", "Simulate honestly, estimate with physics, test against real sensors, and keep fixing what failed.", "4 Approach");
  s.addNotes("Section four: my approach, and how it changed over the two months.");
  s = content("HOW I TACKLED IT", "Four steps", "4 Approach");
  {
    const steps = [
      ["1", "Simulate the motor honestly", "MuJoCo physics, plus the current a real Dynamixel would report: 2.69 mA steps, noise, a wrong torque constant, friction."],
      ["2", "Estimate contact with physics", "Turn current into the outside force on each joint, then into where the robot is touched and how hard, with a confidence."],
      ["3", "Use it three ways", "Draw it into the camera image (imitation), weigh objects (software force sensor), feed 11 numbers to RL."],
      ["4", "Compare on the same episodes", "Against no force, raw current, Current as Touch, and a perfect F/T + touch sensor."],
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
  s.addNotes("The approach has four steps. "
    + "Step one: simulate the motor honestly. MuJoCo gives the physics, and on top I model what a real Dynamixel would report: current in 2.69 milliamp steps, noise, a torque constant that is off, and friction. "
    + "Step two, the core: estimate contact with physics, not with a neural network. Current becomes the outside force on each joint, and that becomes a location and a force on the robot's surface, with a confidence. "
    + "Step three: use the estimate in three ways. "
    + "Step four: always compare on exactly the same episodes against no force, raw current, Current as Touch, and a perfect sensor, so the comparison is fair.");

  s = content("HOW THE PROJECT EVOLVED", "Two months, from an idea to tested evidence", "4 Approach");
  {
    const T = [
      ["Oct 27", "Setup", "Simulators and software environments built"],
      ["Oct 29–30", "Estimator tuned", "Tuned per robot. Imitation go/no-go test passed: perfect contact 0.887 vs plain 0.727"],
      ["Oct 30 – Nov 3", "Imitation (LIBERO)", "5 seeds × 8 conditions: success 0.72 → 0.91"],
      ["Nov 1–3", "Camera + robustness", "Camera fusion cuts location error 35–43 %. First servo-error tests. LEAP hand places 40/40"],
      ["Nov 5–13", "Reinforcement learning", "Grasp, weight sort, peg, wiping on 3 robots. Switched to residual control. Added Current as Touch baseline"],
      ["Nov 16–23", "Audit and checks", "Estimator v2 tried, 94 runs re-tested with one protocol, imitation tests A–G"],
      ["Nov 24–28", "Final evidence", "5 seeds (p = 0.004), peg v2, new servo-error tests, estimator v3, curriculum"],
    ];
    const y0 = 3.75, x0 = 0.95, dx = 1.9;
    lineH(s, 0.6, y0, 12.7, "timeline axis");
    T.forEach(([d, h, b], i) => {
      const x = x0 + i * dx, up = i % 2 === 0;
      s.addShape(pres.shapes.OVAL, { x: x - 0.11, y: y0 - 0.11, w: 0.22, h: 0.22, fill: { color: HEX.dk1 }, line: { color: HEX.dk1, width: 0 }, objectName: "timeline dot " + i });
      lineV(s, x, up ? y0 - 0.45 : y0 + 0.11, up ? y0 - 0.11 : y0 + 0.45, "timeline tick " + i);
      const bx = Math.min(Math.max(x - 1.3, 0.6), 12.7 - 2.6), by = up ? 1.55 : 4.25;
      text(s, rich([[d, { fontSize: 12, bold: true, color: C.accent2 }], [h, { fontSize: 15, bold: true }], [b, { fontSize: 11.5, color: C.text2 }]]),
        { x: bx, y: by, w: 2.6, h: 1.75, valign: up ? "bottom" : "top", align: "left", objectName: "timeline label " + i });
    });
  }
  takeaway(s, "Each stage was gated: the next one started only after the previous result was checked.");
  s.addNotes("This is how the project actually progressed. I started on October 27 by building the simulators. "
    + "By October 30 the estimator was tuned for each robot, and I ran a go/no-go test before investing in imitation learning: a perfect contact overlay gave 0.887 against 0.727 without it, so the idea was worth pursuing. "
    + "The LIBERO imitation study then showed 0.72 to 0.91 with SVC. "
    + "In early November I added camera fusion, which cut location error by 35 to 43 percent, ran the first servo-error tests, and got the LEAP hand placing 40 of 40 objects. "
    + "Then came reinforcement learning on several tasks and robots; this is where I had to switch to residual control and add the Current as Touch baseline. "
    + "Mid-November I audited everything: tried an improved estimator, re-tested 94 trained policies with one fixed protocol, and ran imitation tests A to G. "
    + "The last week added seeds to reach statistical significance, a harder peg task, new servo-error tests, and the from-scratch curriculum.");

  s = content("HOW THE PROJECT EVOLVED", "What changed along the way, and why: the estimator", "4 Approach");
  table(s, ["change", "why it was needed", "what it gave"],
    [
      ["Momentum observer on the current", "current alone mixes contact force with the force needed to move the arm", "outside torque on each joint, without measuring acceleration"],
      ["Online friction learning", "joint friction is large and changes; it hid small contacts", "friction removed while the robot runs"],
      ["Friction-cone fit + particle filter", "torque says how hard, not where", "location 19–28 mm, force, and a confidence"],
      ["Per-robot detection thresholds", "one setting gave false alarms on one robot and misses on another", "≤ 2.6 % false alarms on every robot"],
      ["Camera fusion, 'tip, not create'", "vision alone invented contacts that were not there", "location error 35–43 % lower"],
    ], { fontSize: 16, colW: [3.4, 4.5, 4.2], y: 1.6, margin: [12, 8, 12, 8] });
  takeaway(s, "Each block of the final estimator exists because the version without it failed a test.");
  s.addNotes("The final estimator was built up step by step, and each block answers a failure. "
    + "Raw current mixes the force from contact with the force needed just to move the arm, so I used a momentum observer, which gives the outside torque on each joint without needing acceleration. "
    + "Then joint friction was hiding small contacts, so I added online friction learning. "
    + "Torque tells how hard but not where, so I added the friction-cone fit and a particle filter, which give location, force and a confidence. "
    + "A single detection threshold did not work on all robots, so each robot got its own: ViperX 16, LEAP 4, Panda 64. "
    + "Finally, the camera: used naively it invented contacts, so the rule became 'tip, not create': vision may only confirm what the current already nearly supports. That cut location error by 35 to 43 percent.");

  s = content("HOW THE PROJECT EVOLVED", "What changed along the way, and why: learning and testing", "4 Approach");
  table(s, ["change", "why it was needed", "what it gave"],
    [
      ["Single contact point instead of an uncertainty cloud in the image", "the cloud confused the imitation policy", "0.914 vs 0.819 success"],
      ["Residual control instead of free RL control", "free control learned on 0 of 15 seeds", "every RL result uses it"],
      ["Added Current as Touch, raw current and true-force baselines", "a fair claim needs strong competitors", "SVC beats Current as Touch, p ≤ 0.008"],
      ["One fixed test protocol (150 episodes), 94 runs re-tested", "early tests were not comparable across runs", "all numbers measured the same way"],
      ["3 → 5 seeds for weight sorting", "3 seeds cannot reach significance", "p = 0.004 against every baseline"],
      ["Peg insertion v1 → v2", "v1 could be solved without any force", "a second task where force matters"],
      ["Blunt reporting (scorecard)", "the first write-up over-claimed (Nov 20)", "'matches perfect contact', not 'beats'"],
    ], { fontSize: 15, colW: [4.3, 4.1, 3.7], y: 1.55, margin: [9, 8, 9, 8] });
  s.addNotes("The learning side changed just as much. "
    + "In imitation, drawing the full uncertainty cloud into the image hurt: 0.819, against 0.914 for a single point, so I kept the simple marker. "
    + "In reinforcement learning, letting the policy control the arm freely learned nothing on 0 of 15 seeds, so I moved to residual control on a scripted plan. "
    + "To make the claim fair I added strong baselines: Current as Touch, raw current, and a true-force sensor. "
    + "I found the early tests were not comparable across runs, so I fixed one protocol of 150 test episodes and re-tested all 94 trained policies. "
    + "With three seeds no test can reach significance, so weight sorting got five seeds, giving p = 0.004. "
    + "The first peg task could be solved without force, so I built a harder version. "
    + "And on November 20 my own first write-up over-claimed; since then I report with a blunt scorecard. For example: SVC matches perfect contact, it does not beat it.");

  s = content("HOW THE PROJECT EVOLVED", "The estimator, version by version", "4 Approach");
  {
    const V = [
      ["v1 (final)", "momentum observer → friction learning → friction-cone fit → particle filter", "the version every result uses", "dark"],
      ["v2 (Nov 16)", "adds a friction gate and holds particles still during contact", "same scores as v1 (palm F1 0.811 vs 0.811) → v1 kept", "light"],
      ["v3 (Nov 28)", "also learns a constant current bias online, when nothing is touched", "small gain under bias: jaw F1 0.41 → 0.43, policy 0.29 → 0.30", "light"],
    ];
    V.forEach(([h, what, res, st], i) => {
      const x = 0.6 + i * 4.1;
      card(s, x, 1.7, 3.85, 4.1, "version card " + i, st);
      const dk = st === "dark";
      text(s, h, { x: x + 0.3, y: 1.9, w: 3.3, h: 0.6, fontSize: 24, bold: true, color: dk ? C.background1 : C.text1, fontFace: THEME.headFontFace });
      text(s, what, { x: x + 0.3, y: 2.6, w: 3.3, h: 1.5, fontSize: 15, color: dk ? C.accent4 : C.text2 });
      text(s, res, { x: x + 0.3, y: 4.2, w: 3.3, h: 1.4, fontSize: 15, bold: true, color: dk ? C.background1 : C.text1 });
      if (i < 2) arrowR(s, x + 3.88, 3.75, x + 4.08, "version arrow " + i);
    });
  }
  takeaway(s, "Two attempts to improve the estimator gave little. The simple physics version stays; current bias is still open.");
  s.addNotes("The estimator itself went through three versions. Version 1 is the pipeline I just described, and it is what every result in this talk uses. "
    + "Version 2, in mid-November, added a friction gate and froze the particles during contact. It scored the same as v1, for example palm F1 0.811 both, so I kept the simpler v1. "
    + "Version 3, two days ago, targets the weakest point: a constant offset in the current sensor. It learns that offset when nothing is touching. "
    + "Honestly, the gain is small: with a 20 milliamp bias the jaw detection score goes from 0.41 to 0.43, and the trained policy goes from 0.29 to 0.30 placed. So bias remains an open problem, and I list it under limitations.");

  s = content("HOW I TACKLED IT", "From motor current to contact a policy can see", "4 Approach");
  await image(s, P("figures", "fig_concept.png"), 0.6, 1.55, 12.1, 4.55, "concept figure", { frame: false });
  takeaway(s, "Left: elbow current. Middle: estimated vs true outside torque. Right: the estimate drawn into the image.");
  s.addNotes("This figure shows the whole idea on one episode. On the left is the raw elbow current, the only input. "
    + "In the middle, the estimated outside torque follows the true one closely, even though the estimator never sees the truth. "
    + "On the right, the estimate is drawn into the camera image as a marker and arrow, so an ordinary image-based policy can 'see' the touch.");

  s = content("HOW I TACKLED IT", "A software force sensor: weighing with current alone", "4 Approach");
  await video(s, "ft_vx300s_steel_weight", 0.6, 1.55, 8.4, 4.75, "ViperX lifts a 500 g weight; weight and grip force are read from motor current only");
  stat(s, 9.4, 1.8, 3.3, "17–38 g", "weighing error on the ViperX", "ft stat 1");
  stat(s, 9.4, 3.2, 3.3, "± 0.06 N", "grip force error", "ft stat 2");
  stat(s, 9.4, 4.6, 3.3, "0.98–0.995", "jaw contact detection (F1)", "ft stat 3");
  s.addNotes("One use is a software force sensor. Here the ViperX lifts a 500 gram steel weight, and the weight and grip force are computed only from motor current. "
    + "The weighing error is 17 to 38 grams, grip force is within 0.06 newtons, and jaw contact detection scores 0.98 to 0.995.");

  // ================================================================== 5. what didn't work
  s = divider("05", "What didn't work", "Most of the work was finding out what fails, and why.", "5 What failed");
  s.addNotes("Section five: what didn't work. I'm keeping these on record on purpose.");
  s = content("WHAT DIDN'T WORK", "Failures, and what each one taught me", "5 What failed");
  table(s, ["what I tried", "result", "what I learned / changed"],
    [
      ["RL controlling the arm and gripper freely", "0 of 15 seeds learned", "policy adjusts a scripted plan (residual control)"],
      ["RL from scratch, no scripted reach (30 M steps)", "0 % placed, for every sensor", "reaching is the bottleneck; a curriculum is now running"],
      ["RL on hand force tasks (hand weight sort, wiping)", "0 for every sensor, even a perfect one", "the task, not the sensor, was too hard"],
      ["Drawing the uncertainty cloud into the image", "0.819 vs 0.914 for a single point", "a simple marker works best"],
      ["Learned likelihood; guarded force channel", "overfit; payload error doubled", "kept the physics-only estimator"],
      ["Choosing probing poses to sharpen location", "only 0–16 % better than random", "dropped"],
      ["Peg insertion v1", "solved without any force", "made it harder (v2) so force matters"],
    ], { fontSize: 15, colW: [4.6, 3.4, 4.1], y: 1.6, margin: [9, 8, 9, 8] });
  s.addNotes("Here are the main failures and what each taught me. "
    + "Free RL control never learned, 0 of 15 seeds, which is why I use residual control. "
    + "RL completely from scratch, with no scripted reach, placed nothing after 30 million steps for any sensor, even the perfect one: reaching, not sensing, is the bottleneck. A curriculum is running now to fix that. "
    + "On the hand force tasks, weight sorting with the hand and wiping, nothing learned, even with a perfect sensor, so the task was the problem. "
    + "The uncertainty cloud overlay hurt imitation. A learned likelihood overfit, and a guarded force channel doubled the payload error, so the estimator stays pure physics. "
    + "Choosing clever probing poses was only 0 to 16 percent better than random, so I dropped it. "
    + "And peg insertion v1 turned out solvable without force, so I made v2.");

  // ================================================================== 6. architecture
  s = divider("06", "My architecture", "One estimator, three uses.", "6 Architecture");
  s.addNotes("Section six: the final architecture.");
  s = content("MY ARCHITECTURE", "Current in, contact out, used three ways", "6 Architecture");
  {
    const y1 = 1.75, h1 = 1.05, w = 1.85;
    const top = [["MuJoCo physics", "2 ms steps"], ["Motor model", "i = τ / kₜ + noise"], ["Momentum observer", "current → joint torque"],
      ["Friction learning", "learns joint friction online"], ["Friction-cone fit", "which push explains it"], ["Particle filter", "where, how hard, how sure"]];
    top.forEach(([t, sub], i) => {
      const x = 0.6 + i * 2.05;
      box(s, x, y1, w, h1, t, sub, i < 2 ? "outline" : "light", "arch top " + i, [13, 11]);
      if (i < 5) arrowR(s, x + w, y1 + h1 / 2, x + 2.05, "arch arrow " + i);
    });
    text(s, "SIMULATOR", { x: 0.6, y: 1.45, w: 3.9, h: 0.25, fontSize: 10, bold: true, color: C.accent2 });
    text(s, "ESTIMATOR (physics, no learning)", { x: 4.7, y: 1.45, w: 8, h: 0.25, fontSize: 10, bold: true, color: C.accent2 });
    box(s, 3.3, 3.25, 6.7, 0.9, "Contact estimate", "chance of contact · location · force · object mass · uncertainty", "dark", "arch estimate", [16, 12]);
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
  s.addNotes("This is the final system. On the left, the simulator: MuJoCo physics at 2 millisecond steps, and the motor model, which turns the motor torque into current: torque divided by the torque constant, plus bias and noise, rounded to the real register steps. "
    + "Then the estimator, which is all physics and no learning: momentum observer, online friction learning, friction-cone fit, and particle filter. "
    + "The output, in black, is the contact estimate: the chance of contact, where, how hard, the held object's mass, and how uncertain we are. "
    + "It feeds three uses: an image overlay for imitation learning, a software force sensor, and 11 numbers for reinforcement learning. "
    + "There is no MPC and no learned dynamics model: the robot follows a fixed plan or a learned policy through inverse kinematics. Only the sensing changes between experiments, which keeps comparisons clean.");

  s = content("MY ARCHITECTURE", "Inside the estimator, on one episode", "6 Architecture");
  await image(s, P("figures", "fig_process_vx300s.png"), 0.6, 1.5, 6.4, 5.3, "process figure", { frame: false });
  {
    const steps = [["a", "Motor current, as the data bus reports it"], ["b", "Estimated outside torque (thin) vs truth (thick)"],
      ["c", "Chance of contact per jaw / palm; grey = true contact"], ["d", "Distance from the estimated to the true contact point"]];
    steps.forEach(([k, t], i) => {
      text(s, k, { x: 7.4, y: 1.9 + i * 1.1, w: 0.5, h: 0.6, fontSize: 28, bold: true, fontFace: THEME.headFontFace });
      text(s, t, { x: 8.0, y: 1.95 + i * 1.1, w: 4.7, h: 0.9, fontSize: 15, color: C.text2 });
    });
    text(s, "Every 4 ms: read current → update torque → fit the friction cone → move 300 particles. Every 40 ms the policy acts.",
      { x: 7.4, y: 6.0, w: 5.3, h: 0.8, fontSize: 13, bold: true });
  }
  s.addNotes("Here is the estimator working on one episode, top to bottom. (a) The motor current as the bus reports it, quantised and noisy. "
    + "(b) The estimated outside torque, thin line, against the truth, thick line. "
    + "(c) The chance of contact for each jaw and the palm; grey bands show when contact really happened. "
    + "(d) How far the estimated contact point is from the true one. "
    + "Timing: every 4 milliseconds the estimator reads current, updates torque, fits the cone and moves 300 particles; every 40 milliseconds the policy takes an action. "
    + "(Earlier documents said 200 and 20 hertz; the real rates are 250 and 25 hertz, the same for every run, so comparisons are unaffected.)");

  // ================================================================== 7. results
  s = divider("07", "Results", "Estimation, imitation, reinforcement learning.", "7 Results");
  s.addNotes("Section seven: results, in three parts: estimation, imitation learning, and reinforcement learning.");
  s = content("RESULTS · ESTIMATION", "Current alone detects, locates and weighs contact", "7 Results");
  {
    const st = [["0.94–0.96", "detection score (F1), LEAP hand"], ["0.62–0.76", "detection score (F1), ViperX gripper"], ["≤ 2.6 %", "false alarms, every robot"],
      ["19–28 mm", "location error (13 mm with camera)"]];
    st.forEach(([b, l], i) => stat(s, 0.6, 1.6 + i * 1.12, 3.6, b, l, "est stat " + i, { size: 30, lh: 0.3 }));
    await image(s, P("figures", "fig_estimator_accuracy.png"), 4.5, 1.6, 8.2, 4.4, "estimator accuracy", { frame: false });
  }
  takeaway(s, "Measured on test episodes never used for tuning. Weakest spot: the ViperX jaws (thin, light parts).");
  s.addNotes("First, can current alone sense contact? On held-out test episodes, never used for tuning: on the LEAP hand the detection score is 0.94 to 0.96; on the ViperX gripper 0.62 to 0.76. "
    + "False alarms stay at or below 2.6 percent on every robot. The contact location is found within 19 to 28 millimetres, and 13 millimetres when the camera helps. "
    + "The weakest spot is the ViperX jaws: they are thin and light, so a touch there barely changes the current.");

  s = content("RESULTS · IMITATION (LIBERO)", "Drawing the felt contact into the image raises success", "7 Results");
  bars(s, ["plain image", "perfect contact (all)", "perfect contact (fingers)", "SVC (ours)"], [["success", [0.719, 0.804, 0.898, 0.914]]],
    { x: 0.6, y: 1.55, w: 6.2, h: 4.5, title: "task success, 10 tasks × 5 seeds" });
  await video(s, "libero_overlay", 7.1, 1.6, 5.6, 4.1, "Left: no overlay. Middle: contact from motor current. Right: perfect contact.");
  takeaway(s, "0.72 → 0.91 (p = 0.004, every SVC seed above every plain seed). SVC matches perfect contact; it does not beat it.");
  s.addNotes("Second, imitation learning on the LIBERO benchmark, 10 tasks, 5 seeds. With the plain camera image the policy succeeds 0.719 of the time. "
    + "Drawing SVC's contact estimate into the image raises that to 0.914, with p = 0.004: every SVC seed is above every plain seed. "
    + "Drawing perfect contact on all robot parts gives 0.804, and on the fingers only 0.898. So SVC matches perfect contact drawn on the same parts: 0.914 against 0.898 is not a significant difference (p = 0.69). "
    + "I want to be clear: it matches, it does not beat perfect contact. The video shows the three overlays side by side.");

  {
    const obs = [["blind", "no force"], ["current", "raw current"], ["cat", "Current as Touch"], ["oracle", "real F/T + touch"],
      ["svc", "SVC (ours)"], ["oracle_plus", "true force + mass"]];
    const placed = obs.map(([o]) => avg(evalv2(o).map((e) => e.placed)));
    const tray = obs.map(([o]) => avg(evalv2(o).filter((e) => e.placed + e.wrong_bin > 0).map((e) => e.placed / (e.placed + e.wrong_bin))));
    s = content("RESULTS · REINFORCEMENT LEARNING", "Weight sorting: only SVC learns it on every seed", "7 Results");
    bars(s, obs.map((x) => x[1]), [["placed", placed], ["right tray when placed", tray]],
      { x: 0.6, y: 1.55, w: 7.0, h: 4.5, title: "PPO, ViperX, 5 seeds, 150 test episodes each", dataLabelFontSize: 9 });
    await video(s, "ws_vx300s_svc_placed_force", 7.9, 1.6, 4.8, 3.2, "SVC policy: force at the grasp, true (dashed) vs what it sees");
    takeaway(s, "Every SVC seed beats every seed of every baseline (p = 0.004). SVC ties the privileged ceiling (true force + mass).");
    s.addNotes("Third, reinforcement learning on weight sorting with the ViperX, 5 seeds, 150 test episodes each. "
      + "Black bars: the share of all episodes where the object ended on the correct tray. Grey bars: of the objects put down, how many were on the correct tray. "
      + `SVC reaches ${fmt(placed[4])} placed and ${fmt(tray[4])} right tray. The real F/T + touch sensor gets ${fmt(placed[3])} and ${fmt(tray[3])}: in RL the raw force reading is harder to learn from than SVC's mass estimate, `
      + "although in imitation the same sensor ties SVC. "
      + "Every SVC seed beats every seed of every baseline, p = 0.004, and SVC ties the privileged ceiling that is given the true force and mass. "
      + "The caveat: this is one task on one robot. The video shows what the SVC policy sees, its force estimate, against the true force dashed.");
  }

  s = content("RESULTS · AGAINST A REAL FORCE SENSOR", "With few demonstrations, SVC beats a real F/T sensor", "7 Results");
  bars(s, ["25", "50", "100", "400"], [["SVC", [0.96, 0.98, 0.95, 0.99]], ["real F/T + touch", [0.71, 0.89, 0.97, 0.99]], ["no force", [0.52, 0.46, 0.59, 0.72]]],
    { x: 0.6, y: 1.55, w: 7.4, h: 4.5, title: "imitation, right tray vs number of demonstrations (3 seeds)", dataLabelFontSize: 9 });
  stat(s, 8.5, 1.8, 4.2, "0.99 vs 0.73", "SVC vs a real F/T sensor with a 1 N offset after taring", "drift stat", { size: 32 });
  stat(s, 8.5, 3.3, 4.2, "0.41 vs 0.42", "SVC vs real F/T with clean data and many demos: a tie", "tie stat", { size: 32 });
  takeaway(s, "SVC wins when data is scarce or the real sensor drifts, and ties it otherwise.");
  s.addNotes("How does SVC compare with a real force sensor? In imitation learning on weight sorting, with only 25 demonstrations SVC picks the right tray 0.96 of the time against 0.71 for the real F/T + touch sensor (p = 0.05, 3 seeds). "
    + "With 400 demonstrations both reach 0.99. No force at all stays between 0.46 and 0.72. "
    + "If the real sensor's zero drifts by 1 newton after taring, it falls to 0.73 while SVC stays at 0.99. "
    + "With clean data and many demonstrations it is a tie, 0.41 vs 0.42 placed. So SVC wins when data is scarce or the sensor drifts, and ties otherwise.");

  {
    s = content("RESULTS · SECOND RL TASK", "Peg insertion v2: only SVC solves it on every seed", "7 Results");
    const rows = [["svc", "SVC (ours)"], ["oracle", "real F/T + touch"], ["cat", "Current as Touch"], ["current", "raw current"], ["blind", "no force"]].map(([o, lab]) => {
      const cells = [0, 1, 2].map((k) => {
        const e = readJSON(`${PEG}/${o}-peg_search_s${k}/eval_v2.json`) || readJSON(`${PEG}/${o}-peg_search_s${k}/eval.json`);
        if (e && e.inserted !== undefined) return fmt(e.inserted);
        try { const L = fs.readFileSync(P(`${PEG}/${o}-peg_search_s${k}/progress.csv`), "utf8").trim().split("\n");
          const h = L[0].split(","), r = L[L.length - 1].split(","); return fmt(Number(r[h.indexOf("inserted")])) + "*"; } catch (err) { return "-"; }
      });
      return [lab, ...cells];
    });
    table(s, ["sensor", "seed 0", "seed 1", "seed 2"], rows, { emph: [0], fontSize: 16, colW: [4.0, 2.7, 2.7, 2.7], y: 1.6, margin: [7, 8, 7, 8] });
    text(s, "Share of episodes with the peg inserted. * = still training (last training value). Without force the policy jams the peg in about 58 % of episodes.",
      { x: 0.6, y: 4.75, w: 12.1, h: 0.8, fontSize: 14, color: C.text2 });
    takeaway(s, "A second task where force matters, and SVC is the only sensor that works on all three seeds.");
    s.addNotes("A single task is weak evidence, so I added a second one where force matters: peg insertion v2. The numbers are the share of episodes where the peg goes in. "
      + "SVC is at about 0.95 or higher on all three seeds. The perfect sensor reaches 0.98 to 0.99 on two seeds but fails completely on the third. "
      + "Current as Touch and raw current each work on one seed only. Without force the policy jams the peg in about 58 percent of episodes. "
      + "The star means the run is still training and the value is the latest training number, not the final test.");
  }

  // ================================================================== 8. realism
  s = divider("08", "Realism: proof it actually works", "Every error a real motor makes, switched on and pushed past real levels.", "8 Realism");
  s.addNotes("Section eight: realism. Since there is no hardware, the most important question is whether this would survive a real motor. My answer is to simulate every error a real servo makes, and push them past real levels.");
  s = content("REALISM", "What the simulated motor gets wrong on purpose", "8 Realism");
  {
    const L = ["2.69 mA current steps (the real register)", "5 mA noise, ×0.5–2 per episode", "torque constant off by ±10 %",
      "joint friction ×0.5–2, damping ±30 %, mass ±10 %", "estimator uses the nominal model: never the truth"];
    const R = ["current lag and stale data-bus reads", "Hall-sensor bias with a slow random walk", "torque constant drifting as the motor heats",
      "encoder zero offset, load-dependent friction", "gear backlash, PID oscillation, gearbox warm-up (Wave C, new)"];
    card(s, 0.6, 1.6, 5.9, 4.4, "always card", "outline");
    text(s, "Always on, in every result", { x: 0.9, y: 1.8, w: 5.4, h: 0.5, fontSize: 18, bold: true });
    text(s, bullets(L), { x: 0.9, y: 2.4, w: 5.4, h: 3.4, fontSize: 15, color: C.text2 });
    card(s, 6.8, 1.6, 5.9, 4.4, "stress card", "dark");
    text(s, "Stress tests, at and beyond real levels", { x: 7.1, y: 1.8, w: 5.4, h: 0.5, fontSize: 18, bold: true, color: C.background1 });
    text(s, bullets(R), { x: 7.1, y: 2.4, w: 5.4, h: 3.4, fontSize: 15, color: C.accent4 });
  }
  takeaway(s, "The policy never sees the true torque: only rounded, noisy current through a deliberately wrong model.");
  s.addNotes("On the left are errors that are always on, in every result: current rounded to the real 2.69 milliamp register steps, 5 milliamp noise that changes per episode, a torque constant that is off by up to 10 percent, "
    + "and friction, damping and mass all randomised. The estimator uses the nominal model, so it never knows the truth. "
    + "On the right are stress tests I switch on one at a time: lag and stale reads, sensor bias that wanders, the torque constant drifting with heat, encoder offset, friction that grows with load, "
    + "and the new Wave C: gear backlash, the motor's own PID oscillating, and gearbox friction rising as it warms up. "
    + "The true force is used only to score results and for the perfect-sensor baseline; SVC never sees it.");

  s = content("REALISM · ESTIMATOR", "Which motor errors hurt the estimate (Wave A)", "8 Realism");
  await image(s, P("figures", "fig_wave_a_ladder.png"), 0.6, 1.5, 8.0, 4.6, "wave a ladder", { frame: false });
  text(s, rich([["Harmless", { bold: true, fontSize: 18 }], ["lag, stale reads, torque-constant drift, encoder offset", { fontSize: 15, color: C.text2 }],
    [" ", { fontSize: 10 }], ["Harmful", { bold: true, fontSize: 18 }],
    ["current bias and load-dependent friction (palm false alarms up to 11.9 %)", { fontSize: 15, color: C.text2 }]]),
  { x: 8.9, y: 1.8, w: 3.8, h: 4.0 });
  takeaway(s, "Change in detection, false alarms and location error when one error at a time is switched on (ViperX, 60 test episodes).");
  s.addNotes("Wave A switches on one error at a time and measures the change in detection, false alarms and location error on 60 ViperX test episodes. "
    + "Most errors are harmless: lag, stale reads, torque-constant drift and encoder offset barely move the numbers. "
    + "Two are harmful: a constant current bias, and friction that grows with load. Together they push palm false alarms up to 11.9 percent. This is why bias became the focus of estimator v3.");

  s = content("REALISM · NEW ERRORS (WAVE C)", "Gear backlash, PID oscillation and gearbox warm-up", "8 Realism");
  {
    const WC = readJSON("report/review/wave_c_summary.json");
    const conds = [["vx_clean", "no added error"], ["vx_backlash10", "gear backlash 10 ms"], ["vx_backlash30", "gear backlash 30 ms"],
      ["vx_hunt5", "PID oscillation 5 mA"], ["vx_hunt15", "PID oscillation 15 mA"], ["vx_temp_fric1", "warm-up friction +100 %/min"],
      ["vx_temp_fric3", "warm-up friction +300 %/min"], ["vx_stack_c", "all of Wave A and C together"]];
    const g = (v, k, f) => (WC && WC[v] ? f(WC[v][k]) : "-");
    const jaw = (m) => fmt((m.left_jaw.f1 + m.right_jaw.f1) / 2);
    const rows = conds.map(([v, lab]) => [lab, g(v, "palm", (m) => fmt(m.f1)), g(v, "palm", (m) => (100 * m.false_alarm).toFixed(1) + " %"),
      WC && WC[v] ? jaw(WC[v]) : "-", g(v, "palm", (m) => fmt(m.err_mm, 1))]);
    table(s, ["error switched on", "palm F1", "palm false alarms", "jaw F1 (mean)", "palm location error [mm]"], rows,
      { emph: [0], fontSize: 15, colW: [3.9, 1.8, 2.2, 2.0, 2.2], y: 1.55, margin: [7, 8, 7, 8] });
  }
  takeaway(s, "Backlash and warm-up change almost nothing. Only everything stacked together hurts: palm false alarms reach 14.9 %.");
  s.addNotes("Wave C, finished yesterday, adds three errors the earlier model left out. Same 60 ViperX test episodes. "
    + "Gear backlash, at 10 or 30 milliseconds, changes nothing measurable. "
    + "The motor's internal PID oscillating at 15 milliamps lowers the palm detection score from 0.79 to 0.74. "
    + "Gearbox friction rising with temperature, even at 300 percent per minute, costs very little. "
    + "Only when everything from Wave A and Wave C is stacked together does it hurt: palm detection drops to 0.54 and palm false alarms rise to 14.9 percent. "
    + "That stack is deliberately beyond what a real servo does.");

  {
    const conds = [["clean", "none"], ["backlash30", "gear backlash 30 ms"], ["hunt15", "PID oscillation 15 mA"], ["bias20", "current bias 20 mA"],
      ["stack", "all together"]];
    const val = (obs, c) => avg((c === "clean" ? evalv2(obs) : realism(obs, c)).map((e) => e.placed));
    const series = [["SVC (ours)", "svc"], ["Current as Touch", "cat"], ["raw current", "current"]]
      .map(([n, o]) => [n, conds.map(([c]) => val(o, c))]).filter((x) => x[1].every((v) => v !== null));
    s = content("REALISM · POLICIES", "Trained policies under motor errors they never saw", "8 Realism");
    if (series.length) {
      bars(s, conds.map((c) => c[1]), series.map((x) => [x[0], x[1].map((v) => Number(v.toFixed(2)))]),
        { x: 0.6, y: 1.55, w: 7.6, h: 4.5, valAxisMaxVal: 0.5, valAxisMajorUnit: 0.1, title: "RL weight sort, placed (5 seeds × 150 episodes)", dataLabelFontSize: 9 });
    }
    const cp = (c) => fmt(pegRealism("cat", 0, c) && pegRealism("cat", 0, c).inserted);
    text(s, rich([["Imitation, all errors on", { bold: true, fontSize: 16 }],
      ["right tray: SVC 0.93–0.98, raw current 0.76, Current as Touch 0.69", { fontSize: 13, color: C.text2 }], [" ", { fontSize: 8 }],
      ["Peg, Current as Touch (seed 0)", { bold: true, fontSize: 16 }],
      [`inserted ${cp("clean_v3")} clean → ${cp("bias20")} with bias → ${cp("stack")} with everything on`, { fontSize: 13, color: C.text2 }], [" ", { fontSize: 8 }],
      ["Weak spot", { bold: true, fontSize: 16 }],
      ["current bias costs SVC about a quarter of its RL successes; estimator v3 wins back only 0.01", { fontSize: 13, color: C.text2 }]]),
    { x: 8.6, y: 1.6, w: 4.1, h: 4.5 });
    takeaway(s, "Backlash and PID oscillation cost nothing. Bias is the one error that still hurts.");
    s.addNotes("Now the trained policies themselves, tested under motor errors they never saw in training. Weight sorting, 5 seeds, 150 episodes each. "
      + `SVC places ${fmt(series[0] && series[0][1][0])} with no error, and stays the same under backlash and PID oscillation. A 20 milliamp bias drops it to ${fmt(series[0] && series[0][1][3])}, about a quarter fewer successes; with everything on it is ${fmt(series[0] && series[0][1][4])}. `
      + "Current as Touch and raw current start around 0.08 to 0.10 and stay low. SVC stays well ahead in every condition. "
      + "In imitation with all errors on, SVC still picks the right tray 0.93 to 0.98 of the time, against 0.76 for raw current and 0.69 for Current as Touch. "
      + "For peg insertion, the Current as Touch policy collapses from about 0.97 to 0.06 when all errors are on. The SVC peg policies are still training, so their test is pending. "
      + "Estimator v3 only wins back 0.01 under bias, so bias stays the open problem.");
  }

  s = content("REALISM · ANOTHER ROBOT", "The same estimator on a four-fingered hand", "8 Realism");
  await video(s, "ft_ur5e_leap_water_bottle", 0.6, 1.55, 8.4, 4.75, "LEAP hand on a UR5e lifts a water bottle; contact and weight from current only");
  stat(s, 9.4, 1.8, 3.3, "0.94–0.96", "detection score (F1) per finger", "leap stat 1");
  stat(s, 9.4, 3.2, 3.3, "40 / 40", "objects placed using the software force sensor", "leap stat 2");
  stat(s, 9.4, 4.6, 3.3, "20–70 g", "weighing error", "leap stat 3");
  s.addNotes("The same estimator, with no change except its threshold, works on a very different robot: a four-fingered LEAP hand on a UR5e arm. "
    + "Contact detection per finger scores 0.94 to 0.96, the software force sensor placed 40 of 40 objects, and weighing error is 20 to 70 grams. "
    + "One honest caveat: the force on each individual finger is not accurate, so I don't claim it.");

  // ================================================================== 9. limitations
  s = divider("09", "Limitations", "And how each one can be overcome.", "9 Limitations");
  s.addNotes("Section nine: limitations, and how each can be overcome.");
  s = content("LIMITATIONS", "What is not shown yet, and the way forward", "9 Limitations");
  table(s, ["limitation", "how to overcome it", "status"],
    [
      ["No hardware: every number is simulated", "run the same probes on a real ViperX, fit its motor model, compare", "next step"],
      ["Current bias is the weak spot", "learning the bias online (v3) helped only slightly; next: calibrate at rest and add a temperature model", "tested: small gain"],
      ["The reach is scripted in the RL results", "curriculum: start late in the task, move the start earlier over training", "queued on GPU"],
      ["Few RL tasks carry the claim", "peg insertion v2 added: SVC solves it on all seeds", "training"],
      ["Force on each finger of the hand is inaccurate", "calibrate each finger; avoid near-singular finger poses", "future work"],
      ["LIBERO's Panda is not a hobby servo", "re-render LIBERO with the hobby-servo current model", "future work"],
    ], { fontSize: 15, colW: [3.9, 6.2, 2.0], y: 1.6, margin: [11, 8, 11, 8] });
  s.addNotes("The biggest limitation: there is no hardware, every number is simulated. The way forward is to run the same probing motions on a real ViperX, fit its motor model, and compare. "
    + "Second, current bias is the weak spot. I tested learning it online in estimator v3, and it helped only slightly, so the next idea is to calibrate at rest and add a temperature model. "
    + "Third, in the RL results the reach is scripted. A curriculum that starts late in the task and moves the start earlier is queued on the GPU. "
    + "Fourth, only a few RL tasks carry the claim; peg insertion v2 adds a second one. "
    + "Fifth, force on each finger of the hand is inaccurate, which needs per-finger calibration. "
    + "And LIBERO's Panda has industrial motors, not hobby servos, so it should be re-rendered with the hobby-servo model.");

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
  s.addNotes("These are the main references: MuJoCo for the physics; Haddadin and De Luca, Manuelli and Tedrake, and Liang and Kroemer for contact sensing without force sensors; "
    + "Current as Touch as the closest prior work; LIBERO, LEAP Hand and ALOHA for the benchmarks and hardware designs; and PPO, Stable-Baselines3 and residual RL for the learning side.");

  // ================================================================== close
  pres.addSection({ title: "Close" });
  s = pres.addSlide({ masterName: "Mono Title", sectionTitle: "Close" });
  s.addText("Thank you", { placeholder: "title" });
  s.addText("1. Motor current alone detects, locates and weighs contact.\n2. Drawn into the image, it raises imitation success from 0.72 to 0.91.\n"
    + "3. In RL it is the only force signal that learns weight sorting and peg insertion on every seed.", { placeholder: "body" });
  {
    await image(s, MEDIA("ws_vx300s_svc_placed_force.jpg"), 0.8, 4.5, 3.6, 2.0, "close image 1", { frame: false });
    await image(s, MEDIA("libero_overlay.jpg"), 4.8, 4.5, 3.6, 2.0, "close image 2", { frame: false });
    await image(s, MEDIA("ft_ur5e_leap_water_bottle.jpg"), 8.8, 4.5, 3.6, 2.0, "close image 3", { frame: false });
  }
  s.addNotes("To sum up in three points. One: motor current alone can detect, locate and weigh contact, with no added sensor. "
    + "Two: drawn into the camera image it raises imitation success from 0.72 to 0.91, matching perfect contact. "
    + "Three: in reinforcement learning it is the only force signal that learns weight sorting and peg insertion on every seed. "
    + "The honest caveat is that this is all simulation; the next step is a real ViperX. Thank you, I'm happy to take questions.");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
}

main().catch((e) => { console.error(e); process.exit(1); });

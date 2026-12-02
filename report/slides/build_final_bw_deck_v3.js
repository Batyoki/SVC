// SVC final talk (PowerPoint), black-and-white theme: the presentable version of the project, with videos.
//   SP=<scratchpad>; NODE_PATH=$SP/deck/node_modules APPLY_THEME=<pptx skill>/scripts/apply_theme.js \
//     node report/slides/build_final_bw_deck.js
// v3 (2026-11-19): build_final_bw_deck_v3.js writes SVC_final_presentation_v3.pptx: adds the oracle controls (hand group),
// the RL re-evaluation and cold-start scope, ViperX+LEAP, the sensitivity / learned-baseline appendix; fixes the camera
// location error (9.7-21.5 mm). The v2 builder below this line is otherwise unchanged.
// Writes report/slides/SVC_final_presentation.pptx. The complete "everything" deck stays SVC_final.pptx
// (build_final_deck.js). Media: report/media/ (analysis/deck_media.py, analysis/libero_overlay_video.py).
// Numbers: RL evaluations are read from data/rl_tasks/**/eval*.json, the cross-sensor and noise-matched tables from
// data/xeval_stage/*.json; the rest are copied from report/generated/*.tex and the report text (cited in notes).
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
const OUT = path.join(__dirname, "SVC_final_presentation_v3.pptx");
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

  // ================================================================== 1. title
  pres.addSection({ title: "Introduction" });
  s = pres.addSlide({ masterName: "Mono Title", sectionTitle: "Introduction" });
  s.addText("Feeling touch through motor current", { placeholder: "title" });
  s.addText("SVC: Sensorless Visible Contact. Contact estimated from servo current, drawn into the camera image, "
    + "used as a software force sensor and by reinforcement-learning policies.", { placeholder: "body" });
  {
    const imgs = [["rl_grasp_vx300s_svc_placed.jpg", "ViperX 300 s + gripper"], ["rl_grasp_ur5e_leap_current_placed.jpg", "UR5e + LEAP hand"],
      ["ws_vx300s_svc_placed.jpg", "Weight sorting by felt weight"]];
    for (let i = 0; i < 3; i++) {
      const b = await image(s, MEDIA(imgs[i][0]), 0.8 + i * 3.98, 4.35, 3.78, 2.13, "title image " + i, { frame: false });
      text(s, imgs[i][1], { x: b.x, y: b.y + b.h + 0.06, w: b.w, h: 0.3, fontSize: 11, color: C.accent3 });
    }
  }
  text(s, "B.Tech Project  ·  IIT Dharwad  ·  Final presentation  ·  November 2026  ·  Simulation study (MuJoCo)",
    { x: 0.8, y: 0.45, w: 11.7, h: 0.35, fontSize: 12, color: C.accent3 });
  s.addNotes("One sentence: the servos every low-cost robot already has report their current, and current is torque. SVC turns it into "
    + "a contact estimate (which finger, where, how hard, how sure), draws it into the camera image so an unmodified policy can see "
    + "touch, uses it as a software force/torque sensor, and tests whether RL can use it instead of F/T and tactile sensors. "
    + "Everything is in simulation with a datasheet servo model and real-bus effects.");

  // ================================================================== 2. problem
  s = content("THE PROBLEM", "Contact decides manipulation, but cameras cannot see it", "Introduction");
  {
    const items = [
      ["eyeslash", "Hidden", "Contact happens behind the object, under a fingertip, or across a gap of a few millimetres. In the image it is almost invisible."],
      ["money", "Costly to sense", "Wrist force/torque sensors and tactile skins are expensive, fragile and need wiring. Most low-cost arms and hands (ViperX, ALOHA, LEAP) have neither."],
      ["bolt", "Already measured", "Every servo reports its present current, and current is torque. The robot already feels the contact; nobody reads it."],
    ];
    items.forEach(([k, h, b], i) => {
      const x = 0.6 + i * 4.1;
      card(s, x, 1.7, 3.85, 3.3, "problem card " + i, "light");
      circleIcon(s, k, x + 0.3, 1.95, 0.75, "problem " + h);
      text(s, h, { x: x + 0.3, y: 2.85, w: 3.3, h: 0.45, fontSize: 20, bold: true, fontFace: THEME.headFontFace });
      text(s, b, { x: x + 0.3, y: 3.35, w: 3.3, h: 1.6, fontSize: 14, color: C.text2 });
    });
    card(s, 0.6, 5.3, 12.1, 1.25, "question card", "dark");
    text(s, "Question: can the servo bus be the robot's sense of touch, and can learned policies use it instead of F/T and tactile sensors?",
      { x: 0.9, y: 5.3, w: 11.5, h: 1.25, fontSize: 19, bold: true, color: C.background1, valign: "middle" });
  }
  s.addNotes("Imitation-learned visuomotor policies map images and joint state to actions. Contact is when manipulation succeeds or "
    + "fails, but it is nearly invisible in an image. Tactile and F/T sensors measure it but cost hundreds to thousands of dollars per "
    + "robot and break. Servo current is free and already on the bus.");

  // ================================================================== 3. idea
  s = content("THE IDEA", "Current is torque, so the robot already feels contact", "Introduction");
  await image(s, P("figures", "fig_concept.png"), 0.6, 1.55, 12.1, 4.6, "pipeline concept figure", { alt: "SVC pipeline: servo current to contact estimate to overlay" });
  text(s, "Only the policy's input image changes: no tactile hardware, and the estimator never looks at the scene.",
    { x: 0.6, y: 6.35, w: 12.1, h: 0.4, fontSize: 15, bold: true, align: "center" });
  s.addNotes("Top: the pipeline. Bottom: real data from a held-out ViperX episode: elbow current, estimated vs true external torque, and the camera image before and after the overlay.");

  // ================================================================== 4. why this approach
  s = content("WHY THIS APPROACH", "What each way of sensing touch needs, and what it gives", "Introduction");
  table(s, ["approach", "extra hardware", "where is the contact?", "how hard?", "confidence", "any image policy can use it", "tied to"],
    [
      ["Wrist force/torque sensor", "F/T sensor (thousands of $)", "no (wrench at the wrist)", "yes", "no", "no (extra input)", "-"],
      ["Tactile skin (Visible Touch, TAP-VLA)", "tactile pads, wiring", "on the pads only", "yes", "no", "yes (drawn on the image)", "sensor at train and test"],
      ["Vision only (NoContactNoWorries)", "none (RGB-D)", "when visible (F1 0.51 occluded)", "no", "no", "-", "labelled data"],
      ["Current as Touch (CaT)", "none", "no", "implicit", "no", "no (inside one ACT policy)", "one hand, one task"],
      ["Learned torque (FACTR 2)", "none", "no (end effector)", "yes", "no", "no", "per arm, learned"],
      ["SVC (ours)", "none", "yes: 19-40 mm per finger/jaw (11-18 with camera)", "yes: force, grip, mass", "yes: posterior + identifiability", "yes: drawn on the image", "a robot model file"],
    ], { emph: [5], fontSize: 13, colW: [2.55, 1.75, 2.05, 1.35, 1.5, 1.6, 1.3], y: 1.6 });
  text(s, "Everyone else either needs a sensor somewhere or learns an end-to-end map tied to one robot and task. "
    + "SVC is a physical contact estimate from signals every servo already reports, shown in a form any image policy can read.",
    { x: 0.6, y: 5.85, w: 12.1, h: 0.8, fontSize: 16, color: C.text1 });
  s.addNotes("Sources: novelty roadmap section 1 (report/review/novelty_roadmap_2026-11-14.md). CaT: raw current + joint position, "
    + "10 frames, learned per hand and task; 41.7 % stable at its out-of-range 350 g load. Visible Touch: draws tactile readings into "
    + "the image for LIBERO BC-T, miniVLA and pi0.5, but needs the tactile sensor at train and test time. NoContactNoWorries: vision "
    + "alone F1 0.51 under occlusion. FACTR 2/NEXT: learned external-torque estimate, end effector only.");

  // ================================================================== 5. architecture
  s = content("ARCHITECTURE", "One estimator, three uses", "Introduction");
  {
    box(s, 0.6, 1.65, 2.35, 2.05, "Robot", "servo current i\njoint position q, velocity q̇\n(+ camera image)", "outline", "arch robot", [16, 13]);
    // estimator group
    s.addShape(pres.shapes.RECTANGLE, { x: 3.35, y: 1.5, w: 5.75, h: 2.35, fill: { color: HEX.lt2 }, line: { color: HEX.lt2, width: 0 }, objectName: "arch estimator group" });
    text(s, "SVC estimator (physics, 200 Hz)", { x: 3.5, y: 1.56, w: 5.4, h: 0.3, fontSize: 11, bold: true, color: C.text2 });
    const steps = [["Momentum observer", "external joint torque"], ["Friction ID", "online least squares"], ["Friction-cone fit", "which push explains it"], ["Particle filter", "where, how sure"]];
    steps.forEach(([t, sub], i) => {
      const x = 3.5 + i * 1.4;
      box(s, x, 2.0, 1.25, 1.55, t, sub, "dark", "arch step " + i);
      if (i < 3) arrowR(s, x + 1.25, 2.775, x + 1.4, "arch step arrow " + i);
    });
    arrowR(s, 2.95, 2.675, 3.35, "arch robot arrow");
    box(s, 9.5, 1.65, 3.2, 2.05, "Contact estimate", "per finger / jaw / palm:\nwhether  ·  where  ·  how hard\n·  how sure (covariance)", "dark", "arch estimate", [16, 13]);
    arrowR(s, 9.1, 2.675, 9.5, "arch estimate arrow");
    // bus to the three consumers
    lineV(s, 11.1, 3.7, 4.15, "arch bus down");
    lineH(s, 2.6, 4.15, 11.1, "arch bus");
    const uses = [
      ["Visible contact", "drawn into the camera image\n→ imitation policy (BC-Transformer)\nLIBERO: 0.72 → 0.91 success"],
      ["Software F/T sensor", "wrench, grip per finger, payload mass\n→ weighing and gentle grasping\nweight within 17-70 g"],
      ["RL observation", "force channel for PPO policies\n→ grasp, weight sorting\nreplaces F/T + tactile in simulation"],
    ];
    uses.forEach(([t, sub], i) => {
      const x = 0.6 + i * 4.1, cx = x + 2.0;
      arrowD(s, cx, 4.15, 4.55, "arch use arrow " + i);
      box(s, x, 4.55, 4.0, 1.75, t, sub, "outline", "arch use " + i, [16, 13]);
    });
    text(s, "Only a robot description file and its MuJoCo model change between robots: ViperX 300 s, UR5e + LEAP hand, ViperX + LEAP hand, Franka Panda (LIBERO), WidowX 250 s.",
      { x: 0.6, y: 6.45, w: 12.1, h: 0.4, fontSize: 12, color: C.text2 });
  }
  s.addNotes("The estimator reads only what a commodity servo bus reports. It removes the robot's own dynamics (momentum observer) "
    + "and friction (identified online on free motion), asks which pushing force on which surface point explains the remaining torque "
    + "(friction-cone fit), and tracks the answer with a particle filter. The same estimate feeds three uses.");

  // ================================================================== 6. estimator steps
  s = content("METHOD", "The estimator in five steps", "Introduction");
  {
    const st = [
      ["Momentum observer", "External joint torque without differentiating velocity: r = K(p − p₀ − ∫(τ + Cᵀq̇ − g + r)). 25 ms output filter."],
      ["Online friction ID", "Recursive least squares on contact-free sliding: Coulomb + viscous error per joint."],
      ["Friction-cone fit", "For every candidate surface point: which pushing force inside the friction cone explains the residual? (FISTA)"],
      ["Particle filter", "Detection with zero probability at zero evidence; location, force and a Cramér-Rao covariance."],
      ["Render", "Gaussian blob (opacity = probability, shape = covariance) and a capped force arrow, drawn into the image."],
    ];
    st.forEach(([h, b], i) => {
      const x = 0.6 + i * 2.46;
      s.addShape(pres.shapes.OVAL, { x, y: 1.7, w: 0.62, h: 0.62, fill: { color: HEX.dk1 }, line: { color: HEX.dk1, width: 0 }, objectName: "step num " + i });
      text(s, String(i + 1), { x, y: 1.7, w: 0.62, h: 0.62, fontSize: 20, bold: true, color: C.background1, align: "center", valign: "middle" });
      if (i < 4) lineH(s, x + 0.7, 2.01, x + 2.38, "step link " + i);
      text(s, h, { x, y: 2.5, w: 2.3, h: 0.45, fontSize: 16, bold: true, fontFace: THEME.headFontFace });
      text(s, b, { x, y: 3.0, w: 2.3, h: 1.8, fontSize: 14, color: C.text2 });
    });
    card(s, 0.6, 4.95, 12.1, 1.35, "design note", "light");
    text(s, [
      { text: "Physics first, learning second. ", options: { bold: true } },
      { text: "A learned likelihood term exists but stays off: an earlier ‘win’ came from episodes leaking between train and test windows. "
        + "Nothing in the estimator is fitted to the simulator, which is what makes it portable to a real robot." },
    ], { x: 0.85, y: 4.95, w: 11.6, h: 1.35, fontSize: 15, valign: "middle" });
  }
  s.addNotes("Observer gain 40/s. Friction ID only on free sliding away from joint limits. The cone fit evaluates all candidate points at once. "
    + "The zero-anchored Hill curve removed ghost blobs (P = 0.27 at zero evidence before). The CRLB covariance gives the drawn ellipse.");

  // ================================================================== 7. why this design
  s = content("WHY THIS MODEL", "Each design choice, and the evidence behind it", "Introduction");
  table(s, ["choice", "instead of", "why", "evidence"],
    [
      ["Momentum observer", "differentiating velocity", "no acceleration noise; first-order response to contact", "impacts detected in 12 ms median"],
      ["Friction-cone fit + particle filter", "a learned current-to-contact map", "physically valid pushes only; keeps several hypotheses; gives a covariance", "F1 0.62-0.96 on 3 embodiments, false alarms ≤ 2.6 %"],
      ["Contact drawn into the image", "extra state inputs to the policy", "any image policy can use it unchanged; humans can inspect it", "0.72 → 0.91; current in the state vector: 0.67"],
      ["Physical quantities (force, mass)", "raw current history (CaT style)", "same meaning on every robot and load; extrapolates", "weight-sort tray accuracy 0.96 vs 0.50 (CaT style)"],
      ["Residual RL on a scripted path", "free Cartesian control", "the policy learns grip, pace and correction, where touch matters", "free control: 0 of 15 gripper runs learned"],
    ], { fontSize: 15, colW: [2.55, 2.4, 3.9, 3.25], y: 1.6, margin: [6, 6, 6, 6] });
  s.addNotes("This slide answers 'why this model'. The current-in-state LIBERO condition (0.67) shows that the image location, not the "
    + "raw signal, is what helps the imitation policy. The weight-sort comparison uses the same PPO, same task and seeds.");

  // ================================================================== 8. robots and data
  s = content("SETUP", "Robots, tasks and data (MuJoCo simulation)", "Introduction");
  {
    const pics = [["rl_grasp_vx300s_svc_placed.jpg", "ViperX 300 s + gripper"], ["rl_grasp_ur5e_leap_current_placed.jpg", "UR5e + LEAP hand (16 servos)"],
      ["../../website/site/assets/rl/vx300s_leap/svc-demoreset0.8_s40_ep10001_placed_camera.jpg", "ViperX 300 s + LEAP hand"], ["libero_agentview.jpg", "Franka Panda, LIBERO-Object"]];
    for (let i = 0; i < 4; i++) {
      const b = await image(s, MEDIA(pics[i][0]), 0.6 + i * 3.06, 1.6, 2.9, 1.9, "setup image " + i);
      text(s, pics[i][1], { x: 0.6 + i * 3.06, y: 3.55, w: 2.9, h: 0.3, fontSize: 12, bold: true });
    }
    text(s, bullets([
      "Probe benchmark: 200 episodes per robot, a random surface point pressed by an obstacle (4-15 mm, hold, slide, retract) plus free motion as negatives",
      "Split by episode: 0-49 noise calibration, 50-99 tuning (false alarms ≤ 5 %), 100-199 held out: every number reported",
      "Servo realism: datasheet model with current quantisation, noise, torque constant; friction, damping, mass and kₜ randomised per episode",
      "LIBERO-Object: 500 human demos replayed with servo-level logging and ground-truth contacts (458 usable)",
      "RL: PPO (stable-baselines3), 20 Hz control, 3 seeds per cell, 150 fixed evaluation episodes per run",
    ]), { x: 0.6, y: 4.05, w: 12.1, h: 2.7, fontSize: 15 });
  }

  // ================================================================== section: estimator
  divider("PART 1", "Can current alone locate contact?", "Held-out accuracy, observability, robustness and camera fusion", "Estimator");

  // ------------------------------------------------------------------ H1 chart
  s = content("ESTIMATOR", "Contact from current alone, on three embodiments (held out)", "Estimator");
  {
    const cats = ["ViperX jaw L", "ViperX jaw R", "ViperX palm", "LEAP index", "LEAP middle", "LEAP ring", "LEAP thumb", "Panda finger L", "Panda finger R", "Panda hand"];
    const f1 = [0.687, 0.615, 0.761, 0.961, 0.945, 0.939, 0.947, 0.942, 0.913, 0.351];
    s.addChart(pres.charts.BAR, [{ name: "F1", labels: cats, values: f1 }], chartBase({
      x: 0.6, y: 1.55, w: 8.2, h: 5.1, barDir: "col", chartColors: [HEX.dk1], valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.2,
      title: "Detection F1 per contact group, held-out episodes", catAxisLabelFontSize: 10, barGapWidthPct: 60,
    }));
    stat(s, 9.2, 1.7, 3.5, "≤ 2.6 %", "false alarms in every group", "h1 fa");
    stat(s, 9.2, 2.95, 3.5, "19-40 mm", "median location error per episode", "h1 loc");
    stat(s, 9.2, 4.2, 3.5, "< 2 N", "almost every missed contact is lighter than this", "h1 miss");
    text(s, "LEAP: 4 light servos per finger, easy. ViperX jaws: one servo for both jaws, stiff noisy arm. Panda hand contacts are rare and weak.",
      { x: 9.2, y: 5.45, w: 3.5, h: 1.2, fontSize: 12, color: C.text2 });
  }
  s.addNotes("Held-out table: ViperX left jaw F1 0.687, FA 1.4 %, 27.6 mm; right jaw 0.615, 1.2 %, 25.4 mm; palm 0.761, 2.6 %, 19.2 mm. "
    + "LEAP index 0.961 / 0.9 % / 20.0 mm; middle 0.945 / 1.2 % / 18.6 mm; ring 0.939 / 1.0 % / 20.0 mm; thumb 0.947 / 1.7 % / 20.5 mm. "
    + "Panda (LIBERO demos 13-49): left finger 0.942 / 0.7 % / 39.9 mm; right 0.913 / 0.5 % / 34.6 mm; hand 0.351 / 2.6 % / 29.6 mm. "
    + "The 90 % ellipse covers the truth 70-80 % of the time: somewhat overconfident.");

  // ------------------------------------------------------------------ process figure
  s = content("ESTIMATOR", "One held-out episode, end to end", "Estimator");
  await image(s, P("figures", "fig_process_vx300s.png"), 0.6, 1.5, 8.4, 5.3, "process figure ViperX", { align: "left" });
  text(s, bullets([
    "(a) servo current: the only input",
    "(b) observer residual vs the true external torque",
    "(c) P(contact) per group; shaded = true contact",
    "(d) location error while detected",
    "A median-error ViperX episode, not a hand-picked one",
  ]), { x: 9.3, y: 1.7, w: 3.4, h: 4.5, fontSize: 14 });

  // ------------------------------------------------------------------ observability + Wave A
  s = content("ESTIMATOR", "Where contact can be felt, and what real servos do to it", "Estimator");
  {
    await image(s, P("figures", "fig_observability.png"), 0.6, 1.55, 5.9, 3.0, "observability figure");
    await image(s, P("figures", "fig_wave_a_ladder.png"), 6.8, 1.55, 5.9, 3.0, "wave A ladder figure");
    text(s, [{ text: "Observability (Cramér-Rao bound)", options: { bold: true, breakLine: true } },
      ...bullets(["Distal links: 12-18 mm; proximal links: 21-33 mm", "A fixed palm is unobservable: no joint feels it", "Motion helps: ViperX jaws 34 → 25 mm, LEAP thumb 31 → 17 mm"])],
    { x: 0.6, y: 4.75, w: 5.9, h: 2.0, fontSize: 13 });
    text(s, [{ text: "Real-servo effects (Wave A, 14 variants × 60 episodes)", options: { bold: true, breakLine: true } },
      ...bullets(["Harmless: 5 ms current lag, 2 % stale reads, −5 % kₜ, ±0.5° encoder offsets (±3 F1 points)",
        "Harmful: 5 mA current offset (palm F1 −10), load-dependent gear friction (palm false alarms +6.2 %)",
        "WidowX 250 s transfers with only a noise recalibration (F1 0.72-0.78)"])],
    { x: 6.8, y: 4.75, w: 5.9, h: 2.0, fontSize: 13 });
  }
  s.addNotes("Observability is a structural limit, not a tuning issue: upper-arm contacts are nearly undetectable because only the shoulder joints sit upstream. "
    + "Wave A measured the sim-to-real effects one at a time; all together raise palm false alarms to 11.9 %. Impacts are detected in 12 ms median.");

  // ------------------------------------------------------------------ fusion
  s = content("ESTIMATOR", "The camera says where, the current says whether", "Estimator");
  s.addChart(pres.charts.BAR, [
    { name: "current only", labels: ["ViperX", "LEAP", "Panda"], values: [20.1, 19.1, 31.7] },
    { name: "current + camera", labels: ["ViperX", "LEAP", "Panda"], values: [13.1, 11.5, 18.2] },
  ], chartBase({ x: 0.6, y: 1.55, w: 6.4, h: 5.1, barDir: "col", chartColors: [GRAY.g2, HEX.dk1], valAxisMinVal: 0,
    dataLabelFormatCode: "0.0", title: "Location error while detected [mm], held out", showLegend: true, legendPos: "b", barGapWidthPct: 70 }));
  stat(s, 7.4, 1.7, 5.3, "−35 to −43 %", "location error on every robot when the camera favours surface points next to objects it sees", "fusion stat", { lh: 0.7 });
  card(s, 7.4, 3.3, 5.3, 1.75, "tip rule card", "dark");
  text(s, [{ text: "Rule: tip, never create", options: { bold: true, breakLine: true, fontSize: 16 } },
    { text: "The camera may raise a detection only where current alone already reaches half the threshold. It can never make a surface that no joint can feel look touched.", options: { fontSize: 13 } }],
  { x: 7.6, y: 3.3, w: 4.9, h: 1.75, color: C.background1, valign: "middle" });
  text(s, "Letting the camera into detection directly made the unobservable LEAP palm ‘detected’ 40 % of the time; the tip rule keeps palm false alarms at 0 % (LEAP F1 0.949 → 0.961).",
    { x: 7.4, y: 5.25, w: 5.3, h: 1.3, fontSize: 13, color: C.text2 });

  // ================================================================== section: policies
  divider("PART 2", "Does visible contact help a policy?", "LIBERO-Object, BC-Transformer, 8 input conditions × 5 seeds, 200 rollouts each", "Imitation policies");

  s = content("IMITATION POLICIES", "What the policy sees", "Imitation policies");
  await video(s, "libero_overlay", 0.6, 1.5, 7.9, 5.2, null, { align: "left" });
  text(s, bullets([
    "One LIBERO-Object demo, exactly as stored in the training sets (128 × 128, enlarged)",
    "Top: agent view; bottom: wrist camera",
    "Left: no overlay. Middle: contact estimated from motor current. Right: perfect simulator contact",
    "Blob = where (opacity = probability); arrow = force; one colour per finger",
    "The estimator never sees the image: the drawing comes from current alone",
  ]), { x: 8.8, y: 1.7, w: 3.9, h: 4.8, fontSize: 14 });
  s.addNotes("Video: analysis/libero_overlay_video.py from data/policy_datasets_v2/libero_object/{plain,svc_point,oracle}. Press play.");

  s = content("IMITATION POLICIES", "Contact from current lifts success from 0.72 to 0.91", "Imitation policies");
  {
    const cats = ["plain", "link markers", "current in state", "cmd-exec mismatch", "binary contact", "SVC point", "SVC posterior", "perfect contact"];
    const vals = [0.719, 0.717, 0.67, 0.745, 0.719, 0.914, 0.819, 0.804];
    s.addChart(pres.charts.BAR, [{ name: "success", labels: cats, values: vals }], chartBase({
      x: 0.6, y: 1.55, w: 8.0, h: 5.1, barDir: "col", chartColors: vals.map((v, i) => (i === 5 ? HEX.dk1 : GRAY.g2)),
      valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.2, title: "LIBERO-Object success, mean of 5 seeds", catAxisLabelFontSize: 10, barGapWidthPct: 55,
    }));
    stat(s, 9.0, 1.7, 3.7, "0.914", "SVC point (sd 0.025): the only condition above plain (0.719, p = 0.014), and the most stable", "main svc", { lh: 0.8 });
    stat(s, 9.0, 3.25, 3.7, "= perfect", "as good as perfect contact drawn on the fingers only (0.898); the full oracle (0.804) also draws the hand", "main oracle", { lh: 0.8 });
    text(s, bullets(["Non-visual cues (current in the state, markers, binary) = plain: the location in the image is what helps",
      "Showing uncertainty did not help (posterior 0.819)"]), { x: 9.0, y: 4.65, w: 3.7, h: 2.0, fontSize: 12, color: C.text2 });
  }
  s.addNotes("Per seed: plain 0.80 0.70 0.68 0.57 0.84; SVC point 0.93 0.94 0.90 0.88 0.92; oracle 0.70 0.93 0.87 0.76 0.76. "
    + "G0 gate: oracle overlay 0.887 vs plain 0.727 (+16 points, p = 0.036). Epoch 40 vs 50 agree within 0.035.");

  // ------------------------------------------------------------------ cross-sensor (D1)
  const xr = readJSON("data/xeval_stage/xeval_results.json") || {};
  const xm = (k) => (xr[k] ? xr[k].mean : null);
  s = content("NOVELTY", "One contact image, any sensor: swap the source at test time", "Imitation policies");
  {
    const testC = [xm("svc_point->svc_point") || 0.914, xm("oracle->svc_point") || 0.721];
    const testP = [xm("svc_point->oracle") || 0.911, xm("oracle->oracle") || 0.804];
    const testN = [xm("svc_point->plain") || 0.333, xm("oracle->plain") || 0.313];
    s.addChart(pres.charts.BAR, [
      { name: "tested with current", labels: ["trained on current", "trained on perfect contact"], values: testC },
      { name: "tested with perfect contact", labels: ["trained on current", "trained on perfect contact"], values: testP },
      { name: "tested with no overlay", labels: ["trained on current", "trained on perfect contact"], values: testN },
    ], chartBase({ x: 0.6, y: 1.55, w: 6.6, h: 5.1, barDir: "col", chartColors: [HEX.dk1, GRAY.g1, GRAY.g3], valAxisMinVal: 0, valAxisMaxVal: 1,
      valAxisMajorUnit: 0.2, title: "LIBERO-Object success, 5 seeds, same weights, overlay source swapped", showLegend: true, legendPos: "b", barGapWidthPct: 60 }));
    stat(s, 7.6, 1.6, 5.1, "−0.003", "trained on current, tested with perfect contact: no loss (95 % CI −0.034 to +0.031)", "xeval swap", { lh: 0.7 });
    stat(s, 7.6, 3.0, 5.1, "+0.107", "current-trained beats perfect-trained, even when both get perfect contact (95 % CI +0.022 to +0.195)", "xeval beat", { lh: 0.7 });
    stat(s, 7.6, 4.4, 5.1, "−0.59", "remove the overlay: the policy really uses it", "xeval plain", { lh: 0.5 });
    text(s, "The other direction loses 0.083 (perfect-trained, tested with current): a policy trained on clean contact is surprised by current's errors.",
      { x: 7.6, y: 5.6, w: 5.1, h: 1.0, fontSize: 12, color: C.text2 });
  }
  s.addNotes("Job 36408, 2026-11-15. analysis/xeval_table.py; paired hierarchical bootstrap over seeds then tasks. Per seed, svc->svc 0.935/0.940/0.900/0.880/0.915, "
    + "svc->oracle 0.890/0.940/0.880/0.920/0.925, oracle->oracle 0.695/0.930/0.870/0.765/0.760, oracle->svc 0.675/0.890/0.705/0.720/0.615. "
    + "No-overlay tests: 3 seeds. Claim: the contact image is a sensor-agnostic interface; a hardware tactile sensor could later fill the same picture without retraining.");

  // ------------------------------------------------------------------ noise-matched
  const nm = readJSON("data/xeval_stage/nm_results.json") || {};
  {
    const ps = (k) => ((nm[k] && nm[k].per_seed) || [null, null, null, null, null]);
    const done = ps("oracle_nm->svc_point").filter((x) => x !== null).length;
    s = content("CLOSING THE OTHER DIRECTION", done >= 5 ? "Perfect contact with current's errors added: result" : `Perfect contact with current's errors added (${done} of 5 seeds)`, "Imitation policies");
    await image(s, P("report", "figures", "noise_matched_frames.png"), 0.6, 1.55, 5.7, 1.6, "noise matched frames", { align: "left" });
    text(s, bullets([
      "Fit how the current-based estimator errs, from 200 demos: confidence by contact force, persistent misses, location and force offsets",
      "Draw true contact through that model with the same renderer, train 5 seeds, test with current and with perfect contact",
      "Held-out check: finger F1 0.973 vs 0.977 real, location error 40.8 vs 40.7 mm",
    ]), { x: 0.6, y: 3.35, w: 5.6, h: 3.3, fontSize: 14 });
    const rows = [["perfect + noise model", "current"], ["perfect", "current"], ["current", "current"], ["perfect + noise model", "perfect"], ["perfect", "perfect"]];
    const keys = ["oracle_nm->svc_point", "oracle->svc_point", "svc_point->svc_point", "oracle_nm->oracle", "oracle->oracle"];
    table(s, ["trained on", "tested with", "s0", "s1", "s2", "s3", "s4"], rows.map((r, i) => [...r, ...ps(keys[i]).map((v) => (v === null ? "running" : fmt(v, 3)))]),
      { x: 6.5, y: 1.55, w: 6.2, fontSize: 12, emph: [0], colW: [1.75, 1.05, 0.68, 0.68, 0.68, 0.68, 0.68], margin: [5, 5, 5, 5] });
    const d1 = nm["on current: noise-matched minus plain-perfect training"], d2 = nm["on current: noise-matched minus trained-on-current"];
    const d3 = nm["noise-matched policy: current minus perfect"];
    if (done >= 5 && d1 && d2 && d3) {
      text(s, [
        { text: `Source swap: ${sgn(d3.mean)} (plain perfect training: −0.083). `, options: { bold: true } },
        { text: "The drop is explained by current's error statistics, and fitted noise removes it.", options: { breakLine: true } },
        { text: `Level: ${sgn(d2.mean)} vs training on current (CI ${sgn(d2.ci95[0])} to ${sgn(d2.ci95[1])}), seed sd 0.16 vs 0.025. `, options: { bold: true } },
        { text: "The overlay covers as few pixels as current's (0.93 % vs 0.85 %), so coverage is not why. Recipe: train on the real estimator output." },
      ], { x: 6.5, y: 4.2, w: 6.2, h: 2.5, fontSize: 14, color: C.text1, paraSpaceAfter: 8 });
    } else {
      const verdict = d1 ? `On current: ${sgn(d1.mean)} vs plain perfect training (95 % CI ${sgn(d1.ci95[0])} to ${sgn(d1.ci95[1])}); `
        + `${sgn(d2.mean)} vs training on current. ` : "";
      text(s, verdict + "Seeds 2-4 were the ones where the old drop was largest; they decide the result. "
        + "Reading so far: matching error rates is not enough. Training on the estimator's real output stays the better recipe, and simulation always has it.",
      { x: 6.5, y: 4.2, w: 6.2, h: 2.5, fontSize: 14, color: C.text1 });
    }
  }
  s.addNotes("svc/data/noise_matched.py, svc/train_xsensor.py, slurm/train_xsensor.sbatch, analysis/nm_table.py. All 5 seeds: the noise-matched policy no longer "
    + "drops when the source changes (+0.002), but stays at the perfect-trained level (0.80) with a large seed spread (sd 0.16). On current it is +0.078 "
    + "[-0.077, +0.244] vs plain perfect training and -0.115 [-0.254, +0.003] vs training on current. Its overlay covers 0.93 % of wrist pixels, like "
    + "current's 0.85 % (perfect: 3.10 %), so coverage is ruled out. Left: error timing (it flickers 1.8x as often as the real estimator; real misses come "
    + "in runs) and errors that follow the robot's own motion.");

  // ------------------------------------------------------------------ oracle controls (v3)
  s = content("WHY PERFECT CONTACT TRAINED WORSE", "The hand group, not the sensor", "Imitation policies");
  {
    const cats = ["perfect contact (full)", "fingers only", "opacity 0.85", "opacity 0.85 + smooth arrows", "SVC point"];
    const vals = [0.804, 0.898, 0.826, 0.817, 0.914];
    s.addChart(pres.charts.BAR, [{ name: "success", labels: cats, values: vals }], chartBase({
      x: 0.6, y: 1.55, w: 7.4, h: 5.1, barDir: "col", chartColors: [GRAY.g2, GRAY.g1, GRAY.g2, GRAY.g2, HEX.dk1],
      valAxisMinVal: 0.6, valAxisMaxVal: 1, valAxisMajorUnit: 0.1, title: "LIBERO-Object success, trained and tested on the same overlay, 5 seeds", catAxisLabelFontSize: 10, barGapWidthPct: 55,
    }));
    stat(s, 8.5, 1.65, 4.2, "0.898", "perfect contact drawn on the fingers only: the same as SVC point (0.914, p = 0.69)", "ctrl fingers", { lh: 0.7 });
    stat(s, 8.5, 3.15, 4.2, "+0.09", "over the full oracle, which draws the Panda hand in 22 % of frames (SVC: 6 %); one-sided p = 0.044, 5 seeds", "ctrl gain", { lh: 0.9 });
    text(s, bullets([
      "Opacity and smoothed arrows change nothing",
      "Likely cause: a blob on the hand hides the gripper in the 128 x 128 wrist view",
      "So SVC matches perfect contact drawn the same way; it does not beat it",
    ]), { x: 8.5, y: 4.85, w: 4.2, h: 1.9, fontSize: 12, color: C.text2 });
  }
  s.addNotes("Jobs 36428-36433 (svc/train_controls.py). Own-overlay seeds: fingers 0.900 0.950 0.940 0.925 0.775; opacity 0.85: 0.690 0.845 0.810 0.925 0.860; "
    + "smooth: 0.920 0.890 0.885 0.830 0.560. Tested on SVC: 0.760, 0.458, 0.589 (sd 0.23-0.26): every control still drops on SVC's errors, "
    + "which is the transfer effect the noise-matched model removed. Welch fingers vs oracle p = 0.11, permutation one-sided 0.044: suggestive.");

  // ================================================================== section: software F/T
  divider("PART 3", "A software force/torque sensor", "Weight and grip from motor current, on a gripper and on two LEAP-hand arms with no F/T sensor", "Software F/T");
  s = content("SOFTWARE F/T", "Weighing and grip force from motor current", "Software F/T");
  {
    await video(s, "ft_vx300s_steel_weight", 0.6, 1.55, 3.95, 2.25, "ViperX gripper, 500 g metal weight");
    await video(s, "ft_ur5e_leap_water_bottle", 4.68, 1.55, 3.95, 2.25, "UR5e + LEAP hand, 550 g water bottle");
    await video(s, "ft_vx300s_leap_tea_box", 8.75, 1.55, 3.95, 2.25, "ViperX + LEAP hand, 120 g tea box");
    const st = [["17-38 g", "weight error per episode, ViperX, objects 30-500 g"], ["±0.06 N", "grip force per jaw; jaw detection F1 0.98-0.995"],
      ["40 / 40", "objects placed with the LEAP hand on both arms"], ["20-70 g", "weight error with the hands (no F/T sensor)"]];
    st.forEach(([b, l], i) => stat(s, 0.6 + i * 3.06, 4.5, 2.85, b, l, "ft stat " + i, { size: 30, lh: 0.7 }));
    text(s, "Wrench at the grasp = arm residual through the Jacobian; grip = gripper or finger residuals. Weighing needs a small dither (stiction) and a tare in the carry pose.",
      { x: 0.6, y: 6.0, w: 12.1, h: 0.6, fontSize: 12, color: C.text2 });
  }
  s.addNotes("Each video shows the scene, a close-up, and the graphs: motor torque from current, estimated vs true external torque, and the software F/T load at the gripper or hand. "
    + "Stiction carried up to +390 g without dither; UR5e weighing was off by +-200 g without the carry-pose tare. The hand + camera + plate weigh 0.85 kg, above the ViperX's rated 750 g.");

  // ================================================================== section: RL
  divider("PART 4", "RL without F/T or tactile sensors", "Can a policy that feels force through motor current do as well as one with an ideal F/T sensor and tactile skin?", "RL");
  s = content("RL SETUP", "Same task and network; only the force channel changes", "RL");
  table(s, ["observation set", "force channel the policy gets", "stands for"],
    [
      ["blind", "none (joint state + noisy camera pose of the object, lost while in the hand)", "a robot without force sensing"],
      ["svc (ours)", "software F/T wrench, grip per jaw/finger, payload mass, onset, P(contact), uncertainty, all from current", "SVC"],
      ["current", "raw motor torque kₜ i of every joint", "the naive way to give RL the current"],
      ["cat", "raw current + joint position, 10-step history", "Current as Touch's recipe, same PPO"],
      ["oracle", "true wrist wrench (ideal F/T) + true finger forces (ideal tactile)", "expensive sensors"],
      ["oracle_plus", "oracle + true mass, onset and contact", "a fair upper bound"],
    ], { emph: [1], fontSize: 14, colW: [1.9, 6.9, 3.3], y: 1.6, margin: [5, 6, 5, 6] });
  text(s, bullets([
    "Made force necessary: object hidden in the hand, unknown mass (×0.6-1.6) and friction, fragile objects, tray height ±5 cm with 3 cm camera error",
    "Residual control: the policy sets pace, a bounded correction (±7 cm) and the grip along a scripted path; free Cartesian control learned nothing (0 of 15 runs)",
    "Robots: ViperX 300 s + gripper, UR5e + LEAP hand, ViperX 300 s + LEAP hand; PPO, 3 seeds per cell, 150 fixed evaluation episodes",
  ]), { x: 0.6, y: 5.0, w: 12.1, h: 1.8, fontSize: 14 });

  s = content("RL: GRASP AND PLACE", "The gripper needs no force; the UR5e hand does", "RL");
  await image(s, P("report", "figures", "fig_rl_matrix.png"), 0.6, 1.5, 7.6, 3.4, "final grasp matrix");
  text(s, bullets([
    "Gripper: all 15 runs learn; placed blind 0.56, svc 0.57, oracle 0.49, current 0.57. Its servo gives 2-4 N whatever the command: little grip to regulate",
    "UR5e + LEAP: blind never learns (0 of 3); 4 of 11 force-channel seeds do (current 2/3, svc_basic 1/2, oracle 1/3)",
    "ViperX + LEAP: again blind 0 of 3; force channels 5 of 10 (oracle 2/3, svc 1/2, svc_basic 1/2, current 1/3)",
    "Improved svc fails on the UR5e (0/3); a guarded bias fit did not fix it",
  ]), { x: 8.5, y: 1.6, w: 4.2, h: 3.45, fontSize: 12 });
  card(s, 0.6, 5.15, 12.1, 1.55, "masking card", "dark");
  stat(s, 0.9, 5.25, 3.0, "0.37-0.59 → ≤ 0.16", "", "mask stat", { light: true, size: 24 });
  text(s, "Mask the force input on the same 150 episodes: every UR5e-hand policy that learned collapses (McNemar p < 1e-15 each). "
    + "Current-based channels are relied on exactly as the ideal tactile oracle is.", { x: 4.3, y: 5.15, w: 8.2, h: 1.55, fontSize: 14, color: C.background1, valign: "middle" });

  s = content("RL: GRASP AND PLACE", "Policies in action", "RL");
  await video(s, "rl_grasp_vx300s_svc_placed", 0.6, 1.5, 3.95, 2.24, "ViperX, svc: placed");
  await video(s, "rl_grasp_ur5e_leap_current_placed", 4.68, 1.5, 3.95, 2.24, "UR5e + LEAP, current: placed");
  await video(s, "rl_grasp_ur5e_leap_blind_timeout", 8.75, 1.5, 3.95, 2.24, "UR5e + LEAP, blind: never grasps (timeout)");
  await video(s, "rl_grasp_ur5e_leap_current_force_masked", 0.6, 4.35, 8.1, 2.24, "Same current policy, as trained (left) and with its force input masked (right)", { align: "left" });
  text(s, "Fixed evaluation seeds, deterministic actions, 20 frames per second (real time).", { x: 9.0, y: 4.35, w: 3.7, h: 1.2, fontSize: 13, color: C.text2 });

  // ------------------------------------------------------------------ weight sort
  const ws = weightSort();
  s = content("RL: WEIGHT SORTING", "Only the felt weight decides the tray", "RL");
  {
    const order = [["blind", "blind"], ["current", "current"], ["cat", "CaT style"], ["svc_basic", "svc basic"], ["svc", "svc (ours)"], ["svc_h10", "svc + history"], ["oracle", "oracle"], ["oracle_plus", "oracle + mass"]];
    const vals = order.map(([k]) => (ws[k].n ? mean(ws[k].placed) : 0));
    s.addChart(pres.charts.BAR, [{ name: "placed on the right tray", labels: order.map((o) => o[1]), values: vals }], chartBase({
      x: 0.6, y: 1.55, w: 7.0, h: 4.0, barDir: "col", chartColors: order.map(([k]) => (k === "svc" ? HEX.dk1 : k === "oracle_plus" ? GRAY.g1 : GRAY.g2)),
      valAxisMinVal: 0, valAxisMaxVal: 0.6, valAxisMajorUnit: 0.1, title: "ViperX gripper: placed on the right tray, mean of 3 seeds", catAxisLabelFontSize: 10, barGapWidthPct: 55,
    }));
    const acc = (k) => { const a = ws[k].acc; if (!a.length) return "-"; const lo = fmt(Math.min(...a)), hi = fmt(Math.max(...a)); return lo === hi ? `${lo} (1 seed)` : `${lo}-${hi}`; };
    table(s, ["", "blind", "CaT style", "svc", "oracle", "oracle + mass"],
      [["right tray, of objects put down", acc("blind"), acc("cat"), acc("svc"), acc("oracle"), acc("oracle_plus")]],
      { x: 0.6, y: 5.75, w: 7.0, fontSize: 11, colW: [2.2, 0.9, 1.0, 0.9, 0.9, 1.1] });
    await video(s, "ws_vx300s_svc_placed", 7.95, 1.55, 4.75, 1.6, "svc: light ball to the near tray", { align: "left" });
    await video(s, "ws_vx300s_svc_placed_force", 7.95, 3.5, 4.75, 1.6, "what the svc policy feels: Fz at the grasp point vs truth", { align: "left" });
    text(s, `svc ${fmt(mean(ws.svc.placed))} vs blind ${fmt(mean(ws.blind.placed))}; it ties the oracle with true mass (${fmt(mean(ws.oracle_plus.placed))}). `
      + "The CaT-style input and raw current time out on 2 of 3 seeds.", { x: 7.95, y: 5.85, w: 4.75, h: 0.9, fontSize: 12, color: C.text2 });
  }
  s.addNotes("Read from data/rl_tasks/weight_sort/vx300s/<obs>-residualgripperTrue_s<k>/eval.json (150 episodes each). Bootstrap svc vs blind on placed: +0.26 [0.14, 0.37]. "
    + "The plain oracle has wrench and tactile but no mass feature, and fails like blind: sorting needs the mass, which svc estimates during the carry. "
    + "On the LEAP hands no observation set learned weight sorting yet (0 placed).");

  // ------------------------------------------------------------------ OOD masses
  s = content("RL: WEIGHT SORTING", "The physical mass estimate extrapolates beyond training", "RL");
  {
    const sets = [["train", "masses as in training"], ["light_lighter", "light objects lighter than ever seen"], ["heavy_heavier", "heavy objects heavier than ever seen"], ["gap_narrow", "light and heavy closer together"]];
    const row = (k) => sets.map(([c]) => {
      const a = ws[k].ood.map((o) => (o[c] ? o[c].tray_acc : null)).filter((x) => x !== null && !Number.isNaN(x));
      return a.length ? `${fmt(Math.min(...a))}-${fmt(Math.max(...a))}` : "-";
    });
    table(s, ["right tray, of objects put down (3 seeds)", ...sets.map((x) => x[1])],
      [["svc (ours)", ...row("svc")], ["blind", ...row("blind")], ["oracle (no mass feature)", ...row("oracle")]],
      { emph: [0], fontSize: 13, colW: [3.1, 2.25, 2.25, 2.25, 2.25], y: 1.6 });
    stat(s, 0.6, 3.6, 5.8, "0.94-1.00", "svc tray accuracy on masses outside the training range: it reads a physical quantity, not a learned pattern", "ood stat", { lh: 0.8 });
    text(s, bullets(["Only a narrower light/heavy gap costs accuracy (0.77-0.80): the classes are physically harder to tell apart",
      "Current as Touch reports 41.7 % stable grasps at its out-of-range 350 g load (different robot and task, for scale)"]),
    { x: 0.6, y: 5.1, w: 5.8, h: 1.6, fontSize: 13, color: C.text2 });
    await video(s, "ws_vx300s_blind_wrong_tray", 6.9, 3.6, 5.8, 2.6, "blind: puts the light ball on the far (wrong) tray", { align: "left" });
  }
  s.addNotes("eval_ood_mass.json per run (100 episodes per condition). Conditions from svc/rl/eval_ood_mass.py.");

  // ------------------------------------------------------------------ svc channel improvements
  s = content("RL: FORCE CHANNEL", "Five improvements to the force-from-current channel", "RL");
  {
    const imp = [["Payload compensation", "mass held during the carry; contact-only wrench W − mg"], ["Pose-dependent bias fit", "least squares on contact-free steps, subtracted"],
      ["Fast contact onset", "high-passed observer state: touchdown 1 → 0 steps late"], ["Confidence", "P(contact) from χ² vs calibrated noise; AUC 0.93-0.97"],
      ["Grip calibration", "tested, off: it raised the grip error on both hands"]];
    imp.forEach(([h, b], i) => {
      const y = 1.6 + i * 0.98;
      s.addShape(pres.shapes.OVAL, { x: 0.6, y, w: 0.5, h: 0.5, fill: { color: i === 4 ? HEX.lt1 : HEX.dk1 }, line: { color: HEX.dk1, width: 1 }, objectName: "imp num " + i });
      text(s, String(i + 1), { x: 0.6, y, w: 0.5, h: 0.5, fontSize: 14, bold: true, color: i === 4 ? C.text1 : C.background1, align: "center", valign: "middle" });
      text(s, h, { x: 1.3, y: y - 0.04, w: 4.6, h: 0.35, fontSize: 15, bold: true });
      text(s, b, { x: 1.3, y: y + 0.31, w: 4.6, h: 0.5, fontSize: 12, color: C.text2 });
    });
    table(s, ["robot", "wrench error, free [N]", "payload error", "contact-only carry [N]"],
      [["ViperX 300 s", "1.65 → 0.58", "38 → 13 %", "1.27 → 0.95"], ["UR5e + LEAP", "5.6 → 3.5", "39 → 15 %", "5.8 → 4.2"], ["ViperX + LEAP", "4.4 → 1.8", "32 → 23 %", "4.9 → 4.4"]],
      { x: 6.3, y: 1.6, w: 6.4, fontSize: 13, colW: [1.6, 1.7, 1.4, 1.7] });
    text(s, "Basic → improved channel, scripted pick-and-place replays with identical physics for every variant (medians). Every variant and ablation is logged; removing the bias fit or the payload removal is worse on every robot.",
      { x: 6.3, y: 3.55, w: 6.4, h: 1.2, fontSize: 12, color: C.text2 });
    await video(s, "rl_grasp_vx300s_svc_force", 6.3, 4.75, 3.6, 2.0, null, { align: "left" });
    text(s, "Grasp policy's force channel vs the truth, synced with the episode", { x: 10.05, y: 4.85, w: 2.65, h: 1.2, fontSize: 12, color: C.text2 });
  }

  // ================================================================== novelty summary
  // ------------------------------------------------------------------ RL scope (v3)
  s = content("RL: HOW FAR THIS GOES", "Re-checked with a fixed reset; it needs the scripted reach", "RL");
  {
    card(s, 0.6, 1.6, 5.9, 5.1, "reeval card", "light");
    stat(s, 0.9, 1.8, 5.3, "no change", "all 94 runs re-evaluated with the scene a function of the episode seed alone (150 episodes each)", "reeval stat", { lh: 0.7 });
    table(s, ["weight sort, ViperX", "original", "fixed reset"],
      [["svc", "0.43", "0.39 (tray acc. 0.96)"], ["oracle + mass", "0.43", "0.38 (0.96)"], ["blind", "0.17", "0.18 (0.56)"],
       ["grasp, ViperX, all sets", "0.49-0.57", "0.48-0.55"], ["grasp, both hands, blind", "0", "0"]],
      { x: 0.9, y: 3.35, w: 5.3, fontSize: 12, colW: [2.2, 1.1, 2.0], emph: [0] });
    card(s, 6.8, 1.6, 5.9, 5.1, "cold card", "dark");
    stat(s, 7.1, 1.8, 5.3, "0 everywhere", "started cold at the ready pose, with no scripted approach and no tare", "cold stat", { light: true, lh: 0.7 });
    text(s, bullets([
      "Residual policies time out: the scripted plan is their base controller",
      "Hand policies lose or never reach the object",
      "So the RL claim is about the force-dependent part (grip, carry, sort) on top of a scripted reach",
    ], { color: C.background1 }), { x: 7.1, y: 3.4, w: 5.3, h: 3.1, fontSize: 15 });
  }
  s.addNotes("svc/rl/eval_v2.py; report/review/reeval_v2_table.json; audit section 11 (11-18 22:40). The deterministic reset fixes audit flaw F4.");

  divider("PART 5", "What is new, and is it ready for a real robot?", "Novelty against related work, sim-to-real readiness, limitations", "Sim to real");
  s = content("NOVELTY", "What SVC shows that related work does not", "Sim to real");
  {
    const claims = [
      ["A physical contact estimate from current alone", "Which finger, where (19-40 mm on detected contacts; 9.7-21.5 mm with the camera), how hard, how sure, and where contact is identifiable at all (Cramér-Rao map). Competitors give contact yes/no (CoPRE), an end-effector force (FACTR 2) or a learned compliance target (CaT)."],
      ["One picture, any sensor", "A policy trained on current-based contact runs unchanged on perfect contact (−0.003) and beats a policy trained on perfect contact (+0.107). Visible Touch and TAP-VLA need their tactile sensor at train and test time; TactX needs paired data."],
      ["Physical quantities extrapolate", "Under the same PPO, the current-based mass sorts weights at 0.96 tray accuracy and holds 0.94-1.00 on unseen masses; the CaT-style raw-current input sorts at chance (0.50) or times out."],
    ];
    claims.forEach(([h, b], i) => {
      const y = 1.6 + i * 1.72;
      card(s, 0.6, y, 12.1, 1.55, "claim card " + i, i === 1 ? "dark" : "light");
      text(s, String(i + 1), { x: 0.85, y, w: 0.6, h: 1.55, fontSize: 36, bold: true, color: i === 1 ? C.background1 : C.text1, valign: "middle", fontFace: THEME.headFontFace });
      text(s, [{ text: h, options: { bold: true, fontSize: 19, breakLine: true } }, { text: b, options: { fontSize: 15 } }],
        { x: 1.6, y, w: 10.9, h: 1.55, color: i === 1 ? C.background1 : C.text1, valign: "middle" });
    });
  }

  // ------------------------------------------------------------------ sim2real readiness
  s = content("SIM TO REAL", "Why SVC is ready for a real robot", "Sim to real");
  {
    const cards = [
      ["plug", "Only what servos report", "Present current, position and velocity: Dynamixel X-series and UR arms already report them. No new sensors or wiring."],
      ["atom", "Physics, not a sim-trained net", "Momentum observer and friction-cone model; the learned term is off, so nothing is fitted to simulator quirks."],
      ["sync", "Adapts online", "Friction identified during free motion, pose-dependent bias fit, payload tare in the carry pose."],
      ["flask", "Realism measured", "Datasheet servo model, quantisation, noise, randomised friction / damping / mass / kₜ, and real-bus effects one at a time (Wave A)."],
      ["ruler", "Short calibration per robot", "Noise level from 50 calibration episodes; WidowX 250 s transferred with only that recalibration (F1 0.72-0.78)."],
      ["image", "Sensor-agnostic interface", "The policy reads a picture, not a sensor: trained on current, it keeps 0.911 with perfect contact (in simulation)."],
    ];
    cards.forEach(([k, h, b], i) => {
      const x = 0.6 + (i % 3) * 4.1, y = 1.6 + Math.floor(i / 3) * 2.6;
      card(s, x, y, 3.9, 2.4, "s2r card " + i, "light");
      circleIcon(s, k, x + 0.25, y + 0.25, 0.6, "s2r " + h);
      text(s, h, { x: x + 1.0, y: y + 0.25, w: 2.75, h: 0.6, fontSize: 16, bold: true, valign: "middle" });
      text(s, b, { x: x + 0.25, y: y + 1.0, w: 3.45, h: 1.3, fontSize: 14, color: C.text2 });
    });
  }
  s.addNotes("Dynamixel X-series servos (ViperX, WidowX, LEAP) expose a Present Current register; UR arms report joint currents. "
    + "Wave A shows which real-bus effects matter (current offset, load-dependent gear friction) and which do not (lag, stale reads, k_t drift, encoder offsets).");

  s = content("SIM TO REAL", "Known gaps, and the hardware validation plan", "Sim to real");
  {
    card(s, 0.6, 1.6, 5.7, 5.1, "gaps card", "light");
    text(s, [{ text: "Gaps to close on hardware", options: { bold: true, fontSize: 16, breakLine: true } },
      ...bullets([
        "Current offset (5 mA) and load-dependent gear friction hurt: palm false alarms up to 11.9 % with all effects; fix: online bias estimation in free motion",
        "Not modelled: backlash, cable forces, the real current-sensing bandwidth",
        "Uncertainty is overconfident: the 90 % region covers the truth 70-80 % of the time (conformal calibration)",
        "Palms, upper arms and saturated motors stay blind: an observability limit, not a tuning issue",
      ], { fontSize: 15, paraSpaceAfter: 10 })], { x: 0.85, y: 1.8, w: 5.2, h: 4.8 });
    text(s, "Hardware plan: ViperX 300 s", { x: 6.7, y: 1.6, w: 6.0, h: 0.4, fontSize: 16, bold: true });
    const steps = ["Log present current, position and velocity at the control rate over the servo bus",
      "5-minute free-motion recording: friction, bias and noise level",
      "Press tests against a force gauge at marked points: detection, location, force",
      "Weigh known masses: the software F/T sensor",
      "Draw the overlay on the wrist camera and run an imitation policy",
      "Run the weight-sort policy with domain randomisation; fine-tune if needed"];
    steps.forEach((t, i) => {
      const y = 2.15 + i * 0.75;
      s.addShape(pres.shapes.OVAL, { x: 6.7, y, w: 0.45, h: 0.45, fill: { color: HEX.dk1 }, line: { color: HEX.dk1, width: 0 }, objectName: "hw step " + i });
      text(s, String(i + 1), { x: 6.7, y, w: 0.45, h: 0.45, fontSize: 13, bold: true, color: C.background1, align: "center", valign: "middle" });
      text(s, t, { x: 7.35, y: y - 0.02, w: 5.35, h: 0.6, fontSize: 14, valign: "middle" });
    });
  }
  s.addNotes("Hardware advantage to state: the same arm gains touch with no sensor cost and no wiring, and any image policy can use it.");

  // ================================================================== wrap-up
  pres.addSection({ title: "Wrap-up" });
  s = content("HONESTY", "Limitations", "Wrap-up");
  text(s, bullets([
    "Simulation only: datasheet servo model, domain randomisation and measured bus effects, but no hardware result yet",
    "Imitation evidence on one suite and one architecture (LIBERO-Object, BC-Transformer), with high seed variance",
    "RL starts from a scripted reach: from a cold start no policy completes any task",
    "RL on the LEAP hands is seed-fragile; the improved svc channel fails on the UR5e, and a guard did not fix it; nothing learned weight sorting or wiping on the hands",
    "The gripper task needs no force at all: blind ties every force channel there",
    "Perfect contact trained worse because it draws the hand: shown on the fingers only it matches SVC, but on 5 seeds (p = 0.044)",
    "The ‘load friction’ realism option was not active in the RL environments (only in the estimator benchmark), so RL realism results exclude gear friction",
    "Fusion numbers are upper bounds: exact obstacle geometry, no occlusion",
  ]), { x: 0.6, y: 1.6, w: 12.1, h: 5.2, fontSize: 16, paraSpaceAfter: 9 });

  s = content("NEXT", "What still needs improvement", "Wrap-up");
  table(s, ["priority", "what", "why it matters", "cost"],
    [
      ["1", "Validate on a real ViperX 300 s (plan on the previous slide)", "turns every simulation claim into a hardware claim", "1-2 weeks with the robot"],
      ["2", "Learn the approach too, not only the force part", "every RL result sits on a scripted reach; from a cold start nothing completes", "several GPU batches"],
      ["3", "Calibrated uncertainty (conformal)", "the drawn ellipse should cover the truth 90 % of the time, not 70-80 %", "CPU, 1-2 days"],
      ["4", "A second imitation policy (ACT or diffusion) and suite", "shows the overlay is not specific to BC-Transformer", "2-3 GPU days"],
      ["5", "Noise model v2 with realistic runs of misses", "tests whether error timing explains why perfect-trained policies drop on SVC", "1 GPU batch (~7 h)"],
      ["6", "Find why one UR5e replay diverges, then retry svc on the hands", "a guarded bias fit did not fix it; the hands are where force matters", "CPU, then 2-3 GPU batches"],
    ], { fontSize: 15, colW: [0.9, 4.4, 4.5, 2.3], y: 1.6, margin: [7, 6, 7, 6] });
  s.addNotes("Items 2-6 are software and can run on the cluster; item 1 needs the robot. Done since v2: oracle controls, deterministic RL re-evaluation, sensitivity sweep, learned baseline, guarded UR5e channel (no gain).");

  s = pres.addSlide({ masterName: "Mono Section", sectionTitle: "Wrap-up" });
  s.addText("CONCLUSION", { placeholder: "kicker" });
  s.addText("Current can be the robot's touch", { placeholder: "title" });
  s.addText([
    { text: "Contact located from current alone on three embodiments (F1 up to 0.96, 19-40 mm).", options: { bullet: true, breakLine: true } },
    { text: "Drawn into the image it lifts an imitation policy from 0.72 to 0.91, as well as perfect contact drawn the same way, and the same weights run on perfect contact unchanged.", options: { bullet: true, breakLine: true } },
    { text: "As a software F/T sensor it weighs objects to 17-70 g, and RL uses it to sort by weight on top of a scripted reach (0.43 vs 0.17 blind, tray accuracy 0.96).", options: { bullet: true } },
  ], { placeholder: "body" });

  s = pres.addSlide({ masterName: "Mono Title", sectionTitle: "Wrap-up" });
  s.addText("Thank you. Questions?", { placeholder: "title" });
  s.addText("Report: report/main_v3.tex  ·  Paper: report/paper/paper_v3.tex  ·  Full results deck: report/slides/SVC_final_v3.pptx  ·  Videos: report/media/", { placeholder: "body" });

  // ================================================================== appendix
  pres.addSection({ title: "Appendix" });
  s = content("APPENDIX", "LIBERO-Object per seed (5 seeds, 200 rollouts each)", "Appendix");
  table(s, ["condition", "s0", "s1", "s2", "s3", "s4", "mean"],
    [
      ["plain", "0.80", "0.70", "0.68", "0.57", "0.84", "0.719"], ["link markers", "0.50", "0.68", "0.78", "0.82", "0.80", "0.717"],
      ["current in state", "0.41", "0.88", "0.67", "0.72", "0.66", "0.670"], ["cmd-exec mismatch", "0.85", "0.87", "0.58", "0.57", "0.84", "0.745"],
      ["binary contact", "0.59", "0.91", "0.82", "0.76", "0.52", "0.719"], ["SVC point", "0.93", "0.94", "0.90", "0.88", "0.92", "0.914"],
      ["SVC posterior", "0.79", "0.89", "0.73", "0.87", "0.81", "0.819"], ["perfect contact (oracle)", "0.70", "0.93", "0.87", "0.76", "0.76", "0.804"],
    ], { emph: [5], fontSize: 15, colW: [3.1, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5], y: 1.6, margin: [5, 6, 5, 6] });

  s = content("APPENDIX", "RL: bootstrap intervals and the force-masking test", "Appendix");
  table(s, ["robot / observation (seeds)", "gain in placed vs blind", "gain in crushed"],
    [
      ["ViperX gripper / current (3)", "+0.02 [−0.07, 0.11]", "+0.02 [−0.06, 0.09]"], ["ViperX gripper / svc (3)", "+0.01 [−0.08, 0.10]", "+0.01 [−0.07, 0.09]"],
      ["ViperX gripper / oracle (3)", "−0.07 [−0.16, 0.03]", "+0.07 [−0.00, 0.14]"], ["UR5e + LEAP / current (3)", "+0.33 [0.00, 0.58]", "+0.11 [0.00, 0.20]"],
      ["UR5e + LEAP / svc_basic (2)", "+0.25 [0.00, 0.54]", "+0.08 [0.00, 0.19]"], ["UR5e + LEAP / oracle (3)", "+0.13 [0.00, 0.36]", "+0.05 [0.00, 0.13]"],
      ["weight sort, ViperX / svc (3)", "+0.26 [0.14, 0.37]", "-"],
    ], { fontSize: 15, colW: [4.3, 3.9, 3.9], y: 1.6, margin: [5, 6, 5, 6] });
  text(s, "Hierarchical bootstrap: resample seeds, then episodes (10 000 draws). Force masking re-runs the same 150 episodes with the force features set to their training mean.",
    { x: 0.6, y: 5.8, w: 12.1, h: 0.8, fontSize: 13, color: C.text2 });

  s = content("APPENDIX", "Estimator: hand-set constants, and a learned torque model", "Appendix");
  table(s, ["setting (one changed at a time)", "ViperX F1", "ViperX false al.", "LEAP F1", "LEAP false al."],
    [
      ["defaults (K 40, filter 25 ms, μ 0.6, 300 particles, 6 edges)", "0.598", "1.60 %", "0.945", "0.31 %"],
      ["K 20 / 80", "0.581 / 0.585", "1.72 / 2.43 %", "0.928 / 0.952", "0.48 / 0.26 %"],
      ["output filter 0 / 50 ms", "0.592 / 0.581", "1.66 / 1.71 %", "0.945 / 0.913", "0.31 / 0.63 %"],
      ["μ 0.4 / 0.8", "0.587 / 0.611", "1.68 / 1.50 %", "0.945 / 0.945", "0.31 / 0.31 %"],
      ["particles, cone edges, smoothing", "0.592-0.600", "1.59-1.62 %", "0.940-0.947", "0.30-0.35 %"],
    ], { emph: [0], fontSize: 13, colW: [4.9, 1.8, 1.8, 1.8, 1.8], y: 1.6, margin: [4, 6, 4, 6] });
  table(s, ["learned torque model (MLP, same 50 calibration episodes)", "residual noise", "contact AUC, observer", "contact AUC, learned"],
    [["ViperX 300 s", "2-4x the observer's", "0.958", "0.486 (chance)"], ["LEAP hand", "2-8x the observer's", "0.969", "0.988"]],
    { fontSize: 13, colW: [5.3, 2.4, 2.2, 2.2], y: 4.45, margin: [4, 6, 4, 6] });
  text(s, "F1 moves by at most 0.03: the results do not hinge on the hand-set constants. On the arm the physics model is irreplaceable; on light fingers a learned residual is a credible add-on.",
    { x: 0.6, y: 5.95, w: 12.1, h: 0.8, fontSize: 13, color: C.text2 });

  s = content("APPENDIX", "The RL journey: what failed and what fixed it", "Appendix");
  table(s, ["stage", "what happened", "fix"],
    [
      ["pilot 1", "nothing learned in 13-25 M steps (99 % timeouts): standing still was safest", "demonstration resets along the scripted plan"],
      ["pilots 2-5", "hands placed ≤ 1 %; free-space arm control was the bottleneck", "hands act residually on the scripted arm path"],
      ["matrix v1", "everything learned and blind = force (0.71-0.85): the task did not need force", "redesign: in-hand occlusion, unseen width, uncertain tray"],
      ["block A v1", "training success hid a missing grasp skill (0 placed from the full task in 11 of 14 runs)", "keep full-task episodes; charge for doing nothing"],
      ["pilot 8", "knocking the object off beat waiting (reward hacking)", "every failure pays the remaining time cost"],
      ["block A v2", "free gripper control learned only by luck (0 of 15)", "residual gripper control: all observation sets learn"],
    ], { fontSize: 15, colW: [1.6, 6.0, 4.5], y: 1.6, margin: [7, 6, 7, 6] });

  s = content("APPENDIX", "Where everything is", "Appendix");
  table(s, ["what", "where"],
    [
      ["estimator, simulation, rendering", "svc/estimator, svc/sim, svc/render"],
      ["cross-sensor and noise-matched tests", "svc/cross_eval.py, svc/train_xsensor.py, svc/data/noise_matched.py, analysis/xeval_table.py, analysis/nm_table.py"],
      ["RL tasks, svc channel, rewards", "svc/rl/{grasp_env, weight_sort_env, peg_env, wipe_env, svc_channel, rewards}.py"],
      ["RL runs", "data/rl, data/rl_tasks (config, progress, eval, checkpoints and media per run)"],
      ["this deck and its media", "report/slides/build_final_bw_deck_v3.js, report/media/ (analysis/deck_media.py, analysis/libero_overlay_video.py)"],
      ["report, paper, full deck, audit", "report/main_v3.tex, report/paper/paper_v3.tex, report/slides/SVC_final_v3.pptx, report/review/audit_2026-11-16.md"],
    ], { fontSize: 14, colW: [3.6, 8.5], y: 1.6, margin: [6, 6, 6, 6] });

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
}

main().catch((e) => { console.error(e); process.exit(1); });

// SVC final presentation (PowerPoint): the whole project, from motivation to the RL sensor-replacement study.
//   SP=<scratchpad>; NODE_PATH=$SP/deck/node_modules APPLY_THEME=<pptx skill>/scripts/apply_theme.js \
//     node report/slides/build_final_deck.js
// v3 (2026-11-19): SVC_final_v2 plus the final results (oracle controls, sensitivity, learned baseline, guarded
// channel, deterministic re-evaluation, cold start, ViperX+LEAP); writes report/slides/SVC_final_v3.pptx.
// v2 (2026-11-16): SVC_final.pptx plus the results after 11-13 and the audit; built from build_final_deck_v2.js. Writes report/slides/SVC_final_v2.pptx. Numbers are read at build time from the project's own files where they
// exist (data/rl*/**/progress.csv, eval.json, data/svc_plus/*.json, data/rl_tasks/rule_baselines.json); the rest
// are copied from report/generated/*.tex and the report text. Rebuild after every stage: it is the living deck.
// Content is deliberately complete ("dump everything"); trim for the talk later.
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
const OUT = path.join(__dirname, "SVC_final_v3.pptx");

const THEME = {
  name: "SVC Copper",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2430", lt1: "FFFFFF", dk2: "3A4656", lt2: "EEF2F6",
    accent1: "D9692A", accent2: "1F8A8A", accent3: "6B7A90", accent4: "E3A21A",
    accent5: "C4453A", accent6: "3E9D5B", hlink: "1F8A8A", folHlink: "6B7A90",
  },
};
const HEX = THEME.colors;
// observation-set colours (same as the RL figures): blind grey, svc teal, oracle amber, current green, svc_basic slate
const OBSC = { blind: "8A8A85", svc: HEX.accent2, svc_basic: HEX.accent3, oracle: HEX.accent4, current: HEX.accent6 };

// ------------------------------------------------------------------ data readers
// Python writes NaN / Infinity, which JSON.parse rejects
const readJSON = (f) => { try { return JSON.parse(fs.readFileSync(P(f), "utf8").replace(/\bNaN\b|-?\bInfinity\b/g, "null")); } catch (e) { return null; } };
function readCSV(f) {
  try {
    const lines = fs.readFileSync(P(f), "utf8").trim().split("\n");
    const head = lines[0].split(",");
    return lines.slice(1).map((l) => Object.fromEntries(l.split(",").map((v, i) => [head[i], parseFloat(v)])));
  } catch (e) { return null; }
}
const fmt = (x, d = 2) => (x === undefined || x === null || Number.isNaN(x) ? "-" : Number(x).toFixed(d));

async function icon(Icon, color, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Icon, { color: "#" + color, size }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

const ABLATION_BULLETS = [
  "Bootstrap (seeds, then episodes): gripper gains all contain 0; UR5e hand gains +0.33 / +0.25 but reach 0 with 3 seeds",
  "Masking force on the same 150 episodes: all 4 UR5e hand policies that learned collapse, 0.37-0.59 -> <= 0.16 placed (McNemar p < 1e-15 each)",
  "Current-based channels are relied on exactly as the tactile oracle is",
  "Gripper policies lose 0.10-0.21 when masked, yet blind reaches the same: force is a cue they lean on, not information they need",
];

async function main() {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE";
  pres.title = "SVC - Sensorless Visible Contact: final presentation";
  pres.author = "BTP, IIT Dharwad";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;

  // ------------------------------------------------------------------ layouts
  pres.defineSlideMaster({
    title: "SVC Title", background: { color: C.text1 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.5, fontSize: 44, bold: true,
        color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.65, w: 11.0, h: 1.2, fontSize: 20,
        color: C.background2, valign: "top", align: "left", margin: 0 }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "SVC Section", background: { color: C.text1 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.6, w: 11.7, h: 1.2, fontSize: 40, bold: true,
        color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.95, w: 11.0, h: 1.6, fontSize: 20,
        color: C.background2, valign: "top", align: "left", margin: 0 }, text: "" } },
    ],
    slideNumber: { x: 12.4, y: 6.95, w: 0.6, h: 0.35, fontSize: 10, color: C.background2, align: "right" },
  });
  pres.defineSlideMaster({
    title: "SVC Content", background: { color: C.background1 },
    margin: [0.5, 0.6, 0.6, 0.6],
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontSize: 30, bold: true,
        color: C.text1, valign: "middle", align: "left", margin: 0 }, text: "" } },
      { text: { text: "SVC  |  BTP final presentation", options: { x: 0.6, y: 6.95, w: 6, h: 0.35, fontSize: 10,
        color: C.accent3, margin: 0 } } },
    ],
    slideNumber: { x: 12.1, y: 6.95, w: 0.6, h: 0.35, fontSize: 10, color: C.accent3, align: "right" },
  });

  // ------------------------------------------------------------------ helpers
  const ic = {};
  for (const [k, I] of [
    ["eye", fa.FaEyeSlash], ["money", fa.FaHandHoldingUsd], ["bolt", fa.FaBolt], ["cogs", fa.FaCogs],
    ["cross", fa.FaCrosshairs], ["cam", fa.FaCamera], ["robot", fa.FaRobot], ["check", fa.FaCheck],
    ["times", fa.FaTimes], ["wrench", fa.FaWrench], ["chart", fa.FaChartBar], ["layer", fa.FaLayerGroup],
    ["wave", fa.FaWaveSquare], ["brain", fa.FaBrain], ["flag", fa.FaFlagCheckered], ["db", fa.FaDatabase],
    ["hand", fa.FaHandPaper], ["dice", fa.FaDice], ["weight", fa.FaWeightHanging], ["bug", fa.FaBug],
    ["lightbulb", fa.FaLightbulb], ["route", fa.FaRoute], ["balance", fa.FaBalanceScale], ["broom", fa.FaBroom],
    ["plug", fa.FaPlug], ["server", fa.FaServer], ["eyeopen", fa.FaEye], ["tools", fa.FaTools], ["hourglass", fa.FaHourglassHalf],
  ]) ic[k] = await icon(I, HEX.lt1);

  const circleIcon = (s, key, x, y, d, color, name) => {
    s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color }, line: { color, width: 0 }, objectName: name + " circle" });
    const p = d * 0.25;
    s.addImage({ data: ic[key], x: x + p, y: y + p, w: d - 2 * p, h: d - 2 * p, objectName: name + " icon" });
  };
  const card = (s, x, y, w, h, name, fill = C.background2) =>
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill },
      line: { color: fill, width: 0 }, objectName: name });
  const text = (s, t, o) => s.addText(t, Object.assign({ isTextBox: true, margin: 0, fontSize: 14, color: C.text1, valign: "top" }, o));
  const bullets = (items, o = {}) => items.map((t, i) => ({ text: t, options: Object.assign({ bullet: true, breakLine: i < items.length - 1 }, o) }));
  const content = (title, section) => {
    const s = pres.addSlide({ masterName: "SVC Content", sectionTitle: section });
    s.addText(title, { placeholder: "title" });
    return s;
  };
  const divider = (title, body, section) => {
    pres.addSection({ title: section });
    const s = pres.addSlide({ masterName: "SVC Section", sectionTitle: section });
    s.addText(title, { placeholder: "title" });
    if (body) s.addText(body, { placeholder: "body" });
    return s;
  };
  const sizes = {};
  async function imgSize(f) {
    if (!sizes[f]) { const m = await sharp(f).metadata(); sizes[f] = [m.width, m.height]; }
    return sizes[f];
  }
  async function fitImage(s, file, x, y, maxW, maxH, name) {
    if (!fs.existsSync(file)) {
      card(s, x, y, maxW, maxH, name + " (missing)");
      text(s, "figure not generated yet: " + path.relative(ROOT, file), { x: x + 0.3, y: y + maxH / 2 - 0.2, w: maxW - 0.6, h: 0.4, fontSize: 12, color: C.accent3, align: "center" });
      return;
    }
    const [pw, ph] = await imgSize(file);
    const r = pw / ph;
    let w = maxW, h = maxW / r;
    if (h > maxH) { h = maxH; w = maxH * r; }
    s.addImage({ path: file, x: x + (maxW - w) / 2, y, w, h, altText: name, objectName: name });
  }
  const chartText = () => ({ catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 11, valAxisLabelFontSize: 10, dataLabelFontSize: 10, catAxisLabelColor: HEX.dk2,
    valAxisLabelColor: HEX.accent3, dataLabelColor: HEX.dk1, valGridLine: { color: "DCE2EA", size: 0.5 },
    catGridLine: { style: "none" }, titleFontFace: "+mn-lt", titleFontSize: 13, titleColor: HEX.dk1,
    legendFontFace: "+mn-lt", legendFontSize: 10 });
  const table = (s, rows, o) => {
    const hdr = rows[0].map((t) => ({ text: t, options: { bold: true, color: HEX.lt1, fill: { color: HEX.dk2 } } }));
    const body = rows.slice(1).map((r, i) => r.map((t) => ({ text: String(t), options: { fill: { color: i % 2 ? "F6F8FA" : HEX.lt1 } } })));
    s.addTable([hdr, ...body], Object.assign({ fontSize: 11, color: HEX.dk1, border: { type: "solid", color: "DCE2EA", pt: 0.5 },
      margin: 0.05, valign: "middle", fontFace: "Calibri" }, o));
  };
  const lineChart = (s, series, o) => {
    if (!series.length) { text(s, "no data yet", Object.assign({ fontSize: 12, color: C.accent3 }, o)); return; }
    const labels = series[0].labels;
    s.addChart(pres.charts.LINE, series.map((x) => ({ name: x.name, labels, values: x.values })), Object.assign({
      showLegend: true, legendPos: "b", lineSize: 2, lineDataSymbol: "none", valAxisMinVal: 0, valAxisMaxVal: 1,
      chartColors: series.map((x) => x.color), showTitle: true }, chartText(), o));
  };
  // a learning curve per run (share of training episodes with the success outcome), aligned on common step labels
  function curves(runs, key, every = 1) {
    const data = runs.map(([name, f, color]) => [name, readCSV(f), color]).filter(([, d]) => d && d.length > 1);
    if (!data.length) return [];
    const n = Math.min(...data.map(([, d]) => d.length));
    return data.map(([name, d, color]) => ({
      name, color, labels: d.slice(0, n).filter((_, i) => i % every === 0).map((r) => (r.steps / 1e6).toFixed(1)),
      values: d.slice(0, n).filter((_, i) => i % every === 0).map((r) => r[key]),
    }));
  }
  const notes = (s, t) => s.addNotes(t);

  // ================================================================== INTRODUCTION
  pres.addSection({ title: "Introduction" });
  let s = pres.addSlide({ masterName: "SVC Title", sectionTitle: "Introduction" });
  s.addText("SVC: Sensorless Visible Contact", { placeholder: "title" });
  s.addText("Feeling contact through servo current: estimation, visible overlays for policies, a software F/T sensor, and reinforcement learning without tactile or force sensors",
    { placeholder: "body" });
  text(s, "B.Tech Project, IIT Dharwad  |  Final presentation  |  Simulation study (MuJoCo), November 2026",
    { x: 0.8, y: 6.3, w: 11, h: 0.4, fontSize: 14, color: C.accent3 });
  [["bolt", HEX.accent1, "servo current"], ["cross", HEX.accent2, "contact estimate"], ["cam", HEX.accent4, "drawn into the image"], ["brain", HEX.accent6, "used by RL"]]
    .forEach(([k, col, lab], i) => {
      circleIcon(s, k, 0.8 + i * 2.2, 5.0, 0.7, col, "motif " + lab);
      text(s, lab, { x: 0.8 + i * 2.2 - 0.35, y: 5.75, w: 1.4, h: 0.35, fontSize: 12, color: C.background2, align: "center" });
    });
  notes(s, "One sentence: SVC turns the current every Dynamixel servo already reports into a contact estimate (which finger or jaw, where, how hard, how sure), draws it into the camera image so an unmodified visuomotor policy can see touch, turns it into a software force/torque sensor, and tests whether reinforcement learning can use it in place of expensive F/T and tactile sensors. Everything is in simulation (MuJoCo) with a datasheet servo model and domain randomisation.");

  s = content("Contact decides manipulation, but cameras cannot see it", "Introduction");
  [["eye", HEX.accent5, "Hidden", "Contact happens behind the object, under a fingertip, or across a gap of a few millimetres."],
   ["money", HEX.accent3, "Costly to sense", "Tactile skins and wrist force/torque sensors are expensive, fragile and add wiring; most low-cost arms (ViperX, ALOHA, LEAP hand) have neither."],
   ["bolt", HEX.accent1, "Already measured", "Every Dynamixel servo reports its present current, and current is torque: the robot already feels the contact."]]
    .forEach(([k, col, head, body], i) => {
      const x = 0.6 + i * 4.1;
      card(s, x, 1.6, 3.8, 3.4, "problem card " + head);
      circleIcon(s, k, x + 0.35, 1.95, 0.85, col, "problem " + head);
      text(s, head, { x: x + 0.35, y: 3.0, w: 3.1, h: 0.5, fontSize: 20, bold: true, fontFace: THEME.headFontFace });
      text(s, body, { x: x + 0.35, y: 3.6, w: 3.1, h: 1.35, fontSize: 15, color: C.text2 });
    });
  text(s, "Can the servo bus be the robot's sense of touch, and can a learned policy use it instead of F/T and tactile sensors?",
    { x: 0.6, y: 5.35, w: 12.1, h: 0.8, fontSize: 19, italic: true, color: C.accent1 });
  notes(s, "Motivation. Imitation-learned visuomotor policies (BC-Transformer, ACT, Diffusion Policy) map images and joint state to actions. Contact is the moment manipulation succeeds or fails, but in an image it is nearly invisible. Tactile sensors and wrist F/T sensors measure it but cost hundreds to thousands of dollars per robot and break. The servo current is free and already on the bus.");

  s = content("Ideology: a different approach to touch", "Introduction");
  const prin = [
    ["plug", "Sensorless", "Only what a commodity servo bus reports: current, position, velocity. No skin, no F/T, no joint torque sensors."],
    ["cogs", "Physics first, learning second", "Model-based observer + Bayesian inference; a learned term stays off until it beats physics on a clean split (it does not yet)."],
    ["balance", "Honest uncertainty", "Contact is not always identifiable from joint torque: the Cramer-Rao bound says where; the overlay shows uncertainty, not a false point."],
    ["cam", "The image as the interface", "Drawing contact into pixels lets any image policy use it without architectural change, and humans can inspect it."],
    ["chart", "Measure the gap", "Compare against perfect information (oracle): how much of the oracle's benefit does the sensorless signal recover?"],
    ["robot", "Sim with real-servo realism", "Datasheet servo model, quantisation, noise, domain randomisation, real-bus effects (Wave A): the sim-to-real gap is measured, not assumed away."],
  ];
  prin.forEach(([k, head, body], i) => {
    const x = 0.6 + (i % 3) * 4.1, y = 1.45 + Math.floor(i / 3) * 2.65;
    card(s, x, y, 3.8, 2.45, "principle " + head);
    circleIcon(s, k, x + 0.25, y + 0.25, 0.65, i % 2 ? HEX.accent2 : HEX.accent1, "principle " + head);
    text(s, head, { x: x + 1.05, y: y + 0.3, w: 2.6, h: 0.6, fontSize: 16, bold: true, valign: "middle" });
    text(s, body, { x: x + 0.25, y: y + 1.05, w: 3.35, h: 1.3, fontSize: 13, color: C.text2 });
  });
  notes(s, "Why this is a different approach: the usual answer to 'the robot needs touch' is to add hardware (GelSight, skins, ATI F/T) or to learn force from vision. SVC instead reads the torque the motors already apply, explains away the robot's own dynamics and friction, and treats the remainder as a measurement with a calibrated uncertainty. Then the same signal is used three ways: drawn into images for imitation policies, as a software F/T sensor, and as an RL observation replacing F/T + tactile.");

  s = content("Research questions and where each was answered", "Introduction");
  table(s, [
    ["id", "question", "test", "result"],
    ["H1", "Can contact be located from servo current alone, across embodiments?", "held-out probe episodes, sim ground truth", "yes: F1 0.62-0.96, 19-40 mm"],
    ["C2", "Where on a robot is contact identifiable at all?", "Cramer-Rao maps", "distal links yes, proximal/fixed palm no; motion helps"],
    ["G0", "Does a policy benefit from visible contact (perfect info)?", "LIBERO-Object plain vs oracle overlay", "+16 points (p=0.036)"],
    ["Main", "How much does the sensorless overlay recover?", "8 conditions x 5 seeds", "SVC point 0.914 vs plain 0.719 (p=0.014)"],
    ["Wave A", "Robust to real-servo effects?", "14 variants x 60 episodes", "offset + load friction hurt; rest harmless"],
    ["F1", "Does the camera help localise contact?", "fusion, 3 robots held-out", "-35 to -43 % location error"],
    ["F3", "Software F/T from current?", "pick-and-place, gripper + LEAP", "weight +-17-70 g, grip +-0.06 N"],
    ["F5", "Can RL use svc instead of F/T + tactile?", "PPO, 3 robots, 4 observation sets, 4 tasks", "in progress: see RL section"],
  ], { x: 0.6, y: 1.4, w: 12.1, colW: [0.9, 4.6, 3.4, 3.2], fontSize: 11 });
  notes(s, "H1 and C2 are estimator questions; G0 and the main sweep are policy questions on LIBERO; Wave A is robustness; F1 is camera-current fusion including the 'tip, not create' rule; F3 is the software force/torque sensor; F5 is the reinforcement-learning sensor-replacement study that the last part of the talk covers in detail.");

  // ================================================================== METHOD
  divider("Method: from current to a contact estimate", "Momentum observer, friction identification, friction-cone likelihood, particle filter, rendering", "Method");
  s = content("The idea in one picture", "Method");
  await fitImage(s, P("figures", "fig_concept.png"), 0.6, 1.35, 12.1, 4.9, "Pipeline concept figure");
  text(s, "Only the policy's images change. No tactile hardware, and the estimator never looks at the scene.",
    { x: 0.6, y: 6.35, w: 12.1, h: 0.4, fontSize: 14, color: C.text2 });
  notes(s, "Top: the pipeline. Bottom: real data from a held-out ViperX probe episode: elbow current, estimated vs true external torque, and the camera image before and after the overlay.");

  s = content("The estimator: five steps", "Method");
  [["Momentum observer", "External joint torque without accelerations: r = K(p - p0 - integral(tau_known + C^T qd - g + r)); 25 ms output filter"],
   ["Online friction ID", "Recursive least squares on contact-free sliding: Coulomb + viscous error per joint (gripper excluded)"],
   ["Friction-cone fit", "Every candidate surface point: which pushing force inside the cone explains the residual? (FISTA)"],
   ["Particle filter", "Hill-curve detection (zero evidence -> zero probability), location, force, CRLB covariance"],
   ["Render", "Gaussian blob (opacity = probability, shape = covariance) and a capped force arrow in the image"]]
    .forEach(([head, body], i) => {
      const x = 0.6 + i * 2.48;
      s.addShape(pres.shapes.OVAL, { x: x + 0.75, y: 1.55, w: 0.75, h: 0.75, fill: { color: i === 4 ? C.accent1 : C.accent2 },
        line: { width: 0, color: i === 4 ? C.accent1 : C.accent2 }, objectName: `step ${i + 1} badge` });
      text(s, String(i + 1), { x: x + 0.75, y: 1.55, w: 0.75, h: 0.75, fontSize: 24, bold: true, color: C.background1, align: "center", valign: "middle" });
      if (i < 4) s.addShape(pres.shapes.LINE, { x: x + 1.6, y: 1.925, w: 1.6, h: 0, line: { color: HEX.accent3, width: 1.5, endArrowType: "triangle" }, objectName: `arrow ${i + 1}` });
      card(s, x, 2.55, 2.25, 2.75, `step ${i + 1} card`);
      text(s, head, { x: x + 0.15, y: 2.7, w: 1.95, h: 0.6, fontSize: 15, bold: true });
      text(s, body, { x: x + 0.15, y: 3.35, w: 1.95, h: 1.9, fontSize: 12, color: C.text2 });
    });
  card(s, 0.6, 5.55, 12.1, 1.05, "embodiments band", "FBEFE7");
  circleIcon(s, "robot", 0.85, 5.67, 0.8, HEX.accent1, "embodiments");
  text(s, [{ text: "Embodiments: ", options: { bold: true } },
    { text: "Interbotix ViperX 300 s (gripper), LEAP hand (16 servos), Franka Panda (LIBERO), WidowX 250 s; for F3/F5 a LEAP hand on a UR5e and on a ViperX 300 s. Only a robot YAML and the MuJoCo model change." }],
    { x: 1.9, y: 5.62, w: 10.6, h: 0.9, fontSize: 14, valign: "middle" });
  notes(s, "Observer: r tracks the external torque with first-order dynamics (gain 40/s) without differentiating velocity. Friction ID: only on free sliding, away from joint limits. Cone fit: all candidate points at once. Hill curve: P(contact) exactly zero with zero evidence, which removed ghost blobs. CRLB covariance gives the drawn ellipse. Learned likelihood term exists but is off (an earlier 'win' came from an episode leak between train and test windows).");

  s = content("Benchmarks built for the project", "Method");
  card(s, 0.6, 1.45, 6.3, 5.0, "probe card");
  circleIcon(s, "hand", 0.9, 1.75, 0.8, HEX.accent2, "probe");
  text(s, "Probe episodes and LIBERO replays", { x: 1.9, y: 1.85, w: 4.9, h: 0.6, fontSize: 19, bold: true, fontFace: THEME.headFontFace });
  text(s, bullets([
    "Random surface point of a random jaw or finger; an obstacle placed exactly there",
    "Press 4-15 mm, hold, slide, retract; free motion as negatives",
    "Datasheet servo model: current quantisation, noise, torque constant",
    "Per-episode randomisation of friction, damping, mass, k_t; the estimator keeps the nominal model",
    "LIBERO-Object: 500 human demos replayed with servo-level logging and ground-truth contacts (458 usable)",
  ]), { x: 0.95, y: 2.7, w: 5.75, h: 3.6, fontSize: 14, paraSpaceAfter: 8, color: C.text2 });
  [["0-49", "noise calibration"], ["50-99", "tuning (T, threshold) with false alarms <= 5 %"], ["100-199", "held-out test: every reported number"]].forEach(([n, lab], i) => {
    const y = 1.45 + i * 1.7;
    card(s, 7.3, y, 5.4, 1.45, "split " + n, i === 2 ? "E5F2F2" : C.background2);
    text(s, n, { x: 7.55, y: y + 0.2, w: 2.2, h: 1.0, fontSize: 34, bold: true, color: i === 2 ? C.accent2 : C.text1, valign: "middle" });
    text(s, lab, { x: 9.8, y: y + 0.2, w: 2.75, h: 1.0, fontSize: 14, color: C.text2, valign: "middle" });
  });
  notes(s, "200 probe episodes per robot (ViperX, LEAP), split by episode. LIBERO tuned on demos 3-12, evaluated on 13-49. The tuning rule is 'best F1 with false alarms at most 5 %' (the plain 'best F1' rule chose 27 % false alarms).");

  // ================================================================== ESTIMATOR RESULTS
  divider("Results: the estimator", "H1 accuracy on held-out data, observability (C2), robustness (Wave A)", "Estimator results");
  s = content("H1: contact from current alone, three embodiments (held-out)", "Estimator results");
  s.addChart(pres.charts.BAR, [{ name: "F1", labels: ["VX jaw L", "VX jaw R", "VX palm", "LEAP index", "LEAP middle", "LEAP ring", "LEAP thumb", "Panda L", "Panda R", "Panda hand"],
    values: [0.687, 0.615, 0.761, 0.961, 0.945, 0.939, 0.947, 0.942, 0.913, 0.351] }],
  Object.assign({ x: 0.6, y: 1.35, w: 7.4, h: 5.2, barDir: "bar", catAxisOrientation: "maxMin", valAxisMinVal: 0, valAxisMaxVal: 1,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", chartColors: [HEX.accent2], showLegend: false,
    showTitle: true, title: "Detection F1 per contact group (held-out)" }, chartText()));
  card(s, 8.3, 1.35, 4.4, 5.2, "H1 reading");
  text(s, bullets([
    "LEAP fingers easy: 4 light servos per finger, sigma 0.02-0.11 N m -> F1 0.94-0.96",
    "ViperX jaws hard: one gripper servo for both jaws, stiff noisy arm joints (sigma 0.1-0.35 N m)",
    "Panda fingers precision 0.99; hand contacts rare and weak (recall 0.28)",
    "False alarms <= 2.6 % everywhere; location error 19-40 mm (median per episode)",
    "Missed contacts are almost all below 2 N",
    "90 % ellipse covers the truth 70-80 %: somewhat overconfident (open: conformal calibration)",
  ]), { x: 8.55, y: 1.6, w: 3.95, h: 4.8, fontSize: 13, paraSpaceAfter: 6, color: C.text2 });
  notes(s, "Table: VX300s left jaw F1 0.687 FA 1.4 % 27.6 mm; right jaw 0.615 1.2 % 25.4 mm; palm 0.761 2.6 % 19.2 mm. LEAP index 0.961 0.9 % 20.0 mm; middle 0.945 1.2 % 18.6 mm; ring 0.939 1.0 % 20.0 mm; thumb 0.947 1.7 % 20.5 mm. Panda (LIBERO demos 13-49) left finger 0.942 0.7 % 39.9 mm; right 0.913 0.5 % 34.6 mm; hand 0.351 2.6 % 29.6 mm.");

  s = content("One held-out episode end to end", "Estimator results");
  await fitImage(s, P("figures", "fig_process_vx300s.png"), 0.6, 1.3, 12.1, 5.4, "Process figure ViperX");
  notes(s, "Median-error ViperX episode: (a) servo current, the only input; (b) residual vs true external torque; (c) P(contact) per group with true contact shaded; (d) location error while detected.");

  s = content("C2: where is contact observable at all?", "Estimator results");
  await fitImage(s, P("figures", "fig_observability.png"), 0.6, 1.3, 7.6, 5.3, "Observability figure");
  card(s, 8.5, 1.3, 4.2, 5.3, "C2 reading");
  text(s, bullets([
    "Cramer-Rao bound on position over every surface point",
    "Distal links with 4 joints upstream: 12-18 mm; proximal (1-3 joints): 21-33 mm",
    "Fixed LEAP palm: unobservable (no joint feels it)",
    "Motion helps everywhere: ViperX jaws 34 -> 25 mm, LEAP thumb 31 -> 17 mm",
    "Active probing (choosing poses) only 0-16 % better than random: dropped",
  ]), { x: 8.75, y: 1.55, w: 3.75, h: 4.9, fontSize: 13, paraSpaceAfter: 6, color: C.text2 });
  notes(s, "This is a structural limit, not a tuning issue: upper-arm contacts are essentially undetectable because only the shoulder joints sit upstream and their noise floor hides the torque (measured later in Wave A).");

  s = content("Wave A: robustness to real-servo effects and new contacts", "Estimator results");
  await fitImage(s, P("figures", "fig_wave_a_ladder.png"), 0.6, 1.3, 6.6, 4.0, "Wave A ladder");
  await fitImage(s, P("figures", "fig_wave_a_scenarios.png"), 7.3, 1.3, 5.4, 4.0, "Wave A scenarios");
  text(s, bullets([
    "Harmless: 5 ms current lag, 2 % stale reads, -5 % k_t, +-0.5 deg encoder offsets (+-3 F1 points, +-2 mm)",
    "Harmful: 5 mA current offset (jaw F1 -3/-4, palm -10) and load-dependent gear friction (palm FA +6.2); all together palm FA 11.9 %",
    "Impacts detected in 12 ms median (slow press 32 ms); WidowX 250 s transfers with only a sigma calibration (F1 0.72-0.78)",
  ]), { x: 0.6, y: 5.45, w: 12.1, h: 1.3, fontSize: 13, paraSpaceAfter: 4, color: C.text2 });
  notes(s, "Whole arm: forearm contacts detected (F1 0.76 press, 0.52 push) but localised poorly (52-66 mm); upper arm F1 ~ 0. External pushes raise palm false alarms to 9.3 % because pulls lie outside the pushing-only cone. Next estimator work identified here: online bias estimation during free motion and a load-dependent friction term -- the first of these became improvement 2 of the RL svc channel.");

  // ================================================================== POLICY RESULTS
  divider("Results: does visible contact help a policy?", "LIBERO-Object, BC-Transformer, 8 input conditions x 5 seeds", "Policy results");
  s = content("G0 gate and the main sweep", "Policy results");
  s.addChart(pres.charts.BAR, [{ name: "success", labels: ["plain", "link markers", "current in state", "cmd-exec mismatch", "binary contact", "SVC point", "SVC posterior", "oracle"],
    values: [0.719, 0.717, 0.670, 0.745, 0.719, 0.914, 0.819, 0.804] }],
  Object.assign({ x: 0.6, y: 1.35, w: 7.6, h: 5.2, barDir: "col", valAxisMinVal: 0, valAxisMaxVal: 1, showValue: true,
    dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", chartColors: [HEX.accent3, HEX.accent3, HEX.accent3, HEX.accent3, HEX.accent3, HEX.accent2, HEX.accent2, HEX.accent4],
    showLegend: false, showTitle: true, title: "LIBERO-Object success, mean of 5 seeds (200 rollouts each)" }, chartText()));
  card(s, 8.5, 1.35, 4.2, 5.2, "sweep reading");
  text(s, bullets([
    "G0 (gate): oracle overlay 0.887 vs plain 0.727, +16 points (p=0.036)",
    "SVC point 0.914 (sd 0.025): the only condition significantly above plain (0.719, p=0.014), and the most stable",
    "It even beats the oracle (0.804, sd 0.094): smooth, consistent estimates vs flickering raw contacts",
    "Showing uncertainty did not help (posterior 0.819)",
    "Non-visual cues (current in state, markers, binary) = plain: the location in the image is what matters",
    "Epoch 40 vs 50 agree (|delta| 0.035): seed variance is real",
  ]), { x: 8.75, y: 1.6, w: 3.75, h: 4.8, fontSize: 12.5, paraSpaceAfter: 5, color: C.text2 });
  notes(s, "Seeds: plain 0.80 0.70 0.68 0.57 0.84; markers 0.50 0.68 0.78 0.82 0.80; current-in-state 0.41 0.88 0.67 0.72 0.66; ec2c 0.85 0.87 0.58 0.57 0.84; binary 0.59 0.91 0.82 0.76 0.52; SVC point 0.93 0.94 0.90 0.88 0.92; SVC posterior 0.79 0.89 0.73 0.87 0.81; oracle 0.70 0.93 0.87 0.76 0.76. R (sensor-gap recovery) is unstable because the oracle-plain gap is small and noisy (R=2.3 for SVC point).");

  // ================================================================== FUSION + F/T
  divider("Camera-current fusion and a software F/T sensor", "F1: the camera says where, the current says whether; F3: weight and grip from current", "Fusion and F/T");
  s = content("F1 fusion and the 'tip, not create' rule", "Fusion and F/T");
  s.addChart(pres.charts.BAR, [
    { name: "current only", labels: ["ViperX", "LEAP", "Panda"], values: [20.1, 19.1, 31.7] },
    { name: "with camera", labels: ["ViperX", "LEAP", "Panda"], values: [13.1, 11.5, 18.2] }],
  Object.assign({ x: 0.6, y: 1.35, w: 6.0, h: 4.4, barDir: "col", barGrouping: "clustered", showValue: true, dataLabelPosition: "outEnd",
    dataLabelFormatCode: "0.0", chartColors: [HEX.accent3, HEX.accent2], showLegend: true, legendPos: "b", showTitle: true,
    title: "Location error while detected [mm], held-out" }, chartText()));
  card(s, 6.9, 1.35, 5.8, 4.4, "fusion reading");
  text(s, bullets([
    "Camera prior favours surface points next to an object it sees: -35 to -43 % location error on every robot",
    "Ruling out free space alone does almost nothing (cameras see 12-44 % of the space around the gripper)",
    "'Where' and 'whether' separate: the bonus in detection helped grippers but made the unobservable LEAP palm 'detected' 40 % of the time",
    "Tip, not create: the camera may raise a detection only where current alone reaches 0.5 x the threshold",
    "One rule for all robots (held-out): ViperX F1 0.830 kept; LEAP 0.949 -> 0.961 with palm FA 0 %; Panda fewest false alarms (1.3 %)",
  ]), { x: 7.15, y: 1.6, w: 5.35, h: 4.0, fontSize: 12.5, paraSpaceAfter: 5, color: C.text2 });
  text(s, "The camera may tip a borderline current-based detection, but never create one on a surface no joint can feel.",
    { x: 0.6, y: 6.0, w: 12.1, h: 0.6, fontSize: 16, italic: true, color: C.accent1 });
  notes(s, "Tuning-split table (mean F1 / max FA / wrong group): ViperX current only 0.738/3.2/7.2, camera in detection 0.786/3.0/6.1, tip 0.786/3.0/6.0. LEAP current only 0.959/0.8/0.2, camera in detection 0.819/40.0 (palm)/40.6, tip 0.960/0.9/0.2. Panda current only 0.749/2.8/15.7, camera 0.776/1.8/10.3, tip 0.761/1.2/8.2. Held-out: ViperX 0.772 -> 0.830; LEAP 0.949 -> 0.961; Panda 0.725 -> 0.742 with FA 1.3 % and wrong-group 11.2 %.");

  s = content("F3: a software force/torque sensor from motor current", "Fusion and F/T");
  await fitImage(s, P("figures", "fig_pick_place.png"), 0.6, 1.3, 6.4, 4.2, "Pick and place ViperX figure");
  await fitImage(s, P("figures", "fig_pick_place_ur5e_leap.png"), 7.1, 1.3, 5.6, 4.2, "Pick and place UR5e LEAP figure");
  text(s, bullets([
    "Wrench at the grasp point = arm residual through the Jacobian; grip = gripper / finger residuals",
    "ViperX gripper, 5 objects 30-500 g: weight within 17-38 g per episode, grip per jaw +-0.06 N, jaw detection F1 0.98-0.995",
    "Weighing needs a dither (stiction carried up to +390 g) and a tare in the carry pose (UR5e: +-200 g otherwise)",
    "LEAP hand on a UR5e and on a ViperX (no F/T sensor): 40/40 placed; weight 26-70 g (UR5e) / 20-43 g (ViperX + LEAP)",
  ]), { x: 0.6, y: 5.6, w: 12.1, h: 1.2, fontSize: 12.5, paraSpaceAfter: 3, color: C.text2 });
  notes(s, "LEAP grasp: top-down pinch failed (10 cm fingers reach the table first), so the hand grasps from the side with a power grasp; objects stand on stands (UR5e 14 cm, ViperX 10 cm). Hand + camera + plate weigh 0.85 kg, above the ViperX's rated 750 g, and it still carried every object. Media: one synced video per camera view and per graph for every object in data/showcase/pick_place_<robot>/<object>/.");

  // ================================================================== RL
  divider("Reinforcement learning without F/T or tactile sensors", "F5: can a policy that feels force through motor current (svc) do as well as one with an ideal wrist F/T sensor and tactile skin (oracle), and better than one without force (blind)?", "RL: sensor replacement");
  s = content("F5 setup: one environment, four observation sets", "RL: sensor replacement");
  [["blind", "eyeopen", "8A8A85", "q, qd as the servos report them + camera: noisy object pose (lost while in the hand), tray height estimate"],
   ["svc", "bolt", HEX.accent2, "blind + force from motor current: software F/T wrench, grip per jaw / finger, payload, onset, P(contact), sigma"],
   ["oracle", "hand", HEX.accent4, "blind + true wrist wrench (ideal F/T) + true jaw / finger forces (ideal tactile)"],
   ["current", "plug", HEX.accent6, "blind + raw motor torque k_t i of every joint (the naive way to 'give RL the current')"]]
    .forEach(([name, k, col, body], i) => {
      const y = 1.4 + i * 1.12;
      card(s, 0.6, y, 7.3, 0.98, "obs " + name);
      circleIcon(s, k, 0.8, y + 0.14, 0.7, col, "obs " + name);
      text(s, name, { x: 1.7, y: y + 0.1, w: 1.3, h: 0.78, fontSize: 18, bold: true, valign: "middle" });
      text(s, body, { x: 3.0, y: y + 0.08, w: 4.75, h: 0.85, fontSize: 12, color: C.text2, valign: "middle" });
    });
  card(s, 8.2, 1.4, 4.5, 4.35, "task card", "FBEFE7");
  text(s, "Why force should matter", { x: 8.45, y: 1.55, w: 4.0, h: 0.4, fontSize: 16, bold: true });
  text(s, bullets([
    "fragile objects: break above k x the gentlest working grip (k unknown)",
    "unknown mass (x0.6-1.6) and friction (0.5-1.0)",
    "unseen object width (+-8 %, hands)",
    "tray height +-5 cm, camera error 3 cm > 2 cm drop limit",
    "camera loses the object inside the hand",
  ]), { x: 8.45, y: 2.05, w: 4.05, h: 3.6, fontSize: 12.5, paraSpaceAfter: 5, color: C.text2 });
  text(s, "Robots: ViperX 300 s + gripper, UR5e + LEAP hand, ViperX 300 s + LEAP hand (no F/T sensors). PPO (stable-baselines3), 20 Hz control, 200 Hz observer. Claim to test: svc ~ oracle > blind, current.",
    { x: 0.6, y: 5.95, w: 12.1, h: 0.7, fontSize: 13, color: C.text1 });
  notes(s, "The four observation sets differ only in the force channel, so the same network sees either. svc uses the same estimator code as the offline pipeline. Rewards: potential-based shaping (approach, grasp, lift, carry, low over the tray), +10 placed, -5 crushed, -3 dropped or lost; reward variants are now a configurable set (sparse, no_squeeze, gentle, success_heavy, dense).");

  s = content("The RL journey: what failed and what fixed it", "RL: sensor replacement");
  table(s, [
    ["pilot", "what happened", "diagnosis", "fix"],
    ["1", "nothing learned in 13-25 M steps (99 % timeouts)", "long chain before +10, crush -5 at once: standing still is safest", "demonstration resets along the scripted plan"],
    ["2", "UR5e + LEAP still placed nothing (5-8 M)", "8 s horizon < 10 s plan; break thresholds from m g / 2 mu (every grasp 'crushed'); absolute grip action dropped the object; svc tare in the start pose (17 N bias)", "15 s horizon; break relative to measured grips; grip as a rate; tare in the carry pose (1-2.5 N)"],
    ["3-5", "gripper learned (svc 0.40 at 1.2 M), hands <= 1 %", "LEAP grip force is a cliff in the command; release penalised by the shaping; carry surges", "0.5 s grip average, finer hand rate, squeeze cost, tray-rest potential, k ~ U(2,4)"],
    ["5 (rollouts)", "hand episodes never approached; carry motion crushed or lost", "free-space arm control is the bottleneck, not the grip", "hands act residually on the scripted arm path"],
    ["6", "both hands learned within 0.6 M steps", "svc 0.50 vs oracle 0.37 (UR5e), 0.61 vs 0.43 (ViperX + LEAP)", "queued matrix v1"],
    ["matrix v1", "everything learns, blind = force (0.71-0.85)", "camera sees the held object every step; size identifies fragility; tray known to 1.5 cm", "redesign: occlusion, unseen width, uncertain tray"],
  ], { x: 0.6, y: 1.35, w: 12.1, colW: [1.0, 3.3, 4.4, 3.4], fontSize: 10 });
  notes(s, "Also fixed on the way: a command-file race (jobs read files that were being rewritten: now frozen copies), sparse checkpoints (every 1 M now, clean stop before the 12 h limit), slow training from plan replays (handover-state bank: about 3x faster), MuJoCo NaN resets (episode ends as 'unstable'), a 1.3e-7 reference grip that turned the squeeze cost into -1e6 returns.");

  // pilot 6
  s = content("Pilot 6: residual control makes the hands learn", "RL: sensor replacement");
  lineChart(s, curves([["UR5e svc", "data/rl_pilot_v6/ur5e_leap/svc_s7/progress.csv", OBSC.svc],
                       ["UR5e oracle", "data/rl_pilot_v6/ur5e_leap/oracle_s7/progress.csv", OBSC.oracle],
                       ["ViperX+LEAP svc", "data/rl_pilot_v6/vx300s_leap/svc_s7/progress.csv", "0F5C5C"],
                       ["ViperX+LEAP oracle", "data/rl_pilot_v6/vx300s_leap/oracle_s7/progress.csv", "A87400"]], "placed"),
    { x: 0.6, y: 1.35, w: 7.6, h: 5.2, title: "share of training episodes placed vs steps [M]" });
  card(s, 8.5, 1.35, 4.2, 5.2, "pilot 6 reading");
  text(s, bullets([
    "Residual: one action sets progress along the scripted arm path (0-2 steps per step), three a bounded offset (+-7 cm), one the grip rate",
    "The policy still decides when and how hard to close, where to hold, when the object is down, when to let go",
    "A force-free rule on the same interface places 7/12 (UR5e) and 8/12 (ViperX + LEAP): the task is feasible",
    "svc >= oracle here; the gripper keeps free-space control",
  ]), { x: 8.75, y: 1.6, w: 3.75, h: 4.8, fontSize: 12.5, paraSpaceAfter: 6, color: C.text2 });
  notes(s, "Hand runs train at about 0.7-0.9 M steps/h with 30 envs per run (16 now, at the 64-CPU cap).");

  // matrix v1
  s = content("Matrix v1: everything learns, but force does not help", "RL: sensor replacement");
  const m1 = [["ViperX s0", 0.71, 0.73, 0.00, 0.83], ["ViperX s1", 0.82, null, 0.76, 0.77], ["UR5e+LEAP s0", 0.79, null, 0.65, 0.85]];
  s.addChart(pres.charts.BAR, ["blind", "svc", "oracle", "current"].map((o, j) => ({ name: o, labels: m1.map((r) => r[0]), values: m1.map((r) => (r[j + 1] === null ? 0 : r[j + 1])) })),
    Object.assign({ x: 0.6, y: 1.35, w: 7.2, h: 5.2, barDir: "col", barGrouping: "clustered", valAxisMinVal: 0, valAxisMaxVal: 1,
      showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", chartColors: [OBSC.blind, OBSC.svc, OBSC.oracle, OBSC.current],
      showLegend: true, legendPos: "b", showTitle: true, title: "placed, 150 evaluation episodes from the start pose (0 = still training)" }, chartText()));
  card(s, 8.1, 1.35, 4.6, 5.2, "v1 reading", "FBEAE7");
  text(s, "Why blind could do without force", { x: 8.35, y: 1.5, w: 4.1, h: 0.4, fontSize: 15, bold: true, color: C.accent5 });
  text(s, bullets([
    "the camera reported the object every step, also inside the closed hand: lift, slip and touchdown were visible",
    "each object's exact size identified it, and fragility was per object: a fixed grip per object was safe",
    "tray height known to 1.5 cm, inside the 2 cm drop limit",
    "-> queue paused; task redesigned so that only force can resolve these",
  ]), { x: 8.35, y: 2.0, w: 4.15, h: 4.4, fontSize: 12.5, paraSpaceAfter: 6, color: C.text2 });
  notes(s, "Oracle seed 0 on the gripper never left the start pose (0.00 from the start, 0.73 when handed over): a seed collapse. UR5e oracle crushed more soda cans (0.23 vs blind 0.09). A negative result worth reporting: a sensor-replacement claim needs a task where the sensor is necessary; otherwise every channel ties.");

  // pilot 7
  s = content("Pilot 7, gripper: training shares looked like svc ~ oracle > blind", "RL: sensor replacement");
  lineChart(s, curves([["blind s7", "data/rl_pilot_v7/vx300s/blind_s7/progress.csv", OBSC.blind], ["svc s7 (basic channel)", "data/rl_pilot_v7/vx300s/svc_s7/progress.csv", OBSC.svc],
                       ["oracle s8", "data/rl_pilot_v7/vx300s/oracle_s8/progress.csv", OBSC.oracle], ["oracle s9", "data/rl_pilot_v7/vx300s/oracle_s9/progress.csv", "A87400"],
                       ["current s8", "data/rl_pilot_v7/vx300s/current_s8/progress.csv", OBSC.current], ["current s9", "data/rl_pilot_v7/vx300s/current_s9/progress.csv", "7A3E9D"]], "placed"),
    { x: 0.6, y: 1.35, w: 7.6, h: 5.2, title: "ViperX gripper: share placed vs steps [M] (oracle / current s7 collapsed: not shown)" });
  card(s, 8.5, 1.35, 4.2, 5.2, "pilot 7 reading");
  text(s, bullets([
    "Redesign: in-hand occlusion; tray +-5 cm with 3 cm camera error; unseen width +-8 % (hands)",
    "At 1.8 M steps: svc 0.58, oracle 0.37 / 0.37, current 0.41 / 0.37, blind 0.29",
    "Best reached: svc 0.59 (2.8 M), oracle 0.62 / 0.57, current 0.47 / 0.60 (4-5 M), blind 0.35 (5.8 M)",
    "Seed 7 of oracle and current never placed: 2 of 6 force-channel runs collapsed, 0 of svc / blind -> 3 seeds per cell in the matrix",
    "svc learns fastest; at the end svc ~ oracle, both clearly above blind -- in training shares, which (block A showed) measured only the post-grasp part",
  ]), { x: 8.75, y: 1.6, w: 3.75, h: 4.8, fontSize: 12, paraSpaceAfter: 5, color: C.text2 });
  notes(s, "Training-episode shares (progress.csv), 2.2 h per job, 4 runs per job. svc trains at about half the steps per hour of blind (the estimator runs at 200 Hz in every env), so compare at equal steps. The reseeds show the s7 oracle / current failure was an exploration collapse, not a systematic problem with the true wrench. The current channel (raw motor current) also learns on the gripper: the ViperX's current is a fairly clean force signal at low speed; the matrix's held-out evaluation will tell whether it generalises as well as svc.");

  s = content("Pilot 7 on the hands: training shares (post-grasp part only)", "RL: sensor replacement");
  lineChart(s, curves([["UR5e blind", "data/rl_pilot_v7/ur5e_leap/blind_s7/progress.csv", OBSC.blind], ["UR5e svc (basic channel)", "data/rl_pilot_v7/ur5e_leap/svc_s7/progress.csv", OBSC.svc],
                       ["UR5e oracle", "data/rl_pilot_v7/ur5e_leap/oracle_s7/progress.csv", OBSC.oracle], ["ViperX+LEAP blind", "data/rl_pilot_v7/vx300s_leap/blind_s7/progress.csv", "4A4A46"]], "placed"),
    { x: 0.6, y: 1.35, w: 7.6, h: 5.2, title: "LEAP hand: share placed vs steps [M], seed 7 (cut at the shortest run)" });
  card(s, 8.5, 1.35, 4.2, 5.2, "hand pilot reading");
  text(s, bullets([
    "UR5e + LEAP at 0.8 M steps: svc 0.45, oracle 0.30, blind 0.12; at 1.6 M: svc 0.47, oracle 0.47, blind 0.20",
    "blind reaches only 0.30 by 3.4 M; it loses the object (lost 0.31) and times out over the uncertain tray",
    "svc and oracle mostly fail by dropping (0.2) or crushing (0.13-0.15)",
    "ViperX + LEAP blind 0.47 at 2.6 M: its svc / oracle runs are in block A",
  ]), { x: 8.75, y: 1.6, w: 3.75, h: 4.8, fontSize: 12, paraSpaceAfter: 5, color: C.text2 });
  notes(s, "svc on the UR5e ran 1.6 M steps in 2.2 h vs 3.4 M for blind (estimator cost). One seed; the matrix (block A) has three seeds and a held-out evaluation for every cell.");

  // block A (first half): the full-task evaluation exposed a training gap
  s = content("Block A, first half: training success hid a missing grasp skill", "RL: sensor replacement");
  const evalRows = (root, extraCol = "timeout") => {
    const rowsA = [["robot", "run", "seed", "placed in training (last)", "eval: full task", "eval: handed over", "full task: " + extraCol]];
    let robots = [];
    try { robots = fs.readdirSync(P(root)).filter((r) => fs.statSync(P(root, r)).isDirectory()).sort(); } catch (e) { robots = []; }
    for (const r of robots) {
      for (const run of fs.readdirSync(P(root, r)).sort()) {
        const e = readJSON(`${root}/${r}/${run}/eval.json`);
        const pr = readCSV(`${root}/${r}/${run}/progress.csv`);
        const m = run.match(/^(.*)_s(\d+)$/);
        if (!m || !pr) continue;
        rowsA.push([r, m[1], m[2], fmt(pr.length ? pr[pr.length - 1].placed : null), e ? fmt(e.placed) : "not run", e ? fmt(e.handover.placed) : "(time limit)", e ? fmt(e[extraCol]) : "-"]);
      }
    }
    if (rowsA.length === 1) rowsA.push(["(archive not found)", "", "", "", "", "", ""]);
    return rowsA;
  };
  {
    const rowsA = evalRows("data/rl_blockA_v1");
    table(s, rowsA, { x: 0.6, y: 1.3, w: 7.9, colW: [1.1, 0.95, 0.55, 1.45, 1.2, 1.4, 1.25], fontSize: 8, rowH: 0.21, margin: 0.02 });
  }
  card(s, 8.75, 1.3, 3.95, 5.4, "block A reading", "FBEAE7");
  text(s, bullets([
    "Evaluation from the full task (hand handed over right after the tare, above the object): 0 placed for 11 of 14 evaluated runs, several of which placed 0.3-0.5 of their training episodes",
    "Handed-over evaluation: those runs place 0.25-0.51 -- they learned only the part after the grasp",
    "5 runs never placed at all (blind s0, s2, oracle s1, svc s0, svc_basic s1)",
    "Traces: the gripper closes 11 cm above the object and drives to the tray; the hand sets progress 0 at the start pose and waits out the clock",
    "Cause: 80 % of episodes handed over part-way, ~80 % of those after the grasp; a timeout without lifting cost nothing",
  ]), { x: 8.95, y: 1.5, w: 3.6, h: 5.1, fontSize: 11, paraSpaceAfter: 4, color: C.text2 });
  notes(s, "Source: data/rl_blockA_v1 (archived block A runs, 2026-11-07; config 'pre-curriculum'): eval.json (150 full-task + 150 handover episodes, fixed seeds, deterministic) and progress.csv. Pilot 7's 'svc beats blind' reading used training-episode shares, which mix handover and full-task episodes: it measured the post-grasp skill only. Lesson for the claim: always report the full-task evaluation, and log the full-task training success separately (progress.csv now has a placed_full column). The remaining block A jobs were cancelled; the runs that finished are kept as the pre-fix baseline.");

  s = content("Fix: keep the grasp in training, charge for doing nothing", "RL: sensor replacement");
  [["route", "Full-task episodes kept at 20 %", "20 % of episodes start right after the scripted tare, above the object (demo_reset 0.8). Tried 0.5 (half from the full task, pilots 8 and 9): nothing learned in 2.6 h -- too few successes to learn from, so the grasp is taught through pre-grasp handovers instead"],
   ["layer", "Stratified handover point", "Part-way handovers: half before the lift (approach, close, settle), half from the lift to the lowering; uniform over plan steps had put ~80 % after the grasp (the carry is the plan's longest part). Measured: 30 % of handovers start lifted (was ~80 %)"],
   ["hourglass", "Missed: timeout without lifting costs 1.5", "waiting at the start pose is no longer free; and every failure pays the time cost of the steps it skips, so failing early never beats waiting (pilot 8, with miss = lost = 3 and no such charge, learned to knock the object off). Variants no_miss / pre_fix keep the old rewards for the ablation"],
   ["chart", "Full-task success logged in training", "progress.csv gains placed_full (success share of the full-task training episodes); run_media plots it dashed"]]
    .forEach(([k, head, body], i) => {
      const y = 1.35 + i * 1.3;
      card(s, 0.6, y, 12.1, 1.15, "fix " + i);
      circleIcon(s, k, 0.8, y + 0.2, 0.72, i % 2 ? HEX.accent1 : HEX.accent2, "fix " + i);
      text(s, head, { x: 1.75, y: y + 0.1, w: 3.6, h: 0.95, fontSize: 14.5, bold: true, valign: "middle" });
      text(s, body, { x: 5.35, y: y + 0.1, w: 7.2, h: 0.95, fontSize: 12, color: C.text2, valign: "middle" });
    });
  notes(s, "Code: svc/rl/grasp_env.py (demo_reset, handover_pre_grasp, _handover_k with the lift step, miss penalty, info['case']), svc/rl/rewards.py (miss, no_miss variant), svc/rl/train_ppo.py (placed_full). Pilot 8 (seed 30, all four gripper observation sets and blind / svc on both hands, 3.3 h each, evaluated on stop) checks the fix before block A is re-run.");

  s = content("Pilot 8: the first fix made it worse -- knocking the object off beat waiting", "RL: sensor replacement");
  table(s, evalRows("data/rl_pilot_v8", "lost"), { x: 0.6, y: 1.3, w: 7.9, colW: [1.1, 0.95, 0.55, 1.45, 1.2, 1.4, 1.25], fontSize: 9, rowH: 0.27, margin: 0.03 });
  card(s, 8.75, 1.3, 3.95, 5.4, "pilot 8 reading", "FBEAE7");
  text(s, bullets([
    "Fix v1: half the episodes from the full task, stratified handovers, timeout without lifting costs 3",
    "3.3 h: the gripper placed nothing, even handed over; svc / oracle now grasp but crush (0.6-0.8 of full-task episodes)",
    "Hands: 'lost' 0.7-0.85 -- the object knocked off the stand",
    "Why: lost also costs 3 and ends the episode early, saving the time cost: strictly better than waiting",
    "Fix v2: miss 1.5 < lost 3, and every failure pays the remaining time cost; pilot 9 also compares demo_reset 0.5 vs 0.8",
  ]), { x: 8.95, y: 1.5, w: 3.6, h: 5.1, fontSize: 11, paraSpaceAfter: 4, color: C.text2 });
  notes(s, "Source: data/rl_pilot_v8 (seed 30, 3.3 h, evaluated on stop: 100 full-task + 100 handover episodes). A textbook reward-hacking case: a penalty meant to discourage stalling made an earlier failure the cheapest exit, because the per-step time cost rewards short episodes. Lesson: compare terminal outcomes at equal episode length (charge the remaining time cost on failure) when adding any terminal penalty.");

  s = content("Pilot 9: fix v2 learns the full task at 80 % handovers", "RL: sensor replacement");
  {
    const g = "data/rl_pilot_v9/vx300s";
    lineChart(s, curves([["blind, demo_reset 0.8", `${g}/blind-demoreset0.8_s40/progress.csv`, OBSC.blind],
                         ["blind, 0.5", `${g}/blind_s40/progress.csv`, "B9B8B0"],
                         ["svc, demo_reset 0.8", `${g}/svc-demoreset0.8_s40/progress.csv`, OBSC.svc],
                         ["svc, 0.5", `${g}/svc_s40/progress.csv`, "9CC3EC"]], "placed_full"),
      { x: 0.6, y: 1.25, w: 7.9, h: 2.75, title: "ViperX gripper: full-task training episodes placed vs steps [M]", valAxisMaxVal: 0.5 });
    const rows9 = [["robot", "run", "demo_reset", "steps [M]", "placed (train)", "full task (train)", "eval full / handed over"]];
    for (const [r, run] of [["vx300s", "blind"], ["vx300s", "svc"], ["ur5e_leap", "svc"], ["vx300s_leap", "svc"]]) {
      for (const [tag, dr] of [["-demoreset0.8", "0.8"], ["", "0.5"], ["-planminrate0.3", "0.8, min rate 0.3"]]) {
        if (tag === "-planminrate0.3" && r === "vx300s") continue;
        const d = `data/${tag.startsWith("-planminrate") ? "rl_pilot_v10" : "rl_pilot_v9"}/${r}/${run}${tag}_s40`;
        const pr = readCSV(`${d}/progress.csv`), e = readJSON(`${d}/eval.json`);
        const last = pr && pr.length ? pr[pr.length - 1] : {};
        rows9.push([r, run, dr, fmt(last.steps / 1e6, 1), fmt(last.placed), fmt(last.placed_full), e ? `${fmt(e.placed)} / ${fmt(e.handover.placed)}` : "running"]);
      }
    }
    table(s, rows9, { x: 0.6, y: 4.1, w: 7.9, colW: [1.1, 0.6, 1.4, 0.8, 1.05, 1.25, 1.7], fontSize: 8, rowH: 0.215, margin: 0.02 });
  }
  card(s, 8.75, 1.3, 3.95, 5.4, "pilot 9 reading", "E6F4EC");
  text(s, bullets([
    "Fix v2 reward (miss 1.5 < lost 3, failures pay the remaining time cost), seed 40, 6 h, each run paired: demo_reset 0.5 vs 0.8",
    "0.5 (half the episodes from the full task): nothing learned on any robot -- too few successes to bootstrap from",
    "0.8 with stratified handovers, full-task eval placed: ViperX+LEAP svc 0.46, ViperX blind 0.37, ViperX svc 0.23 (block A v1: 0 for 11 of 14 runs)",
    "UR5e+LEAP: 0 from the full task -- stalls the plan before the lift, or crushes",
    "Pilot 10, least plan progress 0.3 per step (3.5 h): UR5e handed over 0.08 -> 0.21, full task still 0; ViperX+LEAP 0.46 -> 0.40 (noise)",
    "Defaults: demo_reset 0.8, plan_min_rate 0.3; blocks A-D running behind pilot 9",
  ]), { x: 8.95, y: 1.5, w: 3.6, h: 5.1, fontSize: 11, paraSpaceAfter: 4, color: C.text2 });
  notes(s, "Source: data/rl_pilot_v9 and data/rl_pilot_v10 (pilot 9, jobs 35138/35139, 2026-11-07). Runs without a demoreset tag used the then-default demo_reset 0.5. Training columns are the last progress.csv row; the evaluation column fills in once the runs stop (200 full-task + 200 handover episodes, deterministic). Deterministic traces of the UR5e at 2 M steps: full-task episodes time out at the lift / descend steps without lifting; handed-over episodes are lifted and then crushed.");

  s = content("Block A v2: free gripper control learns the full task only by luck", "RL: sensor replacement");
  await fitImage(s, P("report/figures/fig_rl_matrix_free.png"), 0.6, 1.3, 7.9, 4.1, "block A v2 matrix");
  card(s, 8.75, 1.3, 3.95, 5.4, "block A v2 reading", "FBEAE7");
  text(s, bullets([
    "Fix v2, demo_reset 0.8, seeds 0-2, 15 M steps each: 0 of 15 gripper runs place anything from the full task",
    "Pilot 9 (same settings, seed 40): blind 0.37, svc 0.23 -- the free Cartesian gripper finds the grasp only on some seeds",
    "Handed over part-way, only current s0 and svc_basic place (0.1-0.3)",
    "Not a sensing result: an exploration failure of the control interface",
    "Fix: the gripper gets the hands' residual control on the scripted path (next slide); these runs are archived in data/rl_blockA_v2_free",
  ]), { x: 8.95, y: 1.5, w: 3.6, h: 5.1, fontSize: 10.5, paraSpaceAfter: 4, color: C.text2 });
  text(s, "Figure: analysis/rl_results.py (all runs: figures/rl_runs.csv / .md).", { x: 0.6, y: 5.55, w: 7.9, h: 0.5, fontSize: 10, color: C.accent3 });
  notes(s, "Source: data/rl (block A re-run, jobs 35141-35156, 2026-11-07/08), via analysis/rl_results.py. The gripper policy moves the jaws freely in Cartesian space (6 mm per step) from 11 cm above the object; reaching, aligning and closing must be found by exploration, and 15 of 15 seeds 0-2 never did, while both seed-40 runs of pilot 9 did. The residual interface removes that search: the scripted plan carries the arm, the policy decides the pace, a bounded correction and the grip -- the part where force sensing matters.");

  s = content("Pilot 11: residual gripper control learns; force cuts crushing", "RL: sensor replacement");
  await fitImage(s, P("report/figures/fig_rl_pilot11.png"), 0.6, 1.3, 7.9, 3.6, "pilot 11 free vs residual");
  {
    const rows11 = [["observation", "free: placed", "residual: placed", "crushed", "dropped", "timeout", "handed over placed"]];
    for (const o of ["blind", "current", "svc", "oracle"]) {
      const e = readJSON(`data/rl_pilot_v11/vx300s/${o}-residualgripperTrue_s0/eval.json`);
      const f = readJSON(`data/rl_blockA_v2_free/vx300s/${o}_s0/eval.json`);
      rows11.push([o, f ? fmt(f.placed) : "-", e ? fmt(e.placed) : "-", e ? fmt(e.crushed) : "-", e ? fmt(e.dropped) : "-",
                   e ? fmt(e.timeout) : "-", e ? fmt(e.handover.placed) : "-"]);
    }
    table(s, rows11, { x: 0.6, y: 5.0, w: 7.9, colW: [1.2, 1.0, 1.25, 0.95, 0.95, 0.95, 1.6], fontSize: 9, rowH: 0.24, margin: 0.02 });
  }
  card(s, 8.75, 1.3, 3.95, 5.4, "pilot 11 reading", "E6F4EC");
  text(s, bullets([
    "Same seed 0 that placed nothing with free control; 5 h (5-7 M steps), 100 full-task + 100 handed-over evaluations each",
    "Residual control: every observation set learns the full task (0.38-0.52 placed)",
    "Crushing: blind 0.35 vs svc 0.19 (p ~ 0.01), oracle 0.22, current 0.13 -- the force channel is used to grip gently",
    "svc ~ oracle on both placed and crushed; current crushes least but times out most (0.30): it under-grips",
    "One seed and a short budget: block G re-runs the gripper matrix (3 seeds, 15 M steps) with this control; B, C and weight sorting use it too",
  ]), { x: 8.95, y: 1.5, w: 3.6, h: 5.1, fontSize: 10.5, paraSpaceAfter: 4, color: C.text2 });
  notes(s, "Source: data/rl_pilot_v11 (job 35334, 2026-11-08, 5 h snapshot: config, progress, eval and final policy) and data/rl_blockA_v2_free (seed 0). residual_gripper=True in svc/rl/grasp_env.py: the arm follows the scripted pick-place plan at the policy's pace (a[3], at least 0.3 per step), plus a bounded offset (a[:3], 7 cm) and the jaw command (a[4]). p-value: two-proportion z test on 100 episodes each; one seed, so read it as a pilot. The runs continue to 15 M steps in data/rl as block G (seed 0 lines resume from the 5 h checkpoints).");

  s = content("Final grasp matrix: gripper needs no force, UR5e hand does", "RL: sensor replacement");
  await fitImage(s, P("report/figures/fig_rl_matrix.png"), 0.6, 1.3, 7.9, 3.4, "final grasp matrix");
  card(s, 8.75, 1.3, 3.95, 5.4, "final matrix reading", "E6F4EC");
  text(s, bullets([
    "Residual control on every robot; 3 seeds, 15 M (gripper) / 12 M (hands) steps; 150 + 150 evaluation episodes per run",
    "Gripper: all 15 runs learn; placed blind 0.56, svc 0.57, oracle 0.49, current 0.57; crushed 15-22 % for all; curves overlap at every step count",
    "Pilot 11's crush gap closed with training: the gripper servo gives ~2-4 N whatever the command, so there is little grip to regulate",
    "UR5e + LEAP: blind never learns the full task (0 of 3); 4 of 11 force-channel seeds do (current 2/3, svc_basic 1/2, oracle 1/3), and all 4 collapse when force is masked",
    "Improved svc fails on the UR5e (0/3): its bias fit sometimes diverges on this arm -- needs a guard",
    "ViperX + LEAP: seeds 0-1 finish by Fri",
  ]), { x: 8.95, y: 1.5, w: 3.6, h: 5.1, fontSize: 10.5, paraSpaceAfter: 4, color: C.text2 });
  text(s, "Figure and table: analysis/rl_results.py (report/generated/rl_matrix.tex).", { x: 0.6, y: 4.85, w: 7.9, h: 0.4, fontSize: 10, color: C.accent3 });
  notes(s, "Source: data/rl (block G jobs 35418-35425 for the gripper; block A jobs for the hands), 2026-11-09/11. Training-share curves per observation set at 1/2/4/8/12 M steps were computed from progress.csv; on the gripper they overlap within 0.05. UR5e: full-task placed per seed: current 0.40/0.00/0.59, svc_basic -/0.50/0.00, oracle 0.00/0.00/0.37, svc 0/0/0, blind 0/0/0.");

  s = content("How sure? Bootstrap intervals and a force-masking test", "RL: sensor replacement");
  {
    const st = readJSON("report/generated/rl_stats.json") || [];
    const ab = readJSON("report/generated/rl_ablation.json") || [];
    const ci = (v) => (v ? `${v[0] >= 0 ? "+" : ""}${v[0].toFixed(2)} [${v[1].toFixed(2)}, ${v[2].toFixed(2)}]` : "-");
    table(s, [["robot / obs (seeds)", "gain in placed vs blind", "gain in crushed"],
              ...st.map((r) => [`${r.robot} / ${r.obs} (${r.n_seeds})`, ci(r.placed), ci(r.crushed)])],
          { x: 0.6, y: 1.3, w: 7.9, colW: [3.1, 2.4, 2.4], fontSize: 9, rowH: 0.24, margin: 0.02 });
    const agg = {};
    ab.forEach((r) => { const k = `${r.robot} / ${r.obs}`; (agg[k] = agg[k] || []).push(r); });
    const m = (rs, k) => (rs.reduce((a, r) => a + r[k], 0) / rs.length).toFixed(2);
    table(s, [["force masked (same 150 episodes)", "placed", "-> masked", "crushed", "-> masked"],
              ...Object.entries(agg).map(([k, rs]) => [`${k} (${rs.length})`, m(rs, "placed"), m(rs, "placed_abl"),
                                                         m(rs, "crushed"), m(rs, "crushed_abl")])],
          { x: 0.6, y: 4.0, w: 7.9, colW: [3.5, 1.1, 1.1, 1.1, 1.1], fontSize: 9, rowH: 0.22, margin: 0.02 });
  }
  card(s, 8.75, 1.3, 3.95, 5.4, "reading", "FFF4E0");
  text(s, bullets(ABLATION_BULLETS), { x: 8.95, y: 1.5, w: 3.6, h: 5.1, fontSize: 10.5, paraSpaceAfter: 4, color: C.text2 });
  notes(s, "Intervals: hierarchical bootstrap (resample seeds, then episodes within each seed; 10 000 draws), analysis/rl_stats.py -> report/generated/rl_stats.json. Ablation: svc/rl/ablate_force.py re-runs the deterministic full-task evaluation (episode seeds 10000-10149, the same as eval.json) with the policy's force features set to their training mean (0 after VecNormalize); the environment is rebuilt per evaluation chunk as in train_ppo.evaluate, and the unmasked re-run reproduces eval.json on 150/150 episodes (the 2026-11-11 first pass used one env for all 150 and matched only 51-63 scenes; kept as ablate_force_v1_unpaired.jsonl). Re-run on the login node 2026-11-12 (6 low-priority processes), results in <run>/ablate_force.jsonl.");

  s = content("Tasks where force is necessary", "RL: sensor replacement");
  if (fs.existsSync(P("report/figures/fig_rl_tasks.png"))) {
    await fitImage(s, P("report/figures/fig_rl_tasks.png"), 0.6, 1.3, 7.9, 3.6, "force-necessary tasks RL");
  } else {
    card(s, 0.6, 1.3, 7.9, 3.6, "tasks pending", "F4F4F2");
    text(s, "RL runs on weight sorting (seeds 0-2) and peg insertion (seeds 0-2) run first in the queue from 2026-11-11 23:00; the figure appears here when their evaluations are written.", { x: 0.9, y: 2.4, w: 7.3, h: 1.2, fontSize: 13, color: C.text2 });
  }
  {
    const rb = readJSON("data/rl_tasks/rule_baselines.json") || {};
    const ws = rb.weight_sort_ur5e_leap || {}, wp = rb.wipe_vx300s || {};
    const g = (o, k) => (o && o[k] !== undefined ? fmt(o[k]) : "-");
    table(s, [["rule policy (feasibility)", "blind", "svc", "true force"],
              ["weight sort: right tray called (UR5e+LEAP, 12 ep.)", g(ws.blind, "weight_call"), g(ws.svc, "weight_call"), g(ws.oracle, "weight_call")],
              ["wipe: coverage (ViperX, 8 ep.)", g(wp.blind, "coverage"), g(wp.svc, "coverage"), g(wp.oracle, "coverage")],
              ["wipe: relative force error", g(wp.blind, "force_rel_rmse"), g(wp.svc, "force_rel_rmse"), g(wp.oracle, "force_rel_rmse")]],
          { x: 0.6, y: 5.05, w: 7.9, colW: [4.3, 1.2, 1.2, 1.2], fontSize: 9, rowH: 0.24, margin: 0.02 });
  }
  card(s, 8.75, 1.3, 3.95, 5.4, "why these tasks", "E8EEF8");
  text(s, bullets([
    "Weight sorting: same-looking light / heavy objects go to trays 12 cm apart; only the felt weight decides, blind can at best guess",
    "Peg insertion: hole uncertain by 5 mm, 1.5 mm clearance, jamming above 25 N fails; localise by touch",
    "Wiping: hold 5-15 N on a plate of unknown height and tilt while sweeping",
    "Rules confirm force decides: svc payload sorts 100 % vs 62 % blind; svc wipe 50 % coverage vs 2 % blind",
    "RL weight sorting (gripper, 3 seeds): svc 0.43 on the right tray vs blind 0.17 (+0.26 [0.14, 0.37]); right tray for 0.89-0.99 of objects it puts down, blind near chance",
    "Masking only the payload-mass estimate sends tray choice to chance; masking only the wrench does not: current suffices, but the oracle lacked a mass feature (not yet a fair comparison)",
    "Peg insertion as configured is solved blind (0.96): not force-necessary yet",
  ]), { x: 8.95, y: 1.5, w: 3.6, h: 5.1, fontSize: 10.5, paraSpaceAfter: 4, color: C.text2 });
  notes(s, "Source: data/rl_tasks/rule_baselines.json (rule policies, 2026-11-05) and data/rl_tasks/<task>/<robot>/<obs>*_s<k>/eval.json via analysis/rl_results.py (report/generated/rl_tasks.tex). The figure is drawn once block D evaluations exist.");

  // svc improvements
  divider("Improving the svc force channel", "Five additions motivated by the RL traces; each measured against ground truth on scripted replays, every variant logged", "svc improvements");
  s = content("Five improvements to the force-from-current channel", "svc improvements");
  [["weight", "1  Payload compensation", "Estimate the held object's mass during the lifted carry; report the contact-only wrench W - m g, and m itself"],
   ["route", "2  Pose-dependent bias fit", "Recursive least squares on contact-free steps: residual ~ Phi(q) theta (Fourier features of the joints), subtracted"],
   ["wave", "3  Fast contact onset", "Unfiltered observer state high-passed against 0.2 s; upward part, peak over the control period"],
   ["hand", "4  Grip calibration (tested, off)", "Per-finger / per-jaw gain (through zero, Huber-robust) fitted on rollouts: it raised the median grip error on both hands, so it is off by default"],
   ["dice", "5  Confidence", "P(contact) from the residual chi^2 vs the calibrated sigma; 1-sigma force uncertainty through the Jacobian"]]
    .forEach(([k, head, body], i) => {
      const y = 1.35 + i * 1.05;
      card(s, 0.6, y, 12.1, 0.92, "improvement " + i);
      circleIcon(s, k, 0.8, y + 0.12, 0.68, i % 2 ? HEX.accent1 : HEX.accent2, "improvement " + i);
      text(s, head, { x: 1.7, y: y + 0.1, w: 3.6, h: 0.72, fontSize: 15, bold: true, valign: "middle" });
      text(s, body, { x: 5.3, y: y + 0.1, w: 7.2, h: 0.72, fontSize: 12.5, color: C.text2, valign: "middle" });
    });
  text(s, "Why: touchdown read as a drop of the payload's weight; 4-6 N lateral bias in the UR5e carry; impacts under-read 33 vs 280 N and 1-2 steps late; biased finger forces; the policy could not tell contact from noise.",
    { x: 0.6, y: 6.6, w: 12.1, h: 0.35, fontSize: 11.5, italic: true, color: C.accent1 });
  notes(s, "All in svc/rl/svc_channel.py; the old channel is kept as the 'svc_basic' observation set for the ablation. Each piece can be switched off (SVCPlusConfig).");

  s = content("svc channel vs ground truth, every variant", "svc improvements");
  const sp = ["vx300s", "ur5e_leap", "vx300s_leap"].map((r) => [r, readJSON(`data/svc_plus/${r}.json`)]);
  const rows = [["robot", "variant", "wrench err free [N] (med)", "carry contact-only err [N] (med)", "payload err", "touch latency [steps]", "false alarm in carry", "P(contact) AUC"]];
  for (const [r, j] of sp) {
    if (!j) { rows.push([r, "(not run yet)", "", "", "", "", "", ""]); continue; }
    for (const v of ["basic", "plus", "plus_nobias", "plus_nopayload", "plus_onset_norm", "plus_prior0.01", "plus_prior1", "plus_calib"]) {
      const x = j.results[v];
      if (!x) continue;
      rows.push([r, v + (x.blown_share ? ` (${Math.round(100 * x.blown_share)} % blown)` : ""), fmt(x.wrench_med_free ?? x.wrench_rms_free, 1), fmt(x.contact_med_carry ?? x.contact_rms_carry, 1), fmt(x.payload_err, 2),
        fmt(x.touch_latency, 1), fmt(x.false_carry, 2), fmt(x.contact_auc, 2)]);
    }
  }
  table(s, rows, { x: 0.6, y: 1.3, w: 12.1, colW: [1.3, 1.6, 1.7, 2.0, 1.2, 1.5, 1.4, 1.4], fontSize: rows.length > 16 ? 8 : 10,
    rowH: rows.length > 16 ? 0.21 : undefined, margin: rows.length > 16 ? 0.02 : 0.05 });
  notes(s, "Source: data/svc_plus/<robot>.json from analysis/svc_channel_report.py (scripted pick-and-place replays, same seeds for every variant so the physics is identical; medians over steps and episodes because true impacts reach a few hundred N). Improved vs basic: ViperX free-motion wrench error 1.65 -> 0.58 N, contact-only carry 1.27 -> 0.95 N, payload error 38 -> 13 %, touchdown latency 1 -> 0 steps; UR5e + LEAP 5.6 -> 3.5 N, 5.8 -> 4.2 N, 39 -> 15 %; ViperX + LEAP 4.4 -> 1.8 N, 4.9 -> 4.4 N, 32 -> 23 %. P(contact) AUC 0.93-0.97. Ablations: no bias fit or no payload removal is worse on every robot; prior 0.01 overfits; grip calibration raises the median grip error on both hands (UR5e 4.4 -> 7.5 N), so it is off. One UR5e replay in 12 diverges (blown).");

  s = content("svc channel on one episode", "svc improvements");
  await fitImage(s, P("outputs", "figures", "svc_plus", "vx300s_plus.png"), 0.6, 1.3, 6.0, 5.4, "svc plus ViperX episode");
  await fitImage(s, P("outputs", "figures", "svc_plus", "ur5e_leap_plus.png"), 6.7, 1.3, 6.0, 5.4, "svc plus UR5e episode");
  notes(s, "Top: Fz at the grasp point, true vs the improved svc (contact-only after the payload estimate). Middle: grip. Bottom: onset and 10 x P(contact) against the true tray force.");

  // tasks
  divider("More tasks where touch is necessary", "Weight sorting, peg-in-hole insertion, force-controlled wiping -- built and rule-checked; weight sorting trained", "New tasks");
  s = content("Three new tasks (same robots, sensors, observation sets)", "New tasks");
  [["weight", "Weight sorting", "Same-looking objects, light (gripper 50-120 g, hand 100-250 g) or heavy (250-350 g / 600-900 g): light to tray A, heavy to tray B 12 cm further. Only the felt weight tells which; blind can at best guess.", "3 robots"],
   ["cross", "Peg-in-hole", "ViperX holds a 44 mm cylinder peg over a hole with 1.5 mm clearance; the hole is +-5 mm uncertain, camera 3 mm noise. Feel the rim, slide in, do not jam (> 25 N).", "ViperX gripper"],
   ["broom", "Force-controlled wiping", "Press at a target force (5-15 N, given) on a plate of unknown height (+-3 cm) and tilt (+-5 deg) while sweeping 18 cm; score = coverage in the +-25 % band.", "ViperX gripper / ViperX + LEAP"]]
    .forEach(([k, head, body, rob], i) => {
      const x = 0.6 + i * 4.1;
      card(s, x, 1.4, 3.8, 4.6, "task " + head);
      circleIcon(s, k, x + 0.3, 1.7, 0.85, [HEX.accent2, HEX.accent1, HEX.accent4][i], "task " + head);
      text(s, head, { x: x + 0.3, y: 2.75, w: 3.2, h: 0.5, fontSize: 19, bold: true, fontFace: THEME.headFontFace });
      text(s, body, { x: x + 0.3, y: 3.3, w: 3.2, h: 2.1, fontSize: 12.5, color: C.text2 });
      text(s, rob, { x: x + 0.3, y: 5.45, w: 3.2, h: 0.4, fontSize: 12, bold: true, color: C.accent3 });
    });
  text(s, "Not the UR5e for wiping: its stiff position servos reach ~37 N within 1 mm of contact; lowering the gains gave 37-82 mm tracking errors. A 5-15 N band needs impedance control -- itself a finding.",
    { x: 0.6, y: 6.15, w: 12.1, h: 0.6, fontSize: 12.5, italic: true, color: C.accent1 });
  notes(s, "Code: svc/rl/weight_sort_env.py, peg_env.py, wipe_env.py, registry svc/rl/tasks.py, train with python -m svc.rl.train_ppo --task NAME. Building them found three physical constraints: the gripper's jaws close to 12 mm and squeeze with 300 N/m, so a 9 mm peg is never touched and a 12 mm one slips (0.65 N per jaw): the peg is 22 mm in radius (about 3 N per jaw). Relative weight classes were too subtle on light objects (0.3 N on the foam cube): absolute classes with a 2-4 N gap. A one-step contact flicker is not a drop: the peg counts as lost only after moving 3 cm from where the jaws took it.");

  s = content("Rule policies show where force information matters", "New tasks");
  const rb = readJSON("data/rl_tasks/rule_baselines.json") || {};
  const pick = (k, o, m) => (rb[k] && rb[k][o] && rb[k][o][m] !== undefined ? rb[k][o][m] : 0);
  s.addChart(pres.charts.BAR, ["blind", "svc", "oracle"].map((o) => ({ name: o, labels: ["sort: weight called right (UR5e)", "wipe: coverage (ViperX)", "wipe: coverage (ViperX+LEAP)"],
    values: [pick("weight_sort_ur5e_leap", o, "weight_call"), pick("wipe_vx300s", o, "coverage"), pick("wipe_vx300s_leap", o, "coverage")] })),
  Object.assign({ x: 0.6, y: 1.35, w: 7.6, h: 5.2, barDir: "col", barGrouping: "clustered", valAxisMinVal: 0, valAxisMaxVal: 1,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", chartColors: [OBSC.blind, OBSC.svc, OBSC.oracle],
    showLegend: true, legendPos: "b", showTitle: true, title: "hand-written rules (not RL): 6-12 episodes each" }, chartText()));
  card(s, 8.5, 1.35, 4.2, 5.2, "rule reading");
  text(s, bullets([
    "Weight sort: the svc payload estimate classifies every object (1.00), blind guesses (0.62)",
    "Wipe (ViperX): blind presses too hard in 7/8; svc force rule wipes 3/8 at 0.48 relative force error; oracle 8/8 at 0.24",
    "Peg: straight down onto the true hole inserts 6/10, onto the camera's estimate 2/10: hole localisation by touch is the task",
    "These check feasibility and that force matters; the RL runs are the real test",
  ]), { x: 8.75, y: 1.6, w: 3.75, h: 4.8, fontSize: 12.5, paraSpaceAfter: 6, color: C.text2 });
  notes(s, "Source: data/rl_tasks/rule_baselines.json. Grasp task rules for comparison: old task blind = svc = oracle = 0.70; tray +-5 cm: 0.45 / 0.50 / 0.55; with unseen width and a force-targeted grip rule: 0.46 / 0.29 / 0.46 -- the crude rules do not show the gap there, which is why RL is used.");

  // reward variants and plan
  divider("Reward designs, algorithms and the run plan", "Every reward and cost variant, SAC vs PPO, every run logged with its config, videos and graphs", "Plan");
  s = content("Reward and cost variants (all logged per run)", "Plan");
  table(s, [
    ["variant", "terms", "what it tests"],
    ["shaped (default)", "potential-based shaping + outcomes (+10 / -5 / -3) + squeeze cost + press penalty + time cost", "the design used so far (policy-invariant shaping, Ng et al. 1999)"],
    ["sparse", "outcomes + time cost only", "the hardest to learn; the cleanest test of what force buys"],
    ["no_squeeze", "shaped without the squeeze cost", "does the policy learn fragility only from crushing?"],
    ["gentle", "shaped + impact cost at touchdown + doubled squeeze cost", "handling quality, where force should help most"],
    ["success_heavy", "+20 placed / -10 crushed", "outcome terms dominate the shaping"],
    ["dense", "classic non-potential distance-to-sub-goal reward", "baseline known to create local optima (hovering)"],
  ], { x: 0.6, y: 1.35, w: 12.1, colW: [2.0, 5.6, 4.5], fontSize: 11.5 });
  text(s, "Algorithms: PPO (on-policy, main) and SAC (off-policy, replay buffer, entropy-tuned) on the same tasks; run directory tag obs[-reward][-algo], config.json with every argument.",
    { x: 0.6, y: 5.6, w: 12.1, h: 0.8, fontSize: 13, color: C.text2 });
  notes(s, "svc/rl/rewards.py holds RewardConfig and the variant table; train_ppo --reward NAME --algo ppo|sac. Every run writes config.json, progress.csv (all outcome shares every 200 k steps), checkpoints, eval.json (outcomes, per-object rates, task metrics).");

  s = content("Run plan (written, not yet submitted)", "Plan");
  table(s, [
    ["block", "what", "runs", "jobs (64 CPUs each)"],
    ["A", "grasp (redesigned), 3 robots x {blind, svc, svc_basic, oracle, current} x seeds 0-2, PPO", "45", "12"],
    ["B", "reward ablation: grasp, ViperX + UR5e x {blind, svc, oracle} x 6 variants (incl. no_miss)", "36", "9"],
    ["C", "SAC on grasp, ViperX x {blind, svc, oracle} x 2 seeds", "6", "2"],
    ["D", "weight_sort (3 robots), peg_insert (ViperX), wipe (ViperX, ViperX + LEAP) x 4 observation sets x 3 seeds", "72", "18"],
    ["M", "videos + simple graphs for every finished run (GPU node for EGL rendering)", "all", "1 per batch"],
  ], { x: 0.6, y: 1.35, w: 12.1, colW: [0.9, 8.2, 1.2, 1.8], fontSize: 12 });
  card(s, 0.6, 4.6, 12.1, 1.9, "capping card", "E5F2F2");
  circleIcon(s, "server", 0.85, 4.85, 0.8, HEX.accent2, "capping");
  text(s, [{ text: "Shared-cluster courtesy: ", options: { bold: true } },
    { text: "every job is capped at 64 CPUs (half a 128-core node: 4 runs x 16 env processes + 4 learners). Measured load before the cap was 35-40 cores per node; SLURM does not pin processes to the job's cores, so process counts are kept at the request. A 128-CPU request had waited 8 h behind another user's 2-CPU job." }],
    { x: 1.9, y: 4.75, w: 10.6, h: 1.65, fontSize: 13, valign: "middle" });
  notes(s, "outputs/cmds/rl_plan.py writes outputs/cmds/plan/<block>_<k>.txt and plan.md; --submit A --part gpu-h100 chains a block (each job queued twice so runs stopped at the 10.5 h budget resume). GPU health was checked: no ECC errors, no hardware slowdown; RL trains on CPUs, the GPU only satisfies the QOS.");

  s = content("Every run carries its own media", "Plan");
  await fitImage(s, P("data", "rl", "vx300s", "svc_s7", "media", "curve.png"), 0.6, 1.3, 6.0, 3.3, "run curve example");
  await fitImage(s, P("data", "rl", "vx300s", "svc_s7", "media", "ep10000_placed", "summary.png"), 6.7, 1.3, 6.0, 5.3, "run summary example");
  text(s, bullets([
    "python -m svc.rl.run_media <run dir>: curve.png (all outcomes vs steps)",
    "first success and first failure on fixed seeds: camera.mp4, force.mp4 (synced graph: what the policy sees vs the truth), summary.png",
    "README.md in media/ names the run, checkpoint, config and seeds",
  ]), { x: 0.6, y: 4.75, w: 6.0, h: 1.9, fontSize: 12.5, paraSpaceAfter: 5, color: C.text2 });
  notes(s, "Videos need EGL, which only the GPU nodes have (the login node has neither EGL nor OSMesa), so media is rendered in a small GPU-node job.");

  // ================================================================== ENGINEERING LOG + LIMITS
  divider("Engineering log, limitations and next steps", null, "Wrap-up");
  s = content("Engineering log: estimator and policies", "Wrap-up");
  table(s, [
    ["problem", "symptom", "fix"],
    ["velocity noise in the observer", "4 N m residual floor (Panda)", "25 ms output low-pass (1.0 N m)"],
    ["friction model error", "0.9 N m residual, ViperX elbow", "online friction ID on free sliding"],
    ["ghost blobs", "P = 0.27 with zero evidence", "zero-anchored Hill curve"],
    ["tuning rule", "'best F1' chose 27 % false alarms", "best F1 with false alarms <= 5 %"],
    ["learned term looked good", "window-level split leaked episodes", "episode-level split; term off"],
    ["wrist-camera arrows", "half the 128-px image", "cap at 15 % of the width"],
    ["OpenCV 5 overlay crash", "addWeighted rejected a NumPy alpha", "cast to float; eval-only re-scoring"],
    ["disk at 89 %", "99 GB on shared /export", "finished data to node-local NVMe"],
    ["analysis slip", "epoch 40 vs 50 across different seeds", "tables generated from logs keyed by seed"],
  ], { x: 0.6, y: 1.3, w: 12.1, colW: [3.4, 4.2, 4.5], fontSize: 11 });
  notes(s, "More rows in the report (06_runs.tex): friction ID on the gripper (excluded), LIBERO hand false alarms (theta 64, T 10), replay divergence flags (qpos only), robosuite 1.4 vs 1.5 specs, DataLoader pickling, G0 weights not saved, square blob edges, int32 overflow in the marker render, silent render failure, CPU partition starvation.");

  s = content("Engineering log: the RL study", "Wrap-up");
  table(s, [
    ["problem", "symptom", "fix"],
    ["command-file race", "12 jobs failed in 0 s running half-rewritten files", "frozen read-only copies; job fails if any line fails"],
    ["sparse checkpoints", "resume lost up to 5 M steps", "checkpoint every 1 M + clean stop before 12 h"],
    ["slow training", "0.6 M steps/h (plan replays)", "handover-state bank: ~3x"],
    ["reference grip 1.3e-7 N", "-1e6 returns", "references > 0.5 N only; capped squeeze cost"],
    ["blind = force (matrix v1)", "every channel ~0.75", "in-hand occlusion, unseen width, uncertain tray"],
    ["bias-fit prior 0.01", "15-21 N carry error", "prior 1 (ridge)"],
    ["grip calibration intercept", "empty hand read 9 N", "gain through zero, Huber on steady holds"],
    ["peg too thin / too thick", "never touched / slipped", "radius from the jaw stop and servo stiffness (22 mm)"],
    ["128-CPU request", "8 h pending behind a 2-CPU job", "64-CPU cap"],
  ], { x: 0.6, y: 1.3, w: 12.1, colW: [3.2, 4.3, 4.6], fontSize: 11 });


  // ================================================================== RESULTS AFTER 2026-11-13 (v2)
  divider("Results after 2026-11-13", "Cross-sensor, noise-matched, weight sorting with every set, out-of-range masses, and the audit", "Results 11-16");

  s = content("The contact image is a sensor-agnostic interface (D1)", "Results 11-16");
  table(s, [
    ["trained on", "tested with", "success", "change vs matched source (95 % CI)", "seeds"],
    ["current (svc_point)", "perfect contact", "0.914 -> 0.911", "-0.003 [-0.034, +0.031]", "5"],
    ["perfect contact (oracle)", "current", "0.804 -> 0.721", "-0.083 [-0.157, -0.023]", "5"],
    ["current", "nothing drawn", "0.914 -> 0.333", "-0.59 [-0.81, -0.41]", "3"],
    ["perfect contact", "nothing drawn", "0.804 -> 0.313", "-0.52 [-0.92, -0.25]", "3"],
  ], { x: 0.6, y: 1.3, w: 12.1, colW: [2.9, 2.4, 2.2, 3.6, 1.0], fontSize: 13 });
  text(s, bullets([
    "Same weights, only the contact source swapped at test time (svc/cross_eval.py); paired hierarchical bootstrap over seeds and tasks",
    "Deployed on perfect contact, the current-trained policy beats the perfect-trained one by +0.107 [+0.022, +0.195]",
    "Noise-matched training (perfect contact drawn through the estimator's fitted error model, 5 seeds): the swap drop is gone (+0.002 [-0.033, +0.040]) but the level stays 0.80 vs 0.914 (-0.115 [-0.254, +0.003]), seed sd 0.16 vs 0.025",
    "Ruled out as the cause: flicker (true contact 2.7 switches/episode, estimator 3.0) and overlay coverage (noise-matched 0.93 % of wrist pixels, current 0.85 %, perfect 3.10 %)",
    "Open: error timing (the model flickers 1.8x as often as the estimator), motion-correlated errors, and the hand group (oracle draws it in 22 % of frames, estimator detects it in 6 %)",
  ]), { x: 0.6, y: 3.6, w: 12.1, h: 3.2, fontSize: 13, paraSpaceAfter: 6, color: C.text2 });

  s = content("Weight sorting by tray accuracy, every observation set", "Results 11-16");
  table(s, [
    ["obs set", "placed (all 3 seeds)", "learned seeds", "placed (learned)", "tray accuracy per seed", "strategy"],
    ["svc", "0.431", "3/3", "0.431", "0.99 / 0.90 / 0.99", "sorts (p < 1e-10 per seed)"],
    ["oracle_plus (oracle + true mass, onset, contact)", "0.433", "3/3", "0.433", "0.99 / 0.93 / 0.99", "sorts"],
    ["svc_h10 (10-step history)", "0.342", "3/3", "0.342", "0.96 / 0.97 / 0.98", "sorts"],
    ["blind", "0.173", "3/3", "0.173", "0.45 / 0.66 / 0.31", "one tray per seed"],
    ["oracle (true wrench, no mass)", "0.087", "3/3", "0.087", "0.37 / 0.30 / 0.33", "always the far tray"],
    ["cat (Current-as-Touch recipe)", "0.082", "1/3", "0.247", "0.50", "one tray"],
    ["current (raw torques)", "0.073", "1/3", "0.220", "0.41", "one tray"],
    ["svc_basic", "0.056", "2/3", "0.083", "0.42 / 0.35", "one tray"],
  ], { x: 0.6, y: 1.3, w: 12.1, colW: [3.9, 1.7, 1.3, 1.5, 1.9, 1.8], fontSize: 12 });
  text(s, bullets([
    "svc matches an ideal sensor given the same mass feature (0.43 vs 0.43) and does not beat it; the history did not help",
    "Every set without a mass feature sorts at chance by always choosing one tray; cat / current / svc_basic also lost 2 of 3 seeds to training collapse (100 % timeouts after the full 8 M steps)",
    "Out-of-range masses: svc tray accuracy 0.94-1.00 with lighter light / heavier heavy objects, 0.77-0.80 with a narrowed gap; no-mass sets 0.17-0.67",
  ]), { x: 0.6, y: 5.0, w: 12.1, h: 1.9, fontSize: 13, paraSpaceAfter: 6, color: C.text2 });

  s = content("Audit of the whole project (2026-11-16): what was found", "Results 11-16");
  table(s, [
    ["issue", "where", "effect", "status"],
    ["friction ID can learn a contact as friction", "svc_estimator.py residual(): P(contact) < 0.2 gate lags", "weak / starting contacts hidden", "v2 innovation gate measured on held-out episodes: no change (F1 / FA / error identical); v1 kept"],
    ["particles reset on one weak step", "_update_group(): reset at P_inst < 0.5", "location memory lost", "v2 hold measured: no gain, detection 50 ms later on one jaw; v1 reset kept"],
    ["imitation oracle != estimator picture", "conditions.py: opacity 1.0, raw forces, hand group 22 % vs 6 %", "svc > oracle had a confound", "tested 11-19: fingers-only oracle 0.898 = svc 0.914; the hand group explains the gap"],
    ["RL eval scene depends on chunking", "grasp_env.reset(): extra draw once the bank has 8 states", "fair now, fragile", "fixed; all 94 runs re-evaluated 11-18: no conclusion changes"],
    ["weight-sort headline mixes collapse and sensing", "cat / current / svc_basic: 2 of 3 seeds never learned", "overstates the gap", "tray accuracy reported (audit_rl_weight_sort.py)"],
    ["documents lagged the results", "paper, report, website at 11-13: 'oracle flickers', 'in training'", "refuted / stale statements", "paper_v2.tex, main_v2.tex, website update page"],
    ["location error conditional on detection", "offline.score(): true-positive steps only", "wording", "stated"],
    ["every cheat-sheet number re-derived from its JSON / log", "estimator, sweep (exact permutation p = 0.004), x-sensor, F/T, RL", "all reproduce", "verified; 25 + 3 tests pass"],
  ], { x: 0.6, y: 1.3, w: 12.1, colW: [3.0, 3.6, 2.4, 3.1], fontSize: 11 });

  // ================================================================== FINAL RESULTS 2026-11-17..19 (v3)
  divider("Final results (11-17 to 11-19)", "Oracle controls, estimator sensitivity, a learned baseline, the guarded channel, and the RL re-evaluation", "Final results");

  s = content("Why perfect contact trained worse: the hand group", "Final results");
  s.addChart(pres.charts.BAR, [{ name: "success on its own overlay", labels: ["oracle (full)", "oracle, fingers only", "oracle, opacity 0.85", "oracle, 0.85 + smooth arrows", "SVC point"],
    values: [0.804, 0.898, 0.826, 0.817, 0.914] }], Object.assign({ x: 0.6, y: 1.3, w: 6.2, h: 4.4, barDir: "col",
    chartColors: [HEX.accent4, HEX.accent1, HEX.accent3, HEX.accent3, HEX.accent2], varyColors: true, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
    valAxisMinVal: 0.6, valAxisMaxVal: 1.0, showLegend: false, showTitle: true, title: "LIBERO-Object success, trained and tested on the same overlay (5 seeds)" }, chartText()));
  text(s, bullets([
    "Three controls each remove one difference between the oracle and the estimator's picture (5 seeds each)",
    "Drawn on the fingers only, perfect contact reaches 0.898: the same as SVC (Welch p = 0.69), above the full oracle (one-sided permutation p = 0.044; suggestive at 5 seeds)",
    "Opacity 0.85 (0.826) and smoothed arrows (0.817) change nothing",
    "Likely mechanism: a blob on the Panda hand hides the gripper in the 128 x 128 wrist view",
    "New claim: SVC does not beat perfect contact; it matches perfect contact drawn on the same groups",
    "Transfer is separate: every control still drops when shown SVC (0.46-0.76, sd 0.23-0.26), the noise effect the noise-matched model removed",
  ]), { x: 7.1, y: 1.35, w: 5.7, h: 5.4, fontSize: 13, paraSpaceAfter: 6, color: C.text2 });
  notes(s, "Controls: jobs 36428-36433, svc/train_controls.py, svc/cross_eval_v2.py. Seeds own: fingers 0.900 0.950 0.940 0.925 0.775; a85 0.690 0.845 0.810 0.925 0.860; smooth 0.920 0.890 0.885 0.830 0.560. On SVC: fingers 0.760, a85 0.458, smooth 0.589.");

  s = content("Estimator sensitivity and a learned baseline", "Final results");
  table(s, [
    ["setting (one changed at a time)", "ViperX F1", "ViperX false al.", "LEAP F1", "LEAP false al."],
    ["defaults (K 40, filter 25 ms, mu 0.6, 300 particles, 6 edges)", "0.598", "1.60 %", "0.945", "0.31 %"],
    ["K 20 / 80", "0.581 / 0.585", "1.72 / 2.43 %", "0.928 / 0.952", "0.48 / 0.26 %"],
    ["output filter 0 / 50 ms", "0.592 / 0.581", "1.66 / 1.71 %", "0.945 / 0.913", "0.31 / 0.63 %"],
    ["mu 0.4 / 0.8", "0.587 / 0.611", "1.68 / 1.50 %", "0.945 / 0.945", "0.31 / 0.31 %"],
    ["particles, cone edges, smoothing", "0.592-0.600", "1.59-1.62 %", "0.940-0.947", "0.30-0.35 %"],
  ], { x: 0.6, y: 1.3, w: 12.1, colW: [4.9, 1.8, 1.8, 1.8, 1.8], fontSize: 12 });
  table(s, [
    ["learned torque model (MLP, 8-step q, qdot, current; same 50 calibration episodes)", "residual RMSE vs observer", "contact AUC observer", "contact AUC learned"],
    ["ViperX 300 s", "2-4x worse", "0.958", "0.486 (chance)"],
    ["LEAP hand", "2-8x worse", "0.969", "0.988"],
  ], { x: 0.6, y: 4.0, w: 12.1, colW: [5.5, 2.4, 2.1, 2.1], fontSize: 12 });
  text(s, bullets([
    "F1 moves by at most 0.017 (ViperX) and 0.032 (LEAP); only K and the filter matter, in opposite directions on the two robots",
    "On the arm, load and posture dominate the torque and 50 episodes cannot teach what the physics model knows; on light fingers a learned residual is a credible add-on",
  ]), { x: 0.6, y: 5.5, w: 12.1, h: 1.3, fontSize: 13, paraSpaceAfter: 6, color: C.text2 });

  s = content("RL re-evaluated, and the cold-start limit", "Final results");
  table(s, [
    ["task / robot", "obs set", "original", "deterministic reset", "cold start"],
    ["weight sort / ViperX", "svc", "0.43", "0.39 (tray acc. 0.96)", "0"],
    ["", "oracle_plus", "0.43", "0.38 (0.96)", "0"],
    ["", "svc_h10", "0.34", "0.28 (0.97)", "0"],
    ["", "blind", "0.17", "0.18 (0.56)", "0"],
    ["grasp / ViperX", "blind / svc / oracle / current", "0.56 / 0.57 / 0.49 / 0.57", "0.55 / 0.50 / 0.48 / 0.51", "0"],
    ["grasp / UR5e + LEAP", "blind / current / svc_basic / oracle", "0.00 / 0.33 / 0.25 / 0.12", "0.00 / 0.34 / 0.27 / 0.12", "0"],
    ["grasp / ViperX + LEAP", "blind / oracle / svc / current", "0.00 / 0.36 / 0.28 / 0.15", "0.00 / 0.41 / 0.32 / 0.17", "0"],
  ], { x: 0.6, y: 1.3, w: 12.1, colW: [2.6, 3.3, 2.4, 2.6, 1.2], fontSize: 12 });
  text(s, bullets([
    "Deterministic reset (all 94 runs, 150 episodes each): the scene now depends on the episode seed alone; every comparison holds",
    "Cold start (ready pose, no scripted approach, no tare): every policy places 0. Residual policies time out, hand policies lose or never reach the object",
    "Scope of every RL claim: the force-dependent part of a task (grip, carry, sort) on top of a scripted reach",
  ]), { x: 0.6, y: 4.95, w: 12.1, h: 1.9, fontSize: 13, paraSpaceAfter: 6, color: C.text2 });

  s = content("Hands: force makes the grasp learnable", "Final results");
  [["hand", "ViperX + LEAP grasp", "Blind 0 of 3 seeds learn; force channels 5 of 10 (oracle 2/3, svc 1/2, svc_basic 1/2, current 1/3), placing 0.45-0.62. The improved channel learns here, unlike on the UR5e. Not force-ablated."],
   ["tools", "Guarded channel, UR5e + LEAP", "Innovation gate + bias cap + divergence reset on 12 replays: AUC 0.955 unchanged, payload error 0.15 -> 0.30 kg, the one diverging replay diverges under every variant (likely the near-singular hand Jacobian). v1 kept."],
   ["times", "What did not learn", "Weight sorting with either LEAP embodiment: 0 for every set. Wiping with ViperX + LEAP: 0 wiped for blind, current, oracle; svc stopped at 6.7 of 8 M steps. Grasping is the bottleneck."],
   ["flag", "Cancelled", "Reward-variant and SAC chains (22 jobs, none started): single seeds on cells where even the oracle shows no gain."]]
    .forEach(([k, head, body], i) => {
      const y = 1.35 + i * 1.3;
      card(s, 0.6, y, 12.1, 1.15, "hands " + i);
      circleIcon(s, k, 0.8, y + 0.22, 0.7, i % 2 ? HEX.accent1 : HEX.accent2, "hands " + i);
      text(s, head, { x: 1.75, y: y + 0.1, w: 3.2, h: 0.95, fontSize: 15, bold: true, valign: "middle" });
      text(s, body, { x: 5.0, y: y + 0.08, w: 7.5, h: 1.0, fontSize: 12.5, color: C.text2, valign: "middle" });
    });

  s = content("Limitations (honest)", "Wrap-up");
  text(s, bullets([
    "Simulation only: datasheet servo model + domain randomisation + Wave A bus effects; backlash, cable forces and real current-sensing bandwidth not modelled",
    "Uncertainty is overconfident: 90 % region covers 70-80 % (conformal calibration planned)",
    "Weak contacts on stiff joints (ViperX jaws, Panda hand) are late or missed: an observability limit",
    "Policy evidence on one suite / one architecture (LIBERO-Object, BC-Transformer), high seed variance; no hardware result",
    "The full imitation oracle draws the Panda hand group; drawn on the fingers only it matches SVC. That explanation rests on 5 seeds (one-sided p = 0.044)",
    "RL starts from a scripted reach: from a cold start no policy completes any task",
    "RL: 3 seeds, one algorithm, memoryless policies (except h10); on the hands and on weight sorting the no-force sets fail partly by training collapse",
    "Fusion feasibility numbers are upper bounds (exact obstacle geometry, no occlusion)",
  ]), { x: 0.6, y: 1.4, w: 12.1, h: 5.2, fontSize: 15, paraSpaceAfter: 9, color: C.text2 });

  s = content("Next steps", "Wrap-up");
  [["wrench", "Hardware validation", "ViperX 300 s and LEAP hand: contact-free calibration motions, fit friction and current bias (the Wave A risks), check detection and weighing against a scale or one F/T sensor"],
   ["eyeopen", "Wrist-camera overlay on the real arm", "draw the estimate on a real wrist camera and retrain a policy from real demonstrations; the simulated policies do not transfer as they are"],
   ["route", "Learn the reach too", "every RL result sits on a scripted reach; a learned or planned approach would make the claims whole-task"],
   ["chart", "More seeds, second IL policy", "weight sort seeds 3-7; ACT or diffusion on LIBERO (coded, not run)"],
   ["lightbulb", "Learned residual for light hands", "the learned torque model ranked LEAP contacts better (AUC 0.99): combine it with the observer on hands"]]
    .forEach(([k, head, body], i) => {
      const y = 1.35 + i * 1.05;
      card(s, 0.6, y, 12.1, 0.92, "next " + i);
      circleIcon(s, k, 0.8, y + 0.12, 0.68, i % 2 ? HEX.accent1 : HEX.accent2, "next " + i);
      text(s, head, { x: 1.7, y: y + 0.1, w: 3.4, h: 0.72, fontSize: 15, bold: true, valign: "middle" });
      text(s, body, { x: 5.1, y: y + 0.1, w: 7.4, h: 0.72, fontSize: 13, color: C.text2, valign: "middle" });
    });

  s = pres.addSlide({ masterName: "SVC Section", sectionTitle: "Wrap-up" });
  s.addText("The servo bus can be the robot's sense of touch", { placeholder: "title" });
  s.addText("Contact located from current on three embodiments; drawn into images it lifts a policy from 0.72 to 0.91, as well as perfect contact drawn the same way; and as a software F/T channel it lets an RL policy sort objects by weight (tray accuracy 0.96, blind at chance) on top of a scripted reach.",
    { placeholder: "body" });

  // ================================================================== APPENDIX
  divider("Appendix", "Reproducing everything; where the files are", "Appendix");
  s = content("Where everything is", "Appendix");
  table(s, [
    ["what", "where"],
    ["estimator, simulation, rendering", "svc/estimator, svc/sim, svc/render"],
    ["RL tasks, svc channel, rewards", "svc/rl/{grasp_env, weight_sort_env, peg_env, wipe_env, tasks, svc_channel, rewards}.py"],
    ["training / evaluation", "python -m svc.rl.train_ppo --task --robot --obs --reward --algo --seed"],
    ["media per run", "python -m svc.rl.run_media <run dir>  ->  <run>/media/"],
    ["svc channel report", "python analysis/svc_channel_report.py --robot R  ->  data/svc_plus/R.json"],
    ["run plan", "python outputs/cmds/rl_plan.py [--submit BLOCK]"],
    ["RL runs and archives", "data/rl, data/rl_tasks, data/rl_pilot_v1..v11, data/rl_blockA_v1, data/rl_blockA_v2_free, data/rl_matrix_v1"],
    ["report and decks", "report/main_v3.tex, report/paper/paper_v3.tex, report/slides/SVC_final_v3.pptx (build_final_deck_v3.js)"],
  ], { x: 0.6, y: 1.35, w: 12.1, colW: [3.6, 8.5], fontSize: 12 });

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
}

main().catch((e) => { console.error(e); process.exit(1); });

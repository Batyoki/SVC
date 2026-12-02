// SVC progress deck (PowerPoint), built with pptxgenjs from the project's numbers and figures.
//   NODE_PATH=<dir with pptxgenjs, react-icons, react, react-dom, sharp> node report/slides/build_deck.js
// Writes report/slides/SVC_progress.pptx. Numbers below come from report/generated/*.tex and figures/*.json;
// update them here when a stage finishes, then rebuild.
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const { applyTheme } = require(process.env.APPLY_THEME);

const ROOT = path.resolve(__dirname, "..", "..");
const FIG = (f) => path.join(ROOT, "figures", f);
const OUT = path.join(__dirname, "SVC_progress.pptx");

// graphite + copper: copper is the current / touch signal, teal the estimator, amber the oracle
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
const W = 13.333, H = 7.5;

async function icon(Icon, color, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Icon, { color: "#" + color, size }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

async function main() {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE";
  pres.title = "SVC - Sensorless Visible Contact: progress review";
  pres.author = "BTP, IIT Dharwad";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;

  // ------------------------------------------------------------------ layouts
  pres.defineSlideMaster({
    title: "SVC Title", background: { color: C.text1 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.1, w: 11.7, h: 1.4, fontSize: 44, bold: true,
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
      { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.95, w: 11.0, h: 1.0, fontSize: 20,
        color: C.background2, valign: "top", align: "left", margin: 0 }, text: "" } },
    ],
    slideNumber: { x: 12.4, y: 6.95, w: 0.6, h: 0.35, fontSize: 10, color: C.background2, align: "right" },
  });
  pres.defineSlideMaster({
    title: "SVC Content", background: { color: C.background1 },
    margin: [0.5, 0.6, 0.6, 0.6],
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontSize: 32, bold: true,
        color: C.text1, valign: "middle", align: "left", margin: 0 }, text: "" } },
      { text: { text: "SVC  |  BTP progress review", options: { x: 0.6, y: 6.95, w: 6, h: 0.35, fontSize: 10,
        color: C.accent3, margin: 0 } } },
    ],
    slideNumber: { x: 12.1, y: 6.95, w: 0.6, h: 0.35, fontSize: 10, color: C.accent3, align: "right" },
  });

  // ------------------------------------------------------------------ helpers
  const ic = {};
  for (const [k, I, col] of [
    ["eye", fa.FaEyeSlash, HEX.lt1], ["money", fa.FaHandHoldingUsd, HEX.lt1], ["bolt", fa.FaBolt, HEX.lt1],
    ["cogs", fa.FaCogs, HEX.lt1], ["cross", fa.FaCrosshairs, HEX.lt1], ["cam", fa.FaCamera, HEX.lt1],
    ["robot", fa.FaRobot, HEX.lt1], ["check", fa.FaCheck, HEX.lt1], ["times", fa.FaTimes, HEX.lt1],
    ["wrench", fa.FaWrench, HEX.lt1], ["chart", fa.FaChartBar, HEX.lt1], ["layer", fa.FaLayerGroup, HEX.lt1],
    ["wave", fa.FaWaveSquare, HEX.lt1], ["brain", fa.FaBrain, HEX.lt1], ["flag", fa.FaFlagCheckered, HEX.lt1],
    ["db", fa.FaDatabase, HEX.lt1], ["hand", fa.FaHandPaper, HEX.lt1], ["dice", fa.FaDice, HEX.lt1],
  ]) ic[k] = await icon(I, col);

  const circleIcon = (s, key, x, y, d, color, name) => {
    s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color }, line: { color, width: 0 }, objectName: name + " circle" });
    const p = d * 0.25;
    s.addImage({ data: ic[key], x: x + p, y: y + p, w: d - 2 * p, h: d - 2 * p, objectName: name + " icon" });
  };
  const card = (s, x, y, w, h, name, fill = C.background2) =>
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill },
      line: { color: fill, width: 0 }, objectName: name });
  const text = (s, t, o) => s.addText(t, Object.assign({ isTextBox: true, margin: 0, fontSize: 14, color: C.text1, valign: "top" }, o));
  const content = (title, section) => {
    const s = pres.addSlide({ masterName: "SVC Content", sectionTitle: section });
    s.addText(title, { placeholder: "title" });
    return s;
  };
  const fitImage = (s, file, px, x, y, maxW, maxH, name) => {
    const r = px[0] / px[1];
    let w = maxW, h = maxW / r;
    if (h > maxH) { h = maxH; w = maxH * r; }
    s.addImage({ path: FIG(file), x: x + (maxW - w) / 2, y, w, h, altText: name, objectName: name });
    return { w, h, x: x + (maxW - w) / 2 };
  };
  const chartText = () => ({ catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, dataLabelFontSize: 11, catAxisLabelColor: HEX.dk2,
    valAxisLabelColor: HEX.accent3, dataLabelColor: HEX.dk1, valGridLine: { color: "DCE2EA", size: 0.5 },
    catGridLine: { style: "none" }, titleFontFace: "+mn-lt", titleFontSize: 14, titleColor: HEX.dk1 });

  // ================================================================== 1. title
  pres.addSection({ title: "Introduction" });
  let s = pres.addSlide({ masterName: "SVC Title", sectionTitle: "Introduction" });
  s.addText("SVC: Sensorless Visible Contact", { placeholder: "title" });
  s.addText("Seeing touch through servo current: contact estimation, visible overlays and visuomotor policies",
    { placeholder: "body" });
  text(s, "B.Tech Project, IIT Dharwad  |  Progress review, November 2026", { x: 0.8, y: 6.3, w: 9, h: 0.4, fontSize: 14, color: C.accent3 });
  [["bolt", HEX.accent1, "servo current"], ["cross", HEX.accent2, "contact posterior"], ["cam", HEX.accent4, "drawn into the image"]]
    .forEach(([k, col, lab], i) => {
      circleIcon(s, k, 0.8 + i * 2.2, 5.0, 0.7, col, "motif " + lab);
      text(s, lab, { x: 0.8 + i * 2.2 - 0.3, y: 5.75, w: 1.3, h: 0.35, fontSize: 12, color: C.background2, align: "center" });
    });
  s.addNotes("SVC turns the current every Dynamixel servo already reports into a contact estimate and draws it into the camera image, so an unmodified visuomotor policy can see touch.");

  // ================================================================== 2. problem
  s = content("Contact decides manipulation, but cameras cannot see it", "Introduction");
  const prob = [
    ["eye", HEX.accent5, "Hidden", "Contact happens behind the object, under a fingertip, or across a gap of a few millimetres."],
    ["money", HEX.accent3, "Costly to sense", "Tactile skins and force/torque sensors are expensive and fragile, and most low-cost arms have neither."],
    ["bolt", HEX.accent1, "Already measured", "Every Dynamixel servo reports its present current, and current is torque: the robot already feels contact."],
  ];
  prob.forEach(([k, col, head, body], i) => {
    const x = 0.6 + i * 4.1;
    card(s, x, 1.6, 3.8, 3.3, "problem card " + head);
    circleIcon(s, k, x + 0.35, 1.95, 0.85, col, "problem " + head);
    text(s, head, { x: x + 0.35, y: 3.0, w: 3.1, h: 0.5, fontSize: 20, bold: true, fontFace: THEME.headFontFace });
    text(s, body, { x: x + 0.35, y: 3.6, w: 3.1, h: 1.2, fontSize: 16, color: C.text2 });
  });
  text(s, "Can the servo bus be the robot's sense of touch, and can a policy use it?",
    { x: 0.6, y: 5.3, w: 12.1, h: 0.5, fontSize: 20, italic: true, color: C.accent1 });
  s.addNotes("Motivation: contact is the moment manipulation succeeds or fails, yet it is nearly invisible in images. Sensors exist but are expensive. The servo current is free.");

  // ================================================================== 3. idea
  s = content("The idea: contact from current, drawn into the image", "Introduction");
  fitImage(s, "fig_concept.png", [2131, 938], 0.6, 1.35, 12.1, 4.9, "Pipeline concept figure");
  text(s, "Only the policy's images change. No tactile hardware, and the estimator never looks at the scene.",
    { x: 0.6, y: 6.35, w: 12.1, h: 0.4, fontSize: 14, color: C.text2 });
  s.addNotes("Top: the pipeline. Bottom: real data from a held-out ViperX probe episode: elbow current, estimated vs true external torque, and the camera image before and after the overlay.");

  // ================================================================== 4. estimator pipeline
  pres.addSection({ title: "Method" });
  s = content("The estimator: five steps from current to a contact posterior", "Method");
  const steps = [
    ["Momentum observer", "External joint torque without accelerations; 25 ms output filter"],
    ["Online friction ID", "Recursive least squares on contact-free sliding motion"],
    ["Friction-cone fit", "Every surface point: which pushing force explains the torque?"],
    ["Particle filter", "Hill-curve detection; probability, location, force, covariance"],
    ["Render", "Gaussian blob (opacity = probability) and force arrow in the image"],
  ];
  steps.forEach(([head, body], i) => {
    const x = 0.6 + i * 2.48;
    s.addShape(pres.shapes.OVAL, { x: x + 0.75, y: 1.6, w: 0.75, h: 0.75, fill: { color: i === 4 ? C.accent1 : C.accent2 },
      line: { width: 0, color: i === 4 ? C.accent1 : C.accent2 }, objectName: `step ${i + 1} badge` });
    text(s, String(i + 1), { x: x + 0.75, y: 1.6, w: 0.75, h: 0.75, fontSize: 24, bold: true, color: C.background1, align: "center", valign: "middle" });
    if (i < 4) s.addShape(pres.shapes.LINE, { x: x + 1.6, y: 1.975, w: 1.6, h: 0, line: { color: HEX.accent3, width: 1.5, endArrowType: "triangle" }, objectName: `arrow ${i + 1}` });
    card(s, x, 2.6, 2.25, 2.4, `step ${i + 1} card`);
    text(s, head, { x: x + 0.15, y: 2.75, w: 1.95, h: 0.6, fontSize: 16, bold: true });
    text(s, body, { x: x + 0.15, y: 3.4, w: 1.95, h: 1.5, fontSize: 14, color: C.text2 });
  });
  card(s, 0.6, 5.35, 12.1, 1.15, "embodiments band", "FBEFE7");
  circleIcon(s, "robot", 0.85, 5.5, 0.85, HEX.accent1, "embodiments");
  text(s, [{ text: "Three embodiments, one estimator: ", options: { bold: true } },
    { text: "Trossen ViperX 300s gripper, LEAP hand (16 servos), Franka Panda in LIBERO. Only a robot YAML file and the MuJoCo model change." }],
    { x: 1.95, y: 5.5, w: 10.5, h: 0.85, fontSize: 15, valign: "middle" });
  s.addNotes("Observer: r = K(p - integral of known torques), so r tracks external torque. Friction ID only on free sliding, away from limits, gripper excluded. Cone fit by FISTA over all candidates at once. Hill curve gives exactly zero with zero evidence (no ghost blobs).");

  // ================================================================== 5. benchmarks
  s = content("Benchmarks built for the project", "Method");
  card(s, 0.6, 1.5, 6.3, 4.9, "probe card");
  circleIcon(s, "hand", 0.9, 1.8, 0.8, HEX.accent2, "probe");
  text(s, "Probe episodes", { x: 1.9, y: 1.9, w: 4.8, h: 0.6, fontSize: 20, bold: true, fontFace: THEME.headFontFace });
  text(s, [
    { text: "Random surface point of a random jaw or finger, obstacle placed exactly there", options: { bullet: true, breakLine: true } },
    { text: "Press 4-15 mm, hold, slide, retract; free motion as negatives", options: { bullet: true, breakLine: true } },
    { text: "Datasheet servo model: current quantisation, noise, k_t", options: { bullet: true, breakLine: true } },
    { text: "Per-episode randomisation of friction, damping, mass, k_t; the estimator keeps the nominal model", options: { bullet: true, breakLine: true } },
    { text: "LIBERO: 500 human demos replayed with servo-level logging and ground-truth contacts", options: { bullet: true } },
  ], { x: 0.95, y: 2.75, w: 5.7, h: 3.5, fontSize: 16, paraSpaceAfter: 10, color: C.text2 });
  [["0-49", "noise calibration"], ["50-99", "tuning (T, threshold)"], ["100-199", "test: every reported number"]].forEach(([n, lab], i) => {
    const y = 1.5 + i * 1.7;
    card(s, 7.3, y, 5.4, 1.45, "split " + n, i === 2 ? "E5F2F2" : C.background2);
    text(s, n, { x: 7.55, y: y + 0.2, w: 2.2, h: 1.0, fontSize: 36, bold: true, color: i === 2 ? C.accent2 : C.text1, valign: "middle" });
    text(s, lab, { x: 9.8, y: y + 0.2, w: 2.7, h: 1.0, fontSize: 15, color: C.text2, valign: "middle" });
  });
  s.addNotes("200 episodes per robot (ViperX, LEAP). Splits by episode. LIBERO: 500 human demos replayed with servo logging, tuned on demos 3-12, evaluated on 13-49.");

  // ================================================================== 6. H1 accuracy
  pres.addSection({ title: "Estimator results" });
  s = content("Held-out accuracy on three embodiments", "Estimator results");
  const groups = ["VX left jaw", "VX right jaw", "VX palm", "LEAP index", "LEAP middle", "LEAP ring", "LEAP thumb",
    "Panda left finger", "Panda right finger", "Panda hand"];
  const f1 = [0.687, 0.615, 0.761, 0.961, 0.945, 0.939, 0.947, 0.942, 0.913, 0.351];
  s.addChart(pres.charts.BAR, [{ name: "F1", labels: groups, values: f1 }], Object.assign(chartText(), {
    x: 0.6, y: 1.4, w: 8.4, h: 5.2, barDir: "bar", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
    valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0.0", showLegend: false, showTitle: true,
    title: "Detection F1 per contact group (held-out)", catAxisOrientation: "maxMin",
    chartColors: [HEX.accent3, HEX.accent3, HEX.accent3, HEX.accent2, HEX.accent2, HEX.accent2, HEX.accent2, HEX.accent1, HEX.accent1, HEX.accent1],
    objectName: "F1 chart",
  }));
  [["<= 2.6%", "false alarms on every group"], ["19-40 mm", "median location error"], ["F1 >= 0.94", "every LEAP finger"]].forEach(([n, lab], i) => {
    const y = 1.5 + i * 1.7;
    card(s, 9.4, y, 3.3, 1.45, "stat " + lab);
    text(s, n, { x: 9.6, y: y + 0.12, w: 2.9, h: 0.75, fontSize: 30, bold: true, color: C.accent1 });
    text(s, lab, { x: 9.6, y: y + 0.85, w: 2.9, h: 0.45, fontSize: 14, color: C.text2 });
  });
  text(s, "Colours: grey ViperX 300s, teal LEAP hand, copper Panda (LIBERO)", { x: 0.6, y: 6.55, w: 8.4, h: 0.3, fontSize: 11, color: C.accent3 });
  s.addNotes("LEAP fingers are easy: four light, dedicated servos per finger. ViperX jaws are hard: one gripper servo for both jaws and stiff, noisy arm joints. Panda hand contacts are rare and weak (recall 0.28): an observability limit, reported, not tuned away.");

  // ================================================================== 7. one episode
  s = content("One held-out episode, end to end", "Estimator results");
  const im = fitImage(s, "fig_process_vx300s.png", [2003, 1665], 0.6, 1.3, 7.2, 5.45, "Process figure for one episode");
  const bx = im.x + im.w + 0.4;
  [["a", "servo current: the only input"], ["b", "estimated vs. true external torque"], ["c", "P(contact) per group, true contact shaded"], ["d", "location error while detected"]]
    .forEach(([k, lab], i) => {
      text(s, [{ text: `(${k})  `, options: { bold: true, color: C.accent1 } }, { text: lab }],
        { x: bx, y: 1.6 + i * 0.85, w: 12.7 - bx, h: 0.7, fontSize: 15, color: C.text2 });
    });
  text(s, "The median-error test episode (ViperX 300s), not a picked best case.", { x: bx, y: 5.3, w: 12.7 - bx, h: 0.9, fontSize: 14, italic: true, color: C.accent3 });
  s.addNotes("Picked as the median-error episode by script, so it is representative.");

  // ================================================================== 8. observability
  s = content("Where is contact identifiable at all?", "Estimator results");
  fitImage(s, "fig_observability.png", [2033, 880], 0.6, 1.3, 12.1, 3.7, "Observability figure");
  [["Motion helps everywhere", "ViperX jaws 34 to 25 mm, LEAP thumb 31 to 17 mm (Cramer-Rao bound)"],
    ["Some places are hard or impossible", "Proximal links 21-33 mm; a fixed palm is unobservable, and the estimator says so"]]
    .forEach(([h, b], i) => {
      const x = 0.6 + i * 6.15;
      card(s, x, 5.2, 5.95, 1.4, "obs " + h);
      text(s, h, { x: x + 0.25, y: 5.3, w: 5.5, h: 0.45, fontSize: 16, bold: true });
      text(s, b, { x: x + 0.25, y: 5.8, w: 5.5, h: 0.7, fontSize: 14, color: C.text2 });
    });
  s.addNotes("The CRLB is used as an identifiability floor in the drawn covariance, not as a claim about error.");

  // ================================================================== 8b. Wave A
  s = content("Robustness to real-servo effects (Wave A)", "Estimator results");
  fitImage(s, "fig_wave_a_ladder.png", [2162, 1161], 0.6, 1.3, 8.0, 5.3, "Wave A realism ladder");
  [["harmless", "current lag, stale bus reads, k_t drift, encoder offsets", C.accent6],
    ["harmful", "current-sensor bias and load-dependent friction: palm false alarms up to 12%", C.accent5],
    ["12 ms", "impact detection; WidowX 250s transfers with F1 0.72-0.78", C.accent1]].forEach(([n, lab, col], i) => {
    const y = 1.5 + i * 1.7;
    card(s, 9.0, y, 3.7, 1.5, "wave stat " + n);
    text(s, n, { x: 9.2, y: y + 0.1, w: 3.3, h: 0.6, fontSize: 24, bold: true, color: col });
    text(s, lab, { x: 9.2, y: y + 0.72, w: 3.3, h: 0.7, fontSize: 13, color: C.text2 });
  });
  s.addNotes("ViperX test episodes regenerated under each effect. Next estimator work: online bias estimation and load-dependent friction. Upper-arm contacts are undetectable (observability). The 10 N gripper limit never binds (peak 7.6 N); a binding 2 N limit is harmless too.");

  // ================================================================== 9. conditions
  pres.addSection({ title: "Policy results" });
  s = content("From estimate to pixels: eight policy inputs compared", "Policy results");
  fitImage(s, "fig_libero_conditions.png", [1819, 672], 0.6, 1.35, 12.1, 3.0, "LIBERO conditions figure");
  const conds = [
    ["Baselines and controls", C.accent3, "plain images; link markers (dots, always on); current in state; command-execution mismatch"],
    ["Sensorless overlays", C.accent1, "binary contact; SVC point (location); SVC posterior (location + uncertainty)"],
    ["Upper bound", C.accent4, "oracle: true simulator contact drawn the same way"],
  ];
  conds.forEach(([h, col, b], i) => {
    const x = 0.6 + i * 4.1;
    card(s, x, 4.65, 3.85, 1.95, "condition group " + h);
    s.addShape(pres.shapes.OVAL, { x: x + 0.25, y: 4.85, w: 0.3, h: 0.3, fill: { color: col }, line: { color: col, width: 0 }, objectName: "dot " + h });
    text(s, h, { x: x + 0.7, y: 4.8, w: 3.0, h: 0.4, fontSize: 16, bold: true });
    text(s, b, { x: x + 0.25, y: 5.3, w: 3.4, h: 1.2, fontSize: 14, color: C.text2 });
  });
  s.addNotes("LIBERO-Object, multitask BC-Transformer, unmodified. Training images are re-rendered per condition; during evaluation the same estimator runs live and draws the condition.");

  // ================================================================== 10. G0
  s = content("G0: perfect visible contact helps the policy", "Policy results");
  s.addChart(pres.charts.BAR, [{ name: "success", labels: ["plain images", "oracle overlay"], values: [0.727, 0.887] }], Object.assign(chartText(), {
    x: 0.6, y: 1.4, w: 6.2, h: 5.1, barDir: "col", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000",
    valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0.0", showLegend: false, showTitle: true,
    title: "LIBERO-Object success (3 seeds x 200 rollouts)", chartColors: [HEX.accent3, HEX.accent4], barGapWidthPct: 80,
    objectName: "G0 chart",
  }));
  text(s, "+16 points", { x: 7.4, y: 1.6, w: 5.3, h: 1.1, fontSize: 60, bold: true, color: C.accent1 });
  text(s, "Welch p = 0.036; Wilcoxon over tasks p = 0.02", { x: 7.4, y: 2.75, w: 5.3, h: 0.45, fontSize: 15, color: C.text2 });
  text(s, [
    { text: "Oracle wins 8 of 10 tasks", options: { bullet: true, breakLine: true } },
    { text: "Seed spread halves (sd 0.065 to 0.028)", options: { bullet: true, breakLine: true } },
    { text: "Go/no-go gate passed: the main sweep is meaningful", options: { bullet: true } },
  ], { x: 7.4, y: 3.6, w: 5.3, h: 2.5, fontSize: 16, paraSpaceAfter: 10 });
  s.addNotes("532 of 600 rollouts vs 436 of 600.");

  // ================================================================== 11. main sweep
  s = content("Main sweep: the sensorless point overlay reaches 0.914", "Policy results");
  const cl = ["plain", "link markers", "current in state", "cmd-exec mismatch", "binary contact", "SVC point", "SVC posterior", "oracle"];
  const sv = [0.719, 0.717, 0.670, 0.745, 0.719, 0.914, 0.819, 0.804];
  s.addChart(pres.charts.BAR, [{ name: "success", labels: cl, values: sv }], Object.assign(chartText(), {
    x: 0.6, y: 1.4, w: 8.5, h: 5.2, barDir: "col", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
    valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0.0", showLegend: false, showTitle: true,
    title: "Success by policy input (mean of 5 seeds)", catAxisLabelFontSize: 11,
    chartColors: [HEX.accent3, HEX.accent3, HEX.accent3, HEX.accent3, HEX.accent2, HEX.accent1, HEX.accent2, HEX.accent4],
    objectName: "sweep chart",
  }));
  [["0.914", "SVC point, sd 0.025 over 5 seeds"], ["p = 0.014", "only condition significantly above plain"], ["0.804", "oracle overlay: below SVC point over 5 seeds"]]
    .forEach(([n, lab], i) => {
      const y = 1.5 + i * 1.7;
      card(s, 9.4, y, 3.3, 1.45, "sweep stat " + n);
      text(s, n, { x: 9.6, y: y + 0.12, w: 2.9, h: 0.75, fontSize: 30, bold: true, color: i === 2 ? C.accent2 : C.accent1 });
      text(s, lab, { x: 9.6, y: y + 0.85, w: 2.9, h: 0.5, fontSize: 13, color: C.text2 });
    });
  s.addNotes("Plain seeds 0-2 are the G0 runs (identical data and settings). Cells 17 and 18 crashed at evaluation (OpenCV 5) and were re-scored from their saved weights.");

  // ================================================================== 12. lessons
  s = content("What the sweep tells us so far", "Policy results");
  const les = [
    ["cross", HEX.accent1, "Location is what helps", "Dots, binary contact and raw current in the state are all within noise of plain."],
    ["flag", HEX.accent4, "SVC point beats the oracle", "0.914 vs 0.804 over 5 seeds: the smooth estimate is drawn the same way in training and evaluation; raw contacts flicker."],
    ["layer", HEX.accent3, "Drawn uncertainty: not yet", "SVC posterior 0.819; large blobs may hide the gripper in the 128-px wrist view."],
    ["dice", HEX.accent2, "Seed variance is real", "Epoch 40 vs 50 differ by only 0.035 on average, so more seeds, not checkpoint tricks."],
  ];
  les.forEach(([k, col, h, b], i) => {
    const x = 0.6 + (i % 2) * 6.15, y = 1.5 + Math.floor(i / 2) * 2.55;
    card(s, x, y, 5.95, 2.3, "lesson " + h);
    circleIcon(s, k, x + 0.3, y + 0.35, 0.8, col, "lesson " + h);
    text(s, h, { x: x + 1.35, y: y + 0.3, w: 4.4, h: 0.5, fontSize: 18, bold: true });
    text(s, b, { x: x + 1.35, y: y + 0.85, w: 4.4, h: 1.3, fontSize: 15, color: C.text2 });
  });
  s.addNotes("Checkpoint check: all 21 cells re-evaluated at epoch 40 (job 34533). Mean |difference| 0.035, mean +0.014 in favour of epoch 50.");

  // ================================================================== 13. engineering
  s = content("Engineering: problems found and fixed", "Policy results");
  const eng = [
    ["Observer velocity noise", "4 N m floor on the Panda", "25 ms output low-pass: 1.0 N m"],
    ["Friction ID on the gripper", "noise model worse, jaw F1 down", "gripper excluded: F1 +0.05"],
    ["Ghost blobs", "P = 0.27 with zero evidence", "zero-anchored Hill curve"],
    ["Tuning rule", "best-F1 chose 27% false alarms", "best F1 within 5% false alarms"],
    ["OpenCV 5 crash", "two sweep cells lost at evaluation", "fixed; eval-only re-scoring"],
    ["Disk 89% full", "99 GB project on shared storage", "45 GB moved to NVMe, caches deduplicated"],
  ];
  eng.forEach(([h, p, f], i) => {
    const x = 0.6 + (i % 3) * 4.1, y = 1.5 + Math.floor(i / 3) * 2.55;
    card(s, x, y, 3.85, 2.3, "fix " + h);
    text(s, h, { x: x + 0.25, y: y + 0.2, w: 3.4, h: 0.5, fontSize: 17, bold: true });
    text(s, [{ text: "Symptom: ", options: { bold: true, color: C.accent5 } }, { text: p }], { x: x + 0.25, y: y + 0.8, w: 3.4, h: 0.65, fontSize: 14, color: C.text2 });
    text(s, [{ text: "Fix: ", options: { bold: true, color: C.accent6 } }, { text: f }], { x: x + 0.25, y: y + 1.45, w: 3.4, h: 0.7, fontSize: 14, color: C.text2 });
  });
  s.addNotes("The full engineering log (19 entries) is in section 6 of the report.");

  // ================================================================== 14. section: next
  pres.addSection({ title: "Next contribution" });
  s = pres.addSlide({ masterName: "SVC Section", sectionTitle: "Next contribution" });
  s.addText("Next: camera and current, together", { placeholder: "title" });
  s.addText("The camera says where contact can be; the current says whether it is there and how hard", { placeholder: "body" });

  // ================================================================== 15. complementary
  s = content("Each sense fails where the other succeeds", "Next contribution");
  const cols = [
    ["cam", HEX.accent4, "Camera (depth)", ["Sees where objects are, even behind the contact", "Cannot see the contact itself or the force", "Cannot tell touching from hovering 3 mm away"]],
    ["bolt", HEX.accent1, "Servo current (SVC)", ["Knows whether a group is touched, and how hard", "Localises only to 2-4 cm", "Confuses the two jaws; blind on fixed links"]],
  ];
  cols.forEach(([k, col, h, items], i) => {
    const x = 0.6 + i * 6.15;
    card(s, x, 1.5, 5.95, 3.6, "sense " + h);
    circleIcon(s, k, x + 0.3, 1.75, 0.85, col, "sense " + h);
    text(s, h, { x: x + 1.4, y: 1.9, w: 4.3, h: 0.55, fontSize: 20, bold: true, fontFace: THEME.headFontFace });
    text(s, items.map((t, j) => ({ text: t, options: { bullet: true, breakLine: j < items.length - 1 } })),
      { x: x + 0.35, y: 2.85, w: 5.3, h: 2.1, fontSize: 15, paraSpaceAfter: 8, color: C.text2 });
  });
  card(s, 0.6, 5.35, 12.1, 1.2, "fusion band", "FBEFE7");
  text(s, [{ text: "Fusion: ", options: { bold: true, color: C.accent1 } },
    { text: "the camera rules out contact only where it sees empty space, and favours points next to an object it sees. Occluded contacts are never suppressed: the current decides them." }],
    { x: 0.85, y: 5.45, w: 11.6, h: 1.0, fontSize: 15, valign: "middle" });
  s.addNotes("Working title: Look Where It Can Touch, Feel Whether It Does. Prior work rendering contact into images (Visible Touch, 2026) uses a tactile sensor; ours is sensorless and calibrated.");

  // ================================================================== 16. feasibility
  s = content("Feasibility first: what is worth building", "Next contribution");
  s.addChart(pres.charts.BAR, [
    { name: "static", labels: ["ViperX left jaw", "ViperX palm", "LEAP thumb"], values: [21.0, 26.9, 33.0] },
    { name: "random probing", labels: ["ViperX left jaw", "ViperX palm", "LEAP thumb"], values: [11.4, 16.8, 25.1] },
    { name: "chosen probing", labels: ["ViperX left jaw", "ViperX palm", "LEAP thumb"], values: [11.0, 15.2, 21.1] },
  ], Object.assign(chartText(), {
    x: 0.6, y: 1.4, w: 6.6, h: 4.3, barDir: "col", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0",
    valAxisMinVal: 0, valAxisLabelFormatCode: "0", showLegend: true, legendPos: "b", legendFontFace: "+mn-lt", legendFontSize: 11,
    showTitle: true, title: "Location bound with 4 probing poses [mm]", chartColors: [HEX.accent3, HEX.accent2, HEX.accent1],
    objectName: "active probing chart",
  }));
  text(s, [{ text: "Active probing (RL): dropped. ", options: { bold: true, color: C.accent5 } },
    { text: "Moving helps, but choosing the motion adds only 0-16% over random." }],
    { x: 0.6, y: 5.85, w: 6.6, h: 0.8, fontSize: 14, color: C.text2 });
  card(s, 7.6, 1.5, 5.1, 5.1, "camera prior card", "E5F2F2");
  text(s, "Camera prior: kept", { x: 7.85, y: 1.7, w: 4.6, h: 0.5, fontSize: 20, bold: true, color: C.accent2, fontFace: THEME.headFontFace });
  [["97%", "wrong group ruled out, 2 mm depth noise"], ["91%", "wrong group ruled out, 5 mm depth noise"], ["11 mm", "median radius left for the touched group"]]
    .forEach(([n, lab], i) => {
      const y = 2.45 + i * 1.3;
      text(s, n, { x: 7.85, y, w: 1.9, h: 0.9, fontSize: 32, bold: true, color: C.text1, valign: "middle" });
      text(s, lab, { x: 9.8, y, w: 2.7, h: 0.9, fontSize: 14, color: C.text2, valign: "middle" });
    });
  text(s, "Upper bound: exact scene geometry, 40 test episodes", { x: 7.85, y: 6.1, w: 4.6, h: 0.35, fontSize: 11, italic: true, color: C.accent3 });
  s.addNotes("Active probing: greedy choice from 48 candidate poses vs random poses of the same size, on the Cramer-Rao bound. Camera prior: robot-surface points within the depth noise of an obstacle, at every single-group contact step.");

  // ================================================================== 17. first fusion results
  s = content("Camera + current: location error falls 35-43% on every robot", "Next contribution");
  s.addChart(pres.charts.BAR, [
    { name: "current only", labels: ["ViperX 300s", "LEAP hand", "Panda (LIBERO)"], values: [20.1, 19.1, 31.7] },
    { name: "current + camera", labels: ["ViperX 300s", "LEAP hand", "Panda (LIBERO)"], values: [13.1, 11.5, 18.2] },
  ], Object.assign(chartText(), {
    x: 0.6, y: 1.4, w: 7.2, h: 5.0, barDir: "col", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0",
    valAxisMinVal: 0, valAxisLabelFormatCode: "0", showLegend: true, legendPos: "b", legendFontFace: "+mn-lt", legendFontSize: 11,
    showTitle: true, title: "Mean location error while detected [mm], held-out data", chartColors: [HEX.accent3, HEX.accent1],
    objectName: "fusion chart",
  }));
  [["+0.06 / +0.03", "F1 on ViperX / Panda; LEAP unchanged by design"], ["7.5% to 5.9%", "wrong-group reports, ViperX (Panda 18.8% to 14.0%)"],
    ["where vs whether", "the camera may move the estimate freely; letting it create detections breaks the LEAP palm"]]
    .forEach(([n, lab], i) => {
      const y = 1.5 + i * 1.55;
      card(s, 8.2, y, 4.5, 1.35, "fusion stat " + n);
      text(s, n, { x: 8.4, y: y + 0.1, w: 4.1, h: 0.6, fontSize: 24, bold: true, color: i === 2 ? C.accent2 : C.accent1 });
      text(s, lab, { x: 8.4, y: y + 0.72, w: 4.1, h: 0.6, fontSize: 13, color: C.text2 });
    });
  text(s, "Settings chosen per robot on tuning splits, then run once on held-out data (ViperX 100 episodes, LEAP 40, Panda 370 demos).",
    { x: 8.2, y: 6.2, w: 4.5, h: 0.6, fontSize: 11, italic: true, color: C.accent3 });
  s.addNotes("Depth by MuJoCo ray casting (no GL). Ruling out free space alone barely helps: the cameras see only 12-44% of the space around the gripper. Favouring points next to an object the camera sees is what helps. Applied only to localisation it leaves detection untouched (LEAP); also applied to detection it adds F1 on the grippers but would make the fixed LEAP palm 'detected' 40% of the time.");

  // ================================================================== 17b. tip, not create
  s = content("Tip, not create: one detection rule, three robots", "Next contribution");
  s.addChart(pres.charts.BAR, [
    { name: "current only", labels: ["ViperX mean F1", "LEAP palm false alarms", "Panda wrong-group"], values: [0.738, 0.0, 0.157] },
    { name: "camera in detection", labels: ["ViperX mean F1", "LEAP palm false alarms", "Panda wrong-group"], values: [0.786, 0.400, 0.103] },
    { name: "tip, not create (m = 0.5)", labels: ["ViperX mean F1", "LEAP palm false alarms", "Panda wrong-group"], values: [0.786, 0.0, 0.082] },
  ], Object.assign(chartText(), {
    x: 0.6, y: 1.4, w: 7.4, h: 5.0, barDir: "col", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
    valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "b", legendFontFace: "+mn-lt",
    legendFontSize: 11, showTitle: true, title: "Tuning splits, 3 robots", chartColors: [HEX.accent3, HEX.accent4, HEX.accent1],
    objectName: "tip chart",
  }));
  [["40% to 0%", "LEAP palm ghost detections removed"], ["F1 gain kept", "ViperX 0.738 to 0.786, as with the bonus"], ["one margin", "m = 0.5 for every robot; held-out test running"]]
    .forEach(([n, lab], i) => {
      const y = 1.5 + i * 1.55;
      card(s, 8.4, y, 4.3, 1.35, "tip stat " + n);
      text(s, n, { x: 8.6, y: y + 0.1, w: 3.9, h: 0.6, fontSize: 24, bold: true, color: C.accent1 });
      text(s, lab, { x: 8.6, y: y + 0.72, w: 3.9, h: 0.6, fontSize: 13, color: C.text2 });
    });
  s.addNotes("The camera's support bonus may raise a group's evidence gap only where motor current alone already reaches half the detection threshold. It can push a borderline contact over; it cannot create one on a surface no joint feels (the fixed LEAP palm).");

  // ================================================================== 17c. LEAP pick-and-place
  s = content("LEAP hand pick-and-place on two arms, no F/T sensor", "Next contribution");
  fitImage(s, "fig_pick_place_ur5e_leap.png", [2002, 711], 0.6, 1.35, 12.1, 3.4, "UR5e LEAP pick and place figure");
  [["40 / 40", "placed: UR5e and ViperX 300 s, each with a LEAP hand, 5 objects 40-550 g"],
   ["26-70 g", "weight per episode from UR5e joint currents (ViperX + LEAP: 20-43 g)"],
   ["per finger", "force at the estimated contact point; one synced video per camera and graph"]]
    .forEach(([n, lab], i) => {
      const x = 0.6 + i * 4.1;
      card(s, x, 5.0, 3.85, 1.65, "leap stat " + n);
      text(s, n, { x: x + 0.25, y: 5.12, w: 3.4, h: 0.6, fontSize: 26, bold: true, color: C.accent1 });
      text(s, lab, { x: x + 0.25, y: 5.75, w: 3.4, h: 0.85, fontSize: 13, color: C.text2 });
    });
  s.addNotes("Side power grasp (object against the palm, fingers wrapped round it); objects on stands because low side grasps hit the table. Weighing needed the tare in the carry pose: the heavy UR5e's randomised link masses otherwise give +-200 g per seed. Hand + camera + plate = 0.85 kg, above the ViperX's 750 g rating; it still carried every object at Dynamixel stall-torque limits.");

  // ================================================================== 17d. RL experiment
  s = content("RL: can current-based force replace F/T + tactile?", "Next contribution");
  const obsSets = [
    ["eye", HEX.accent3, "blind", "joint positions and velocities, camera's noisy object pose and tray height"],
    ["bolt", HEX.accent1, "svc (ours)", "+ wrench at the grasp point and grip force, from motor current only"],
    ["hand", HEX.accent4, "oracle", "+ true wrist F/T and true jaw / finger forces (the expensive sensors)"],
    ["wave", HEX.accent2, "raw current", "+ k_t i of every joint (the naive way to give RL the current)"],
  ];
  obsSets.forEach(([k, col, h, b], i) => {
    const y = 1.45 + i * 1.3;
    card(s, 0.6, y, 6.6, 1.15, "obs " + h);
    circleIcon(s, k, 0.8, y + 0.2, 0.75, col, "obs " + h);
    text(s, h, { x: 1.75, y: y + 0.12, w: 5.2, h: 0.4, fontSize: 17, bold: true });
    text(s, b, { x: 1.75, y: y + 0.52, w: 5.3, h: 0.6, fontSize: 13, color: C.text2 });
  });
  card(s, 7.6, 1.45, 5.1, 5.05, "rl task card", "FBEFE7");
  text(s, "Where force matters", { x: 7.85, y: 1.6, w: 4.6, h: 0.5, fontSize: 18, bold: true, color: C.accent1, fontFace: THEME.headFontFace });
  text(s, [
    { text: "Unknown mass and friction", options: { bullet: true, breakLine: true } },
    { text: "Fragile objects break above an unknown grip force", options: { bullet: true, breakLine: true } },
    { text: "Tray height uncertain: drop from above breaks it, pressing is penalised", options: { bullet: true, breakLine: true } },
    { text: "Policy chooses where and how to grasp (Cartesian moves, yaw, grip)", options: { bullet: true, breakLine: true } },
    { text: "ViperX gripper and UR5e + LEAP; PPO, 25M steps per run", options: { bullet: true } },
  ], { x: 7.85, y: 2.2, w: 4.6, h: 3.6, fontSize: 14, paraSpaceAfter: 8, color: C.text2 });
  text(s, "Claim to test: svc matches oracle, and both beat blind and raw current", { x: 7.85, y: 5.85, w: 4.6, h: 0.55, fontSize: 12, italic: true, color: C.accent3 });
  s.addNotes("svc/rl/grasp_env.py: same physics, servo current model and domain randomisation as the pick-and-place pipeline. Pilots for both robots started 2026-11-03 (seed 0, all four observation sets per job).");

  // ================================================================== 18. roadmap
  pres.addSection({ title: "Roadmap" });
  s = content("Roadmap", "Roadmap");
  const road = [
    ["Now", HEX.accent1, ["RL: current vs F/T + tactile", "Tip rule on held-out data", "Bias and friction fixes (Wave A)"]],
    ["Next", HEX.accent2, ["Conformal calibration", "RL seeds 1-2, ViperX + LEAP", "Degraded-oracle curve"]],
    ["Then", HEX.accent4, ["Fused overlay for policies", "Force-constrained RL tasks"]],
    ["Later", HEX.accent3, ["LIBERO-10, Diffusion Policy", "ALOHA bimanual with ACT"]],
  ];
  s.addShape(pres.shapes.LINE, { x: 0.9, y: 2.15, w: 11.5, h: 0, line: { color: HEX.accent3, width: 2 }, objectName: "timeline" });
  road.forEach(([h, col, items], i) => {
    const x = 0.6 + i * 3.1;
    text(s, h, { x: x + 0.15, y: 1.35, w: 2.6, h: 0.45, fontSize: 20, bold: true, valign: "bottom" });
    s.addShape(pres.shapes.OVAL, { x: x + 0.15, y: 1.95, w: 0.4, h: 0.4, fill: { color: col }, line: { color: col, width: 0 }, objectName: "milestone " + h });
    card(s, x, 2.75, 2.9, 2.6, "phase " + h);
    text(s, items.map((t, j) => ({ text: t, options: { bullet: true, breakLine: j < items.length - 1 } })),
      { x: x + 0.2, y: 2.95, w: 2.55, h: 2.3, fontSize: 16, paraSpaceAfter: 10, color: C.text2 });
  });
  s.addNotes("Each item has a reserved heading in the report (Upcoming work), filled as it completes.");

  // ================================================================== 19. summary
  s = pres.addSlide({ masterName: "SVC Section", sectionTitle: "Roadmap" });
  s.addText("Summary", { placeholder: "title" });
  s.addText("Look where it can touch, feel whether it does", { placeholder: "body" });
  [["F1 0.62-0.96", "contact detection from current alone, 3 robots"], ["+16 pts", "perfect visible contact (G0)"], ["0.914", "sensorless overlay, LIBERO-Object (5 seeds)"], ["-35 to -43%", "location error with the camera, 3 robots"]]
    .forEach(([n, lab], i) => {
      const x = 0.8 + i * 3.05;
      text(s, n, { x, y: 5.0, w: 2.9, h: 0.75, fontSize: 30, bold: true, color: C.accent1 });
      text(s, lab, { x, y: 5.75, w: 2.8, h: 0.7, fontSize: 14, color: C.background2 });
    });
  s.addNotes("Thank you. Questions.");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
}

main().catch((e) => { console.error(e); process.exit(1); });

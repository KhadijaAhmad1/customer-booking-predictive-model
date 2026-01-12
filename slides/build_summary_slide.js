// Build a single-slide manager summary deck
// Usage: node slides/build_summary_slide.js

const path = require('path');
const PptxGen = require('pptxgenjs');

const { safeOuterShadow } = require('/home/oai/share/slides/pptxgenjs_helpers');

const pptx = new PptxGen();
pptx.layout = 'LAYOUT_WIDE';

// --- constants (inches)
const W = 13.333;
const H = 7.5;

// Inputs produced by the Python pipeline
const plotPath = path.join(__dirname, '..', 'outputs', 'feature_importance_auc.png');
const metricsPath = path.join(__dirname, '..', 'outputs', 'metrics.json');
const importanceCsv = path.join(__dirname, '..', 'outputs', 'permutation_importance.csv');

const fs = require('fs');

function fmtPct(x) {
  return `${(x * 100).toFixed(1)}%`;
}

function fmt(x, d = 3) {
  return Number(x).toFixed(d);
}

function readJson(p) {
  return JSON.parse(fs.readFileSync(p, 'utf8'));
}

function readTopDrivers(csvPath, n = 6) {
  const raw = fs.readFileSync(csvPath, 'utf8').trim().split(/\r?\n/);
  const header = raw[0].split(',');
  const idxVar = header.indexOf('variable');
  const idxAuc = header.indexOf('auc_drop');
  const rows = raw.slice(1).map((line) => line.split(','));
  const parsed = rows
    .map((r) => ({
      variable: r[idxVar],
      auc_drop: Number(r[idxAuc]),
    }))
    .sort((a, b) => b.auc_drop - a.auc_drop)
    .slice(0, n);
  return parsed;
}

const metrics = readJson(metricsPath);
const cv = metrics.cv;
const holdout = metrics.holdout;
const drivers = readTopDrivers(importanceCsv, 6);

// --- slide
const slide = pptx.addSlide();
slide.background = { color: 'FFFFFF' };

// Top bar
slide.addShape(pptx.ShapeType.rect, {
  x: 0,
  y: 0,
  w: W,
  h: 0.72,
  fill: { color: '0B1F3A' },
  line: { color: '0B1F3A' },
});

slide.addText('Customer Booking Prediction — Manager Summary', {
  x: 0.6,
  y: 0.18,
  w: W - 1.2,
  h: 0.4,
  fontFace: 'Calibri',
  fontSize: 28,
  color: 'FFFFFF',
  bold: true,
});

// Left column: context + approach + metrics
const leftX = 0.6;
const leftW = 6.2;

// Context box
slide.addShape(pptx.ShapeType.rect, {
  x: leftX,
  y: 1.05,
  w: leftW,
  h: 1.15,
  fill: { color: 'F3F6FA' },
  line: { color: 'D6DEE8' },
  shadow: safeOuterShadow(),
});
slide.addText('Objective', {
  x: leftX + 0.25,
  y: 1.15,
  w: leftW - 0.5,
  h: 0.3,
  fontFace: 'Calibri',
  fontSize: 16,
  bold: true,
  color: '0B1F3A',
});
slide.addText(
  'Predict the probability a customer completes a holiday booking before travel, enabling proactive targeting.',
  {
    x: leftX + 0.25,
    y: 1.45,
    w: leftW - 0.5,
    h: 0.65,
    fontFace: 'Calibri',
    fontSize: 13,
    color: '1F2937',
  }
);

// Approach box
slide.addShape(pptx.ShapeType.rect, {
  x: leftX,
  y: 2.35,
  w: leftW,
  h: 1.85,
  fill: { color: 'FFFFFF' },
  line: { color: 'D6DEE8' },
  shadow: safeOuterShadow(),
});
slide.addText('Approach', {
  x: leftX + 0.25,
  y: 2.45,
  w: leftW - 0.5,
  h: 0.3,
  fontFace: 'Calibri',
  fontSize: 16,
  bold: true,
  color: '0B1F3A',
});

const approachBullets = [
  'Prepared data (no missing values) and derived route_origin / route_dest from route.',
  'Model: Logistic Regression (class-weighted) with one-hot encoding for categorical variables.',
  'Evaluation: stratified 3-fold cross-validation + holdout permutation importance (ROC AUC drop).',
];

// Use PptxGenJS bullet formatting (no hard-coded bullet characters)
slide.addText(approachBullets.join('\n'), {
  x: leftX + 0.35,
  y: 2.82,
  w: leftW - 0.7,
  h: 1.25,
  fontFace: 'Calibri',
  fontSize: 12.2,
  color: '1F2937',
  bullet: { indent: 18 },
  hanging: 6,
  paraSpaceAfter: 4,
  valign: 'top',
});

// Metrics box
slide.addShape(pptx.ShapeType.rect, {
  x: leftX,
  y: 4.25,
  w: leftW,
  h: 2.55,
  fill: { color: 'F3F6FA' },
  line: { color: 'D6DEE8' },
  shadow: safeOuterShadow(),
});
slide.addText('Performance (primary metric: ROC AUC)', {
  x: leftX + 0.25,
  y: 4.35,
  w: leftW - 0.5,
  h: 0.3,
  fontFace: 'Calibri',
  fontSize: 16,
  bold: true,
  color: '0B1F3A',
});

// Two-column metrics layout
const m1 = [
  [`CV ROC AUC`, `${fmt(cv.roc_auc.mean)} ± ${fmt(cv.roc_auc.std)}`],
  [`CV Avg Precision`, `${fmt(cv.avg_precision.mean)} ± ${fmt(cv.avg_precision.std)}`],
  [`CV Recall`, `${fmt(cv.recall.mean)} ± ${fmt(cv.recall.std)}`],
];
const m2 = [
  [`CV Precision`, `${fmt(cv.precision.mean)} ± ${fmt(cv.precision.std)}`],
  [`Holdout ROC AUC`, fmt(holdout.roc_auc)],
  [`Booking rate`, fmtPct(holdout.positive_rate)],
];

function addMetricBlock(x, y, items, keyW = 1.9, valW = 1.05, gap = 0.15) {
  const lineH = 0.32;
  items.forEach(([k, v], i) => {
    slide.addText(k, {
      x,
      y: y + i * lineH,
      w: keyW,
      h: 0.28,
      fontFace: 'Calibri',
      fontSize: 12.5,
      color: '374151',
      bold: true,
    });
    slide.addText(v, {
      x: x + keyW + gap,
      y: y + i * lineH,
      w: valW,
      h: 0.28,
      fontFace: 'Calibri',
      fontSize: 12.5,
      color: '111827',
    });
  });
}

addMetricBlock(leftX + 0.25, 4.75, m1);
addMetricBlock(leftX + 3.15, 4.75, m2);

// Drivers summary (keep concise to avoid crowding)
slide.addText('Top drivers (AUC drop when permuted)', {
  x: leftX + 0.25,
  y: 5.75,
  w: leftW - 0.5,
  h: 0.28,
  fontFace: 'Calibri',
  fontSize: 13.5,
  bold: true,
  color: '0B1F3A',
});

const topDriverLine = drivers
  .slice(0, 5)
  .map((d) => `${d.variable} (ΔAUC ${fmt(d.auc_drop, 3)})`)
  .join(' • ');

slide.addText(topDriverLine, {
  x: leftX + 0.25,
  y: 6.05,
  w: leftW - 0.5,
  h: 0.6,
  fontFace: 'Calibri',
  fontSize: 12.2,
  color: '1F2937',
});

// Right column: importance plot
const rightX = 7.05;
const rightW = W - rightX - 0.6;

slide.addShape(pptx.ShapeType.rect, {
  x: rightX,
  y: 1.05,
  w: rightW,
  h: 5.75,
  fill: { color: 'FFFFFF' },
  line: { color: 'D6DEE8' },
  shadow: safeOuterShadow(),
});
slide.addText('Model interpretability', {
  x: rightX + 0.25,
  y: 1.15,
  w: rightW - 0.5,
  h: 0.3,
  fontFace: 'Calibri',
  fontSize: 16,
  bold: true,
  color: '0B1F3A',
});

slide.addImage({
  path: plotPath,
  x: rightX + 0.25,
  y: 1.55,
  w: rightW - 0.5,
  h: 5.1,
});

// Bottom takeaway
slide.addShape(pptx.ShapeType.rect, {
  x: 0.6,
  y: 6.95,
  w: W - 1.2,
  h: 0.4,
  fill: { color: 'E8F0FE' },
  line: { color: 'BBD0FF' },
});
slide.addText(
  'Takeaway: Location/route signals dominate, but ancillary preferences (baggage/seat/meals) and sales channel add meaningful lift — suitable for proactive targeting and next-best-offer experiments.',
  {
    x: 0.75,
    y: 7.02,
    w: W - 1.5,
    h: 0.28,
    fontFace: 'Calibri',
    fontSize: 12.5,
    color: '0B1F3A',
  }
);

// Speaker notes with sources
slide.addNotes(`[
Sources]
- Internal analysis of customer_booking.csv (user-provided dataset). Metrics computed via scikit-learn; plot generated by the accompanying Python pipeline.
[/Sources]
`);

// Write file
const outPath = path.join(__dirname, 'manager_summary.pptx');
pptx.writeFile({ fileName: outPath });

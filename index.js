
'use strict';

const fs = require('node:fs');
const path = require('node:path');
const express = require('express');

const PORT = process.env.PORT || 3000;
const API_ID = process.env.API_ID || 'noname09';

const API_URL = process.env.API_URL ||
  'https://wtxmd52.tele68.com/v1/txmd5/lite-sessions?at=6256356b3f81d9bd5e0950ecd13c7df0&cl=R&cp=R&pf=web';

const FILE = path.join(
  process.env.DATA_DIR || __dirname,
  'lichsulc79md5.json'
);

const MAX = 200;
const MIN_WINDOW = 15;
const WINDOW = 200;
const INTERVAL = 5000;
const VERSION = 'six-points-v12';

const CAUTION_WINDOW = 30;
const CAUTION_LIMIT = 0.92;
const RESET_COUNT = 10;

const app = express();

app.disable('x-powered-by');
app.set('json spaces', 2);

app.use((req, res, next) => {
  res.set('Cache-Control', 'no-store');
  res.set('Access-Control-Allow-Origin', '*');
  next();
});

// ==========================================
// UTILITIES
// ==========================================

const vnTime = () =>
  new Date(Date.now() + 25200000)
    .toISOString()
    .replace('Z', '+07:00');

const name = s =>
  s === 't' ? 'tai' : 'xiu';

const pct = p =>
  p.toFixed(2) + '%';

const scorePct = p =>
  Math.round(p) + '%';

const sequence = h =>
  h.map(r => r.result).join('');

const clip = p =>
  Math.max(0.001, Math.min(0.999, p));

const beta = (t, n, a = 3) =>
  (t + a) / (n + 2 * a);

const countT = s =>
  [...s].filter(c => c === 't').length;

const empty = () => ({
  history: [],
  sequence: '',
  predictions: {},
  statistics: [],
  cautionResults: [],
  resetCount: 0,
  lastReset: null
});

// ==========================================
// DATABASE ENGINE
// ==========================================

function load() {

  if (!fs.existsSync(FILE)) {
    return empty();
  }

  const d = {
    ...empty(),
    ...JSON.parse(
      fs.readFileSync(FILE, 'utf8')
    )
  };

  if (
    !Array.isArray(d.history) ||
    !Array.isArray(d.statistics) ||
    !d.predictions ||
    typeof d.predictions !== 'object'
  ) {
    throw new Error('Invalid history file');
  }

  d.cautionResults =
    Array.isArray(d.cautionResults)
      ? d.cautionResults
          .filter(v => v === 0 || v === 1)
          .slice(-RESET_COUNT)
      : [];

  d.resetCount =
    Number.isSafeInteger(d.resetCount) &&
    d.resetCount >= 0
      ? d.resetCount
      : 0;

  d.history = d.history.slice(-MAX);
  d.sequence = sequence(d.history);

  return d;
}

let db = load();

// ==========================================
// FIFO STORAGE 200 SESSIONS
// ==========================================

function commit(next) {

  next.history =
    next.history.slice(-MAX);

  next.sequence =
    sequence(next.history);

  next.statistics =
    next.statistics.slice(-MAX);

  fs.mkdirSync(
    path.dirname(FILE),
    { recursive: true }
  );

  fs.writeFileSync(
    FILE + '.tmp',
    JSON.stringify(next, null, 2),
    'utf8'
  );

  fs.renameSync(
    FILE + '.tmp',
    FILE
  );

  db = next;
}

function recent(h, start) {

  const rows = h
    .filter(r => r.id >= start)
    .slice(-WINDOW);

  let i = rows.length - 1;

  while (
    i > 0 &&
    rows[i].id === rows[i - 1].id + 1
  ) {
    i--;
  }

  return sequence(
    rows.slice(Math.max(0, i))
  );
}

// ==========================================
// MODEL UTILITIES
// ==========================================

const sign = c =>
  c === 't' ? 1 : -1;

const decay = (age, half) =>
  2 ** (-age / half);

const bound = (v, lo, hi) =>
  Math.max(lo, Math.min(hi, v));

// ==========================================
// ALGORITHM 01
// ADAPTIVE BAYESIAN FREQUENCY
// ==========================================

function frequency(s) {

  let t = 0;
  let n = 0;

  for (let i = 0; i < s.length; i++) {

    const w = decay(
      s.length - 1 - i,
      18
    );

    t += w * Number(s[i] === 't');
    n += w;
  }

  return beta(t, n, 4);
}

// ==========================================
// ALGORITHM 02
// RUN HAZARD AND REVERSAL ESTIMATION
// ==========================================

function runHazard(s) {

  const n = s.length;

  const runs = Array(n).fill(1);

  for (let i = 1; i < n; i++) {

    if (s[i] === s[i - 1]) {
      runs[i] = runs[i - 1] + 1;
    }
  }

  let same = 0;
  let total = 0;

  for (let i = 1; i < n; i++) {

    const distance = Math.abs(
      Math.log2(
        runs[i - 1] / runs[n - 1]
      )
    );

    const w =
      decay(n - 1 - i, 24) *
      Math.exp(-1.5 * distance);

    total += w;

    same += w * Number(
      s[i] === s[i - 1]
    );
  }

  const p = beta(same, total, 3);

  return s[n - 1] === 't'
    ? p
    : 1 - p;
}

// ==========================================
// ALGORITHM 03
// VARIABLE ORDER TRANSITION CONTEXT
// ==========================================

function transitionContext(s) {

  const n = s.length;

  const z = Array.from(
    { length: n - 1 },

    (_, i) => Number(
      s[i + 1] === s[i]
    )

  ).join('');

  let p = 0.5;

  for (
    let k = 0;
    k <= Math.min(6, z.length - 1);
    k++
  ) {

    let same = 0;
    let total = 0;

    const suffix =
      k ? z.slice(-k) : '';

    for (
      let i = k;
      i < z.length;
      i++
    ) {

      if (
        z.slice(i - k, i) !== suffix
      ) {
        continue;
      }

      const w = decay(
        z.length - 1 - i,
        24
      );

      total += w;

      same += w * Number(
        z[i] === '1'
      );
    }

    const prior = 4 + k;

    p =
      (same + prior * p) /
      (total + prior);
  }

  return s.at(-1) === 't'
    ? p
    : 1 - p;
}

// ==========================================
// ALGORITHM 04
// MULTI-LENGTH PATTERN MATCHING
// ==========================================

function motifs(s) {

  const n = s.length;

  let evidence = 0;
  let total = 0;

  for (const k of [3, 5, 8]) {

    if (n <= k) {
      continue;
    }

    let t = 0;
    let wSum = 0;

    for (let i = k; i < n; i++) {

      let d = 0;

      for (let h = 1; h <= k; h++) {

        d += Number(
          s[i - h] !== s[n - h]
        );
      }

      const mirror = d > k / 2;

      d = Math.min(d, k - d);

      if (
        d > Math.floor(k / 4)
      ) {
        continue;
      }

      const w =
        decay(n - 1 - i, 30) *
        Math.exp(-2 * d);

      wSum += w;

      t += w * Number(
        (s[i] === 't') !== mirror
      );
    }

    const support =
      wSum / (wSum + 5);

    total += support;

    evidence +=
      support *
      (beta(t, wSum, 3) - 0.5);
  }

  return (
    0.5 +
    evidence / Math.max(1, total)
  );
}

// ==========================================
// ALGORITHM 05
// SIGNED LAG EXPERTS
// ==========================================

function lagExperts(s) {

  const n = s.length;

  let signal = 0;
  let total = 1;

  for (
    let k = 1;
    k <= Math.min(12, n - 5);
    k++
  ) {

    let hits = 0;
    let weight = 0;

    for (let i = k; i < n; i++) {

      const w = decay(
        n - 1 - i,
        20
      );

      weight += w;

      hits += w * Number(
        s[i] === s[i - k]
      );
    }

    const edge =
      2 * beta(hits, weight, 3) - 1;

    const w =
      Math.abs(edge) *
      weight / (weight + 8);

    total += w;

    signal +=
      w *
      edge *
      sign(s[n - k]);
  }

  return 0.5 + signal / (2 * total);
}

// ==========================================
// ALGORITHM 06
// ONLINE REGULARIZED LOGISTIC REGRESSION
// ==========================================

function lagRegression(s) {

  const k = 5;

  const w = Array(k + 1).fill(0);

  const sigmoid = x =>
    1 / (1 + Math.exp(-x));

  const features = i => [

    1,

    ...Array.from(
      { length: k },

      (_, j) =>
        sign(s[i - j - 1])
    )
  ];

  const evaluate = x =>
    sigmoid(
      w.reduce(
        (a, v, j) =>
          a + v * x[j],
        0
      )
    );

  for (
    let i = k;
    i < s.length;
    i++
  ) {

    const x = features(i);

    const error =
      Number(s[i] === 't') -
      evaluate(x);

    for (let j = 0; j < w.length; j++) {

      w[j] =
        0.95 * w[j] +
        0.12 * error * x[j];
    }
  }

  return evaluate(
    features(s.length)
  );
}

// ==========================================
// SIX MODELS
// ==========================================

const models = [
  frequency,
  runHazard,
  transitionContext,
  motifs,
  lagExperts,
  lagRegression
];

// ==========================================
// ENTROPY DETECTOR
// ==========================================

function entropy(s) {

  if (s.length < CAUTION_WINDOW) {
    return null;
  }

  const p =
    countT(
      s.slice(-CAUTION_WINDOW)
    ) / CAUTION_WINDOW;

  return p === 0 || p === 1

    ? 0

    : -p * Math.log2(p) -
      (1 - p) * Math.log2(1 - p);
}

function cautionFlag(s) {

  const h = entropy(s);

  return (
    h !== null &&
    h > CAUTION_LIMIT
  );
}

// ==========================================
// ADAPTIVE ENSEMBLE ENGINE V12
// ==========================================

function predict(input) {

  const s = input.slice(-WINDOW);

  if (/[^tx]/.test(s)) {

    throw new Error(
      'Invalid T/X sequence'
    );
  }

  if (s.length < MIN_WINDOW) {
    return null;
  }

  const m = models.length;

  const fast = Array(m).fill(0);
  const slow = Array(m).fill(0);

  const rewards = Array(m).fill(0);

  const df = decay(1, 6);
  const ds = decay(1, 24);

  let nf = 0;
  let ns = 0;

  // ========================================
  // WALK FORWARD VALIDATION
  // ========================================

  for (let i = 8; i < s.length; i++) {

    const prefix = s.slice(0, i);

    const y =
      s[i] === 't' ? 1 : 0;

    const p = models.map(
      f => clip(f(prefix))
    );

    nf = df * nf + 1;
    ns = ds * ns + 1;

    for (let j = 0; j < m; j++) {

      const gain = Math.log(

        2 * (y ? p[j] : 1 - p[j])
      );

      fast[j] =
        df * fast[j] + gain;

      slow[j] =
        ds * slow[j] + gain;

      // ====================================
      // SYMMETRIC ONLINE LEARNING
      // ====================================

      rewards[j] =

        df * rewards[j] +

        (
          Math.abs(p[j] - 0.5) < 1e-10

            ? 0

            : (
                (p[j] > 0.5) === Boolean(y)

                  ? 1

                  : -1
              )
        );
    }
  }

  // ========================================
  // ADAPTIVE MODEL QUALITY
  // ========================================

  const quality = fast.map(
    (g, j) =>

      0.7 * g / (nf + 5) +

      0.3 * slow[j] / (ns + 10)
  );

  const raw = quality.map(
    (q, j) =>

      Math.exp(
        bound(

          12 * q +
          rewards[j] / (nf + 5),

          -5,
          5
        )
      )
  );

  const total = raw.reduce(
    (a, b) => a + b,
    0
  );

  let taiPoints = 0;
  let xiuPoints = 0;

  // ========================================
  // MODEL POINT SCORING
  // ========================================

  const modelPoints = models.map(
    (f, j) => {

      const p = clip(f(s));

      const weight =
        raw[j] / total;

      const signed =
        100 *
        weight *
        (2 * p - 1);

      const tai = Math.max(
        0,
        signed
      );

      const xiu = Math.max(
        0,
        -signed
      );

      taiPoints += tai;
      xiuPoints += xiu;

      return {

        model: f.name,

        probabilityTai: p,

        weight,

        quality: quality[j],

        tai,

        xiu
      };
    }
  );

  // ========================================
  // FINAL DIRECTION
  // ========================================

  const net =
    taiPoints - xiuPoints;

  const side =
    Math.abs(net) > 1e-10

      ? (net > 0 ? 't' : 'x')

      : (s.at(-1) === 't' ? 'x' : 't');

  // ========================================
  // SEPARATE STATISTICAL RELIABILITY
  // ========================================

  const skill = modelPoints.reduce(
    (a, v) =>
      a + v.weight * v.quality,
    0
  );

  const positive = Math.max(
    0,
    skill
  );

  const reliability =
    positive / (positive + 0.04);

  // ========================================
  // MODEL STRENGTH
  // ========================================

  const strength = bound(

    Math.abs(net) / 100,

    0,
    1
  );

  const agreement = bound(

    Math.abs(net) /

    Math.max(
      1e-10,
      taiPoints + xiuPoints
    ),

    0,
    1
  );

  // ========================================
  // SIGNAL SCORE V12: 51-99%
  // ========================================

  // Diem tin hieu cua mo hinh.
  // Khong phai xac suat thang.
  // Khong random.
  // Tach rieng do tin cay thong ke.

  const confidence = bound(

    Math.round(

      51 +

      48 *

      Math.sqrt(
        strength * agreement
      )
    ),

    51,
    99
  );

  return {

    side,

    confidence,

    scoreType: 'model_signal_score',

    probabilityTai: clip(

      0.5 +
      net * reliability / 200
    ),

    taiPoints,

    xiuPoints,

    modelPoints,

    reliability,

    caution:

      cautionFlag(s) ||

      skill <= 0 ||

      strength < 0.05,

    entropy: entropy(s),

    analyzedSessions: s.length,

    analysisWindows: [s.length]
  };
}

// ==========================================
// SOURCE API PARSER
// ==========================================

function parse(payload) {

  if (!Array.isArray(payload.list)) {

    throw new Error(
      'API schema: missing list'
    );
  }

  const map = new Map();

  for (const r of payload.list) {

    const id = Number(r.id);

    const result =
      r.resultTruyenThong;

    if (

      !Number.isSafeInteger(id) ||

      id <= 0 ||

      !['TAI', 'XIU'].includes(result)

    ) {
      continue;
    }

    const dices = (

      Array.isArray(r.dices)

        ? r.dices

        : String(r.dices ?? '')
            .split(/[-,\s]+/)

    ).map(Number);

    if (

      dices.length !== 3 ||

      !dices.every(d =>

        Number.isInteger(d) &&

        d >= 1 &&

        d <= 6
      )

    ) {
      continue;
    }

    const point = Number(r.point);

    if (

      point !== dices.reduce(
        (a, b) => a + b,
        0
      )

    ) {
      continue;
    }

    map.set(id, {

      id,

      result:
        result === 'TAI' ? 't' : 'x',

      dices,

      point
    });
  }

  return [...map.values()].sort(
    (a, b) => a.id - b.id
  );
}

// ==========================================
// PROCESS NEW SESSIONS
// ==========================================

function apply(sessions) {

  if (!sessions.length) {
    return false;
  }

  const last =
    db.history.at(-1)?.id || 0;

  if (sessions.at(-1).id < last) {

    throw new Error(
      'Source behind saved history'
    );
  }

  const migration =

    db.modelVersion !== VERSION ||

    !Number.isSafeInteger(
      db.modelStart
    );

  const incoming = sessions.filter(
    r => r.id > last
  );

  if (!migration && !incoming.length) {
    return false;
  }

  const next = {

    ...db,

    history: [...db.history],

    predictions: {
      ...db.predictions
    },

    statistics: [...db.statistics],

    cautionResults: [
      ...db.cautionResults
    ]
  };

  // ========================================
  // MODEL MIGRATION
  // ========================================

  if (migration) {

    next.modelVersion = VERSION;

    next.cautionResults = [];

    next.modelStart =

      [
        'six-points-v2',
        'six-points-v3',
        'six-points-v4',
        'six-points-v5',
        'six-points-v6',
        'six-points-v7',
        'six-points-v8',
        'six-points-v9',
        'six-points-v10',
        'six-points-v11'
      ].includes(db.modelVersion) &&

      Number.isSafeInteger(
        db.modelStart
      )

        ? db.modelStart

        : sessions[0].id;

    const merged = new Map(

      next.history.map(
        r => [r.id, r]
      )
    );

    for (const r of sessions) {

      merged.set(r.id, r);
    }

    next.history =

      [...merged.values()].sort(
        (a, b) => a.id - b.id
      );

  } else {

    next.history.push(...incoming);
  }

  // ========================================
  // CHECK PREVIOUS PREDICTIONS
  // ========================================

  for (const r of incoming) {

    const old =
      next.predictions[String(r.id)];

    if (!old) {
      continue;
    }

    next.statistics.push({

      id: r.id,

      predicted: old.side,

      actual: r.result,

      confidence: old.confidence,

      scoreType:
        old.scoreType ||
        'legacy_estimate',

      correct:
        old.side === r.result
    });

    console.log(

      '[CHECK]',

      r.id,

      old.side === r.result

        ? 'DUNG'

        : 'SAI'
    );

    // ======================================
    // AUTO RESET ENGINE
    // ======================================

    // 10 lan luu y.
    // Sai >= 7, dung <= 3.
    // Reset va lay ngay 15 phien.

    if (old.caution === true) {

      next.cautionResults.push(

        Number(
          old.side === r.result
        )
      );

      next.cautionResults =

        next.cautionResults.slice(
          -RESET_COUNT
        );

      if (

        next.cautionResults.length ===
          RESET_COUNT &&

        next.cautionResults.reduce(
          (a, b) => a + b,
          0
        ) <= 3

      ) {

        next.modelStart =

          sessions.at(-1).id -

          MIN_WINDOW + 1;

        const merged = new Map(

          next.history.map(
            v => [v.id, v]
          )
        );

        for (const v of sessions) {

          merged.set(v.id, v);
        }

        next.history =

          [...merged.values()].sort(
            (a, b) => a.id - b.id
          );

        next.cautionResults = [];

        next.resetCount += 1;

        next.lastReset = {

          phien: r.id,

          reason:
            'caution_10_win_le_3',

          at: vnTime()
        };

        next.predictions = {};

        console.log(

          '[RESET]',

          r.id,

          'RESEED LATEST 15 SESSIONS'
        );
      }
    }
  }

  // ========================================
  // FIFO STORAGE
  // ========================================

  next.history =
    next.history.slice(-MAX);

  const latest =
    next.history.at(-1).id;

  const key =
    String(latest + 1);

  // ========================================
  // RECOVER LEGACY WAITING STATE
  // ========================================

  if (

    migration &&

    [
      'six-points-v10',
      'six-points-v11'
    ].includes(db.modelVersion) &&

    recent(
      next.history,
      next.modelStart
    ).length < MIN_WINDOW

  ) {

    next.modelStart =
      latest - MIN_WINDOW + 1;
  }

  const analysis = recent(

    next.history,

    next.modelStart
  );

  // ========================================
  // GENERATE NEXT PREDICTION
  // ========================================

  const prediction =

    analysis.length >= MIN_WINDOW

      ? (
          next.predictions[key] ||
          predict(analysis)
        )

      : null;

  next.predictions = prediction

    ? { [key]: prediction }

    : {};

  commit(next);

  // ========================================
  // CONSOLE LOGS
  // ========================================

  if (prediction) {

    console.log(

      '[PHIEN]',

      latest,

      '[KET QUA]',

      name(
        next.history.at(-1).result
      )
    );

    console.log(

      '[DU DOAN]',

      name(prediction.side),

      '[DIEM TIN HIEU]',

      scorePct(prediction.confidence)
    );

    console.log(

      '[DIEM TAI]',

      prediction.taiPoints?.toFixed(4),

      '[DIEM XIU]',

      prediction.xiuPoints?.toFixed(4)
    );

    console.log(

      '[PHAN TICH]',

      analysis.length + '/200',

      '[WINDOWS]',

      prediction.analysisWindows,

      '[CAUTION]',

      prediction.caution === true
    );

  } else {

    console.log(

      '[WAITING]',

      analysis.length + '/' + MIN_WINDOW
    );
  }

  return true;
}

// ==========================================
// AUTOMATIC API POLLING
// ==========================================

let lastSuccess = 0;
let lastError = false;

async function poll() {

  try {

    const res = await fetch(API_URL, {

      method: 'GET',

      headers: {
        Accept: 'application/json'
      },

      signal:
        AbortSignal.timeout(4500)
    });

    if (!res.ok) {

      throw new Error(
        'HTTP ' + res.status
      );
    }

    const sessions = parse(
      await res.json()
    );

    if (!sessions.length) {

      throw new Error(
        'No valid sessions'
      );
    }

    apply(sessions);

    lastSuccess = Date.now();

    lastError = false;

  } catch (e) {

    lastError = true;

    console.error(

      '[POLL ERROR]',

      e.message
    );
  }
}

// ==========================================
// MAIN API OUTPUT
// ==========================================

function output() {

  const r = db.history.at(-1);

  const p = r &&

    db.predictions[String(r.id + 1)];

  if (

    !r ||

    !p ||

    db.modelVersion !== VERSION

  ) {
    return null;
  }

  return {

    id: API_ID,

    phienhientai: r.id,

    ketqua: name(r.result),

    xucxac: r.dices,

    tong: r.point,

    dudoanphien: r.id + 1,

    dudoan: name(p.side),

    dotincay: scorePct(p.confidence),

    uptime: vnTime()
  };
}

// ==========================================
// JSON FORMAT
// ==========================================

function pretty(data) {

  return '{\n' +

    Object.entries(data).map(
      ([k, v]) =>

        '  ' +

        JSON.stringify(k) +

        ': ' +

        (
          Array.isArray(v)

            ? '[' +

              v.map(
                x => JSON.stringify(x)
              ).join(', ') +

              ']'

            : JSON.stringify(v)
        )

    ).join(',\n') +

    '\n}';
}

// ==========================================
// MAIN API ENDPOINT
// ==========================================

app.get(['/', '/api'], (req, res) => {

  const data = output();

  if (!data) {

    const n = recent(

      db.history,

      db.modelStart ?? Infinity

    ).length;

    res.set(

      'X-Analysis-Sessions',

      String(n)
    );

    return res.status(503).json({

      error: 'Dang cho du lieu API'
    });
  }

  const p = db.predictions[
    String(data.dudoanphien)
  ];

  res.set(

    'X-Dotincay-Meaning',

    p.scoreType === 'model_signal_score'

      ? 'Model signal score, not win probability'

      : 'Legacy probability estimate, not calibrated'
  );

  res.set(

    'X-Caution',

    p.caution === true

      ? 'true'

      : p.caution === false

        ? 'false'

        : 'unknown'
  );

  return res

    .type('application/json')

    .send(pretty(data));
});

// ==========================================
// HISTORY ENDPOINT
// ==========================================

app.get('/lichsu', (req, res) => {

  return res.json({

    id: API_ID,

    sophien: db.history.length,

    max: MAX,

    sophienphantich:

      db.modelVersion === VERSION

        ? recent(
            db.history,
            db.modelStart
          ).length

        : 0,

    chuoi: db.sequence,

    history: db.history
  });
});

// ==========================================
// STATISTICS ENDPOINT
// ==========================================

app.get('/thongke', (req, res) => {

  const rows =
    db.statistics.slice(-10);

  const wins = rows.filter(
    r => r.correct
  ).length;

  return res.json({

    id: API_ID,

    sophien: rows.length,

    dung: wins,

    sai: rows.length - wins,

    tyle: rows.length

      ? pct(
          100 * wins / rows.length
        )

      : null,

    chuoi: rows.map(

      r => r.correct ? 'W' : 'L'

    ).join(''),

    chitiet: rows.map(r => ({

      phien: r.id,

      dudoan: name(r.predicted),

      ketqua: name(r.actual),

      trangthai:

        r.correct ? 'DUNG' : 'SAI',

      dotincay:

        scorePct(r.confidence),

      loaidotincay:

        r.scoreType ||
        'legacy_estimate'
    }))
  });
});

// ==========================================
// HEALTH CHECK
// ==========================================

app.get('/health', (req, res) => {

  return res.json({

    status:

      lastError ||

      (
        lastSuccess &&
        Date.now() - lastSuccess > 15000
      )

        ? 'degraded'

        : lastSuccess

          ? 'online'

          : 'waiting',

    lastSuccess: lastSuccess

      ? new Date(
          lastSuccess + 25200000
        ).toISOString()
         .replace('Z', '+07:00')

      : null,

    history: db.history.length,

    uptime: process.uptime(),

    analysisSessions: recent(

      db.history,

      db.modelStart ?? Infinity

    ).length,

    cautionCount:

      db.cautionResults.length,

    resetCount:

      db.resetCount,

    lastReset:

      db.lastReset
  });
});

// ==========================================
// AUTO LOOP EVERY 5 SECONDS
// ==========================================

async function loop() {

  const started = Date.now();

  await poll();

  setTimeout(

    loop,

    Math.max(
      0,
      INTERVAL - (Date.now() - started)
    )
  );
}

// ==========================================
// START SERVER
// ==========================================

if (require.main === module) {

  app.listen(PORT, '0.0.0.0', () => {

    console.log(

      'LC79 MD5 API ONLINE',

      VERSION,

      'PORT:',

      PORT
    );

    console.log(

      'MODELS:', models.length,

      'MIN:', MIN_WINDOW,

      'MAX:', WINDOW,

      'FIFO:', MAX,

      'RANDOM: DISABLED'
    );

    loop();
  });
}

module.exports = {
  predict,
  parse,
  pretty,
  apply,
  output,
  entropy,
  cautionFlag
};

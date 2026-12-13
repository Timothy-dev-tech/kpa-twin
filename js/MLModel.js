/**
 * MLModel.js — Pure ES6+ Client-Side Machine Learning & Heuristic Search
 * Case Study A1: Mombasa Port Container Terminal (KPA)
 *
 * Implements:
 * 1. NaiveBayesCranePredictor: Gaussian + Categorical Naive Bayes trained on
 *    synthetic Kenyan KPA Kilindini terminal telemetry (with tunable Laplace alpha).
 * 2. AStarPortRouter: 2D Grid A* Heuristic Pathfinding with dynamic congestion
 *    and hazmat exclusion edge weights.
 */

export const KPA_TELEMETRY_DATASET = [
  // [berthQueue, windKnots, reeferLoadPct, craneAgeYears, hazmatIncident, label]
  [1, 8, 40, 4, 0, 'ON_TIME'],
  [2, 10, 45, 5, 0, 'ON_TIME'],
  [1, 12, 35, 3, 0, 'ON_TIME'],
  [2, 9, 50, 6, 0, 'ON_TIME'],
  [1, 14, 55, 5, 0, 'ON_TIME'],
  [2, 11, 48, 7, 0, 'ON_TIME'],
  [3, 10, 42, 4, 0, 'ON_TIME'],
  [1, 7, 38, 6, 0, 'ON_TIME'],
  [2, 13, 52, 5, 0, 'ON_TIME'],
  [3, 12, 46, 7, 0, 'ON_TIME'],
  [2, 15, 58, 8, 0, 'ON_TIME'],
  [1, 11, 44, 4, 0, 'ON_TIME'],

  [4, 17, 65, 9, 0, 'MODERATE_DELAY'],
  [3, 19, 72, 10, 0, 'MODERATE_DELAY'],
  [4, 16, 68, 8, 0, 'MODERATE_DELAY'],
  [5, 18, 70, 9, 0, 'MODERATE_DELAY'],
  [4, 21, 62, 11, 0, 'MODERATE_DELAY'],
  [3, 20, 76, 10, 0, 'MODERATE_DELAY'],
  [5, 15, 64, 9, 0, 'MODERATE_DELAY'],
  [4, 18, 74, 11, 0, 'MODERATE_DELAY'],
  [3, 22, 69, 8, 0, 'MODERATE_DELAY'],
  [5, 16, 71, 10, 0, 'MODERATE_DELAY'],
  [4, 19, 60, 12, 0, 'MODERATE_DELAY'],
  [3, 18, 66, 9, 1, 'MODERATE_DELAY'],

  [6, 25, 85, 14, 1, 'SEVERE_DELAY'],
  [7, 27, 88, 15, 1, 'SEVERE_DELAY'],
  [6, 24, 82, 13, 0, 'SEVERE_DELAY'],
  [8, 29, 90, 16, 1, 'SEVERE_DELAY'],
  [7, 26, 79, 14, 1, 'SEVERE_DELAY'],
  [6, 30, 86, 12, 1, 'SEVERE_DELAY'],
  [5, 28, 84, 15, 1, 'SEVERE_DELAY'],
  [7, 23, 91, 13, 1, 'SEVERE_DELAY'],
  [8, 25, 87, 14, 0, 'SEVERE_DELAY'],
  [6, 29, 80, 16, 1, 'SEVERE_DELAY'],
  [7, 31, 92, 15, 1, 'SEVERE_DELAY'],
  [5, 26, 88, 14, 1, 'SEVERE_DELAY']
];

const FEATURE_NAMES = [
  'Berth Queue (vessels)',
  'Coastal Wind (knots)',
  'Reefer Load (%)',
  'Crane Age (yrs)',
  'Hazmat Active'
];

export class NaiveBayesCranePredictor {
  constructor(laplaceAlpha = 1.0) {
    this.laplaceAlpha = laplaceAlpha;
    this.classes = ['ON_TIME', 'MODERATE_DELAY', 'SEVERE_DELAY'];
    this.model = null;
    this.train(KPA_TELEMETRY_DATASET, laplaceAlpha);
  }

  train(dataset, laplaceAlpha = this.laplaceAlpha) {
    this.laplaceAlpha = Math.max(0.05, Number(laplaceAlpha) || 1.0);
    const total = dataset.length;
    const stats = {};

    for (const cls of this.classes) {
      const rows = dataset.filter((r) => r[5] === cls);
      const count = rows.length;
      const prior = (count + this.laplaceAlpha) / (total + this.classes.length * this.laplaceAlpha);

      const means = [];
      const stds = [];
      for (let f = 0; f < 4; f++) {
        const vals = rows.map((r) => r[f]);
        const mean = vals.reduce((a, b) => a + b, 0) / Math.max(1, vals.length);
        const variance =
          vals.reduce((acc, v) => acc + (v - mean) ** 2, 0) / Math.max(1, vals.length);
        means.push(mean);
        // Variance floor prevents divide-by-zero in Gaussian PDF
        stds.push(Math.sqrt(variance + 0.5));
      }

      // Categorical binary feature (hazmatActive in {0, 1}) with Laplace smoothing
      const hazmatOnes = rows.filter((r) => r[4] === 1).length;
      const pHazmat1 = (hazmatOnes + this.laplaceAlpha) / (count + 2 * this.laplaceAlpha);

      stats[cls] = { prior, means, stds, pHazmat1, count };
    }

    this.model = stats;
    return {
      samples: total,
      laplaceAlpha: this.laplaceAlpha,
      classes: this.classes
    };
  }

  gaussianLogPdf(x, mean, std) {
    const z = (x - mean) / std;
    return -0.5 * Math.log(2 * Math.PI * std * std) - 0.5 * z * z;
  }

  predict(features) {
    const x = [
      Number(features.berthQueue ?? 2),
      Number(features.windKnots ?? 12),
      Number(features.reeferLoadPct ?? 50),
      Number(features.craneAgeYears ?? 6),
      features.hazmatActive ? 1 : 0
    ];

    const logScores = {};
    const featureContribs = {};

    for (const cls of this.classes) {
      const st = this.model[cls];
      let logP = Math.log(st.prior);
      const contribs = [];

      for (let f = 0; f < 4; f++) {
        const lp = this.gaussianLogPdf(x[f], st.means[f], st.stds[f]);
        logP += lp;
        contribs.push({ feature: FEATURE_NAMES[f], value: x[f], logLikelihood: lp });
      }

      const pBin = x[4] === 1 ? st.pHazmat1 : 1 - st.pHazmat1;
      const lpBin = Math.log(Math.max(1e-6, pBin));
      logP += lpBin;
      contribs.push({ feature: FEATURE_NAMES[4], value: x[4], logLikelihood: lpBin });

      logScores[cls] = logP;
      featureContribs[cls] = contribs;
    }

    // Log-sum-exp normalization
    const maxLog = Math.max(...Object.values(logScores));
    const expScores = {};
    let sumExp = 0;
    for (const cls of this.classes) {
      const e = Math.exp(logScores[cls] - maxLog);
      expScores[cls] = e;
      sumExp += e;
    }

    const probabilities = {};
    for (const cls of this.classes) {
      probabilities[cls] = Number((expScores[cls] / sumExp).toFixed(4));
    }

    const predictedClass = this.classes.reduce((best, cls) =>
      probabilities[cls] > probabilities[best] ? cls : best
    , this.classes[0]);

    // Compute normalized feature importance relative to ON_TIME vs SEVERE_DELAY separation
    const predictedContribs = featureContribs[predictedClass];
    const baselineContribs = featureContribs[predictedClass === 'ON_TIME' ? 'SEVERE_DELAY' : 'ON_TIME'];
    const rawImportance = predictedContribs.map((item, idx) => ({
      feature: item.feature,
      value: item.value,
      deltaLogLikelihood: Number((item.logLikelihood - baselineContribs[idx].logLikelihood).toFixed(3))
    }));

    const maxMag = Math.max(0.01, ...rawImportance.map((i) => Math.abs(i.deltaLogLikelihood)));
    const featureImportance = rawImportance
      .map((i) => ({
        ...i,
        weightPct: Math.round((Math.abs(i.deltaLogLikelihood) / maxMag) * 100)
      }))
      .sort((a, b) => b.weightPct - a.weightPct);

    return {
      predictedClass,
      confidence: probabilities[predictedClass],
      probabilities,
      featureImportance,
      laplaceAlpha: this.laplaceAlpha
    };
  }
}

export class AStarPortRouter {
  constructor(cols = 10, rows = 8) {
    this.cols = cols;
    this.rows = rows;
    // Static container stack bays (obstacles on the yard grid)
    this.staticObstacles = new Set([
      '2,2', '2,3', '3,2', '3,3',
      '6,2', '6,3', '7,2', '7,3',
      '2,5', '3,5', '6,5', '7,5'
    ]);
  }

  key(x, z) {
    return `${x},${z}`;
  }

  heuristic(a, b) {
    // Admissible Manhattan heuristic for 4-connected grid
    return Math.abs(a.x - b.x) + Math.abs(a.z - b.z);
  }

  findPath(start, goal, dynamicHazards = [], options = {}) {
    const t0 = performance.now();
    const hazardWeight = Number(options.hazardWeight ?? 18);
    const congestionLevel = Number(options.congestionLevel ?? 0);
    const blockedLanes = new Set(options.blockedCells || []);

    // Build dynamic cell penalty & hard-block map
    const hardBlocked = new Set([...this.staticObstacles, ...blockedLanes]);
    const cellPenalty = new Map();

    for (const hz of dynamicHazards) {
      const radius = hz.radius ?? 1;
      for (let dx = -radius; dx <= radius; dx++) {
        for (let dz = -radius; dz <= radius; dz++) {
          const nx = hz.x + dx;
          const nz = hz.z + dz;
          if (nx < 0 || nx >= this.cols || nz < 0 || nz >= this.rows) continue;
          const dist = Math.abs(dx) + Math.abs(dz);
          const k = this.key(nx, nz);
          if (dist === 0) {
            hardBlocked.add(k);
          } else {
            const prev = cellPenalty.get(k) || 0;
            cellPenalty.set(k, prev + hazardWeight / dist);
          }
        }
      }
    }

    // Berth apron congestion penalty along z = 0..1
    if (congestionLevel > 0) {
      for (let x = 0; x < this.cols; x++) {
        for (let z = 0; z <= 1; z++) {
          const k = this.key(x, z);
          cellPenalty.set(k, (cellPenalty.get(k) || 0) + congestionLevel * 0.6);
        }
      }
    }

    const startKey = this.key(start.x, start.z);
    const goalKey = this.key(goal.x, goal.z);
    hardBlocked.delete(startKey);
    hardBlocked.delete(goalKey);

    const open = new Map();
    const closed = new Set();
    const cameFrom = new Map();
    const gScore = new Map();
    const fScore = new Map();

    gScore.set(startKey, 0);
    fScore.set(startKey, this.heuristic(start, goal));
    open.set(startKey, { ...start, f: fScore.get(startKey) });

    let exploredCount = 0;
    const dirs = [
      { dx: 1, dz: 0 },
      { dx: -1, dz: 0 },
      { dx: 0, dz: 1 },
      { dx: 0, dz: -1 }
    ];

    while (open.size > 0) {
      // Pick node in open set with lowest f(n)
      let currentKey = null;
      let currentNode = null;
      for (const [k, node] of open.entries()) {
        if (!currentNode || node.f < currentNode.f) {
          currentKey = k;
          currentNode = node;
        }
      }

      if (currentKey === goalKey) {
        const path = [];
        let traceKey = currentKey;
        while (traceKey) {
          const [px, pz] = traceKey.split(',').map(Number);
          path.unshift({ x: px, z: pz });
          traceKey = cameFrom.get(traceKey);
        }
        const totalCost = Number((gScore.get(goalKey) ?? 0).toFixed(2));
        return {
          found: true,
          path,
          totalCost,
          gCost: totalCost,
          hStart: this.heuristic(start, goal),
          exploredCount,
          hazardWeight,
          blockedCells: Array.from(hardBlocked),
          penaltyCells: Object.fromEntries(cellPenalty),
          computeMs: Number((performance.now() - t0).toFixed(2))
        };
      }

      open.delete(currentKey);
      closed.add(currentKey);
      exploredCount++;

      for (const { dx, dz } of dirs) {
        const nx = currentNode.x + dx;
        const nz = currentNode.z + dz;
        if (nx < 0 || nx >= this.cols || nz < 0 || nz >= this.rows) continue;

        const nk = this.key(nx, nz);
        if (closed.has(nk) || hardBlocked.has(nk)) continue;

        const stepCost = 1 + (cellPenalty.get(nk) || 0);
        const tentativeG = (gScore.get(currentKey) ?? Infinity) + stepCost;

        if (tentativeG < (gScore.get(nk) ?? Infinity)) {
          cameFrom.set(nk, currentKey);
          gScore.set(nk, tentativeG);
          const h = this.heuristic({ x: nx, z: nz }, goal);
          const f = tentativeG + h;
          fScore.set(nk, f);
          open.set(nk, { x: nx, z: nz, f });
        }
      }
    }

    return {
      found: false,
      path: [],
      totalCost: Infinity,
      gCost: Infinity,
      hStart: this.heuristic(start, goal),
      exploredCount,
      hazardWeight,
      blockedCells: Array.from(hardBlocked),
      penaltyCells: Object.fromEntries(cellPenalty),
      computeMs: Number((performance.now() - t0).toFixed(2))
    };
  }
}

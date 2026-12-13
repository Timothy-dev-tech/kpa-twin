/**
 * aiWorker.js — Dedicated Web Worker for 60 FPS A-Frame Execution
 * Runs Naive Bayes training/inference, A* pathfinding, and Hybrid Symbolic Inference
 * off the main rendering thread.
 */

import { NaiveBayesCranePredictor, AStarPortRouter } from './MLModel.js';
import { HybridInferenceEngine } from './InferenceEngine.js';

let predictor = null;
let router = null;
let engine = null;
let kbData = null;

async function initModels(hyperparams = {}) {
  if (!kbData) {
    const resp = await fetch('../kb.json');
    kbData = await resp.json();
  }
  const alpha = Number(hyperparams.laplaceAlpha ?? 1.0);
  predictor = new NaiveBayesCranePredictor(alpha);
  router = new AStarPortRouter(10, 8);
  engine = new HybridInferenceEngine(kbData);
}

self.onmessage = async (event) => {
  const { type, payload } = event.data;

  try {
    if (type === 'INIT') {
      await initModels(payload?.hyperparams);
      self.postMessage({ type: 'READY', kbMeta: kbData.metadata, fopl: kbData.foplConstraints });
      return;
    }

    if (!engine) {
      await initModels(payload?.hyperparams);
    }

    if (type === 'UPDATE_HYPERPARAMS') {
      const alpha = Number(payload?.laplaceAlpha ?? 1.0);
      predictor.train(undefined, alpha);
      // Re-use default dataset inside predictor
      predictor = new NaiveBayesCranePredictor(alpha);
    }

    if (type === 'EVALUATE_TWIN' || type === 'UPDATE_HYPERPARAMS') {
      const sensorState = payload.sensorState;
      const hyperparams = payload.hyperparams || {};

      // 1. Client-Side Naive Bayes Prediction
      const mlResult = predictor.predict({
        berthQueue: sensorState.berthQueue,
        windKnots: sensorState.windKnots,
        reeferLoadPct: sensorState.reeferLoadPct,
        craneAgeYears: sensorState.craneAgeYears,
        hazmatActive: sensorState.hazmatClass3Active || sensorState.hazmatClass6Leak
      });

      // 2. Hybrid Symbolic + Non-Monotonic Inference
      const inferenceReport = engine.run(sensorState, mlResult, {
        thermalThreshold: hyperparams.thermalThreshold ?? 48
      });

      // 3. Build Dynamic Hazard & Blocked-Lane Constraints from Inference Output
      const dynamicHazards = [];
      const blockedCells = [];

      // Hazmat Class 3 stack at grid (4, 3)
      if (sensorState.hazmatClass3Active) {
        dynamicHazards.push({
          x: 4,
          z: 3,
          radius: inferenceReport.actions.safetyIsolationActive ? 2 : 1,
          label: 'IMDG Class 3'
        });
      }

      // Hazmat Class 6 stack at grid (5, 4)
      if (sensorState.hazmatClass6Leak) {
        dynamicHazards.push({
          x: 5,
          z: 4,
          radius: inferenceReport.workingMemory.exclusion_radius_expanded?.value ? 2 : 1,
          label: 'IMDG Class 6.1'
        });
      }

      // If Non-Monotonic reasoning retracted Lane A (z=1) or Lane B (z=4)
      if (!inferenceReport.actions.laneAClear) {
        blockedCells.push('3,1', '4,1', '5,1');
      }
      if (!inferenceReport.actions.laneBClear) {
        blockedCells.push('4,4', '5,4');
      }

      // Crane #1 outage blocks berth apron cell (1,1)
      if (!inferenceReport.actions.crane1Operational) {
        blockedCells.push('1,1', '2,1');
      }

      // 4. 2D Grid A* Pathfinding from Berth Apron (0, 1) to SGR Rail Gate (9, 6)
      const astarResult = router.findPath(
        { x: 0, z: 1 },
        { x: 9, z: 6 },
        dynamicHazards,
        {
          hazardWeight: hyperparams.hazardWeight ?? 18,
          congestionLevel: sensorState.berthQueue,
          blockedCells
        }
      );

      self.postMessage({
        type: 'EVALUATION_RESULT',
        payload: {
          mlResult,
          inferenceReport,
          astarResult,
          dynamicHazards
        }
      });
    }
  } catch (err) {
    self.postMessage({
      type: 'ERROR',
      error: err?.message || String(err)
    });
  }
};

/**
 * main.js — Hybrid AI <-> A-Frame 3D Bridge & Operator Console
 * Connects DOM controls, 3D raycast events, and Web Worker ML/Inference pipeline.
 */

import { registerPortComponents } from './aframeComponents.js';

registerPortComponents();

const state = {
  sensorState: {
    hazmatClass3Active: false,
    hazmatClass6Leak: false,
    craneFaultActive: false,
    reeferFaultActive: false,
    containerTempC: 31,
    gasPpm: 2,
    reeferTempC: -18,
    ambientTempC: 31,
    windKnots: 12,
    berthQueue: 2,
    reeferLoadPct: 52,
    craneAgeYears: 6
  },
  hyperparams: {
    hazardWeight: 18,
    laplaceAlpha: 1.0,
    thermalThreshold: 48
  }
};

const worker = new Worker('./js/aiWorker.js', { type: 'module' });

function evaluateTwin(messageType = 'EVALUATE_TWIN') {
  worker.postMessage({
    type: messageType,
    payload: {
      sensorState: state.sensorState,
      hyperparams: state.hyperparams
    }
  });
}

function update3DScene(data) {
  const { mlResult, inferenceReport, astarResult, dynamicHazards } = data;
  const actions = inferenceReport.actions;

  // 1. Update Hazmat & Reefer Container Visual States
  const hazmat3El = document.getElementById('stack-hazmat3');
  const hazmat6El = document.getElementById('stack-hazmat6');
  const reeferEl = document.getElementById('stack-reefer');
  const sprinkler3El = document.getElementById('sprinklers-hazmat3');
  const craneArmEl = document.getElementById('crane-1-boom');

  if (hazmat3El) {
    hazmat3El.setAttribute('port-container', 'faulty', state.sensorState.hazmatClass3Active);
  }
  if (hazmat6El) {
    hazmat6El.setAttribute('port-container', 'faulty', state.sensorState.hazmatClass6Leak);
  }
  if (reeferEl) {
    reeferEl.setAttribute('port-container', 'faulty', state.sensorState.reeferFaultActive);
  }
  if (sprinkler3El) {
    sprinkler3El.setAttribute('sprinkler-particles', 'active', actions.sprinklersEngaged);
  }
  if (craneArmEl) {
    craneArmEl.setAttribute(
      'material',
      'color',
      actions.crane1Operational ? '#f59e0b' : '#ef4444'
    );
  }

  // 2. Update A* Route Path & AGVs
  const pathVis = document.getElementById('astar-visualizer');
  const pathStr = JSON.stringify(astarResult.path || []);
  const hazardsStr = JSON.stringify(dynamicHazards || []);
  const isRerouted = !actions.laneBClear || !actions.laneAClear || actions.agvRerouteRequired;

  if (pathVis) {
    pathVis.setAttribute('astar-path-visualizer', {
      pathJson: pathStr,
      hazardsJson: hazardsStr,
      rerouted: isRerouted
    });
  }

  const agv1 = document.getElementById('agv-1');
  const agv2 = document.getElementById('agv-2');
  const agvSpeed = inferenceReport.workingMemory.agv_speed_governed?.value ? 2.4 : 4.6;

  if (agv1) {
    agv1.setAttribute('agv-mover', {
      pathJson: pathStr,
      speed: agvSpeed,
      halted: actions.fullYardEvacuation || !astarResult.found
    });
  }
  if (agv2) {
    agv2.setAttribute('agv-mover', {
      pathJson: pathStr,
      speed: agvSpeed * 0.9,
      halted: actions.fullYardEvacuation || !astarResult.found
    });
  }

  // 3. Update Floating 3D Diegetic XAI HUD inside A-Frame
  const topRules = inferenceReport.firedRules
    .slice(0, 4)
    .map((r) => `${r.id} [CF=${r.effectiveCF.toFixed(2)}] ${r.name}`)
    .join('\n');
  const retractedText =
    inferenceReport.retractedDefaults.length > 0
      ? inferenceReport.retractedDefaults.map((d) => `RETRACTED: ${d.fact} (by ${d.retractedByRule})`).join('\n')
      : 'No default beliefs retracted';
  const topFeat = mlResult.featureImportance[0];

  const hudText = [
    `KPA MOMBASA XAI TRACE BOARD`,
    `ML Delay: ${mlResult.predictedClass} (${(mlResult.confidence * 100).toFixed(1)}%) | Alpha=${mlResult.laplaceAlpha}`,
    `Top ML Driver: ${topFeat.feature} = ${topFeat.value} (Weight ${topFeat.weightPct}%)`,
    `A* Route: ${astarResult.found ? `${astarResult.path.length} nodes, Cost f=${astarResult.totalCost}, Explored=${astarResult.exploredCount}` : 'BLOCKED'}`,
    `--- FIRED RULES (${inferenceReport.firedRules.length}) ---`,
    topRules || 'Nominal baseline',
    `--- NON-MONOTONIC BELIEF REVISION ---`,
    retractedText
  ].join('\n');

  const xaiHudEl = document.getElementById('xai-3d-panel');
  if (xaiHudEl) {
    xaiHudEl.setAttribute('xai-3d-hud', 'summaryText', hudText);
  }

  // 4. Update 2D Operator Trace Drawer
  renderOperatorHUD(data);
}

function renderOperatorHUD(data) {
  const { mlResult, inferenceReport, astarResult } = data;

  const mlBadge = document.getElementById('ui-ml-pred');
  if (mlBadge) {
    mlBadge.textContent = `${mlResult.predictedClass} (${(mlResult.confidence * 100).toFixed(1)}%)`;
  }

  const astarEl = document.getElementById('ui-astar-cost');
  if (astarEl) {
    astarEl.textContent = astarResult.found
      ? `f(n)=${astarResult.totalCost} · ${astarResult.path.length} steps · ${astarResult.exploredCount} nodes (${astarResult.computeMs}ms)`
      : 'NO SAFE ROUTE';
  }

  const xaiWhy = document.getElementById('ui-xai-why');
  if (xaiWhy) {
    xaiWhy.textContent = `${inferenceReport.xaiSummary.whyQueried} ${inferenceReport.xaiSummary.howCombined}`;
  }

  const rulesList = document.getElementById('ui-fired-rules');
  if (rulesList) {
    rulesList.innerHTML = inferenceReport.firedRules
      .map(
        (r) => `
      <div class="rule-item">
        <div class="rule-head">
          <strong>${r.id}: ${r.name}</strong>
          <span>P=${r.priority} · CF=${r.effectiveCF}</span>
        </div>
        <div class="rule-fopl">${r.fopl}</div>
        <div class="rule-exp">${r.explanation}</div>
      </div>`
      )
      .join('');
  }

  const retractList = document.getElementById('ui-retracted');
  if (retractList) {
    retractList.innerHTML =
      inferenceReport.retractedDefaults.length === 0
        ? '<span class="muted">All default lane & schedule beliefs intact.</span>'
        : inferenceReport.retractedDefaults
            .map(
              (d) =>
                `<div class="retract-item">Revoked <code>${d.fact}</code> (was CF=${d.previousCF}) ← <strong>${d.retractedByRule}</strong></div>`
            )
            .join('');
  }
}

// Wire 3D Raycast Container Clicks
window.addEventListener('kpa-container-clicked', (e) => {
  const { cargoType } = e.detail;
  if (cargoType === 'HAZMAT3') {
    state.sensorState.hazmatClass3Active = !state.sensorState.hazmatClass3Active;
    state.sensorState.containerTempC = state.sensorState.hazmatClass3Active ? 54 : 31;
  } else if (cargoType === 'HAZMAT6') {
    state.sensorState.hazmatClass6Leak = !state.sensorState.hazmatClass6Leak;
    state.sensorState.gasPpm = state.sensorState.hazmatClass6Leak ? 48 : 2;
  } else if (cargoType === 'REEFER') {
    state.sensorState.reeferFaultActive = !state.sensorState.reeferFaultActive;
    state.sensorState.reeferTempC = state.sensorState.reeferFaultActive ? 15 : -18;
  }
  syncButtonStates();
  evaluateTwin();
});

function syncButtonStates() {
  const map = {
    'btn-hazmat3': state.sensorState.hazmatClass3Active,
    'btn-hazmat6': state.sensorState.hazmatClass6Leak,
    'btn-crane': state.sensorState.craneFaultActive,
    'btn-reefer': state.sensorState.reeferFaultActive
  };
  for (const [id, active] of Object.entries(map)) {
    const el = document.getElementById(id);
    if (el) el.classList.toggle('active-fault', active);
  }
}

function bindControls() {
  document.getElementById('btn-hazmat3')?.addEventListener('click', () => {
    state.sensorState.hazmatClass3Active = !state.sensorState.hazmatClass3Active;
    state.sensorState.containerTempC = state.sensorState.hazmatClass3Active ? 54 : 31;
    syncButtonStates();
    evaluateTwin();
  });

  document.getElementById('btn-hazmat6')?.addEventListener('click', () => {
    state.sensorState.hazmatClass6Leak = !state.sensorState.hazmatClass6Leak;
    state.sensorState.gasPpm = state.sensorState.hazmatClass6Leak ? 48 : 2;
    syncButtonStates();
    evaluateTwin();
  });

  document.getElementById('btn-crane')?.addEventListener('click', () => {
    state.sensorState.craneFaultActive = !state.sensorState.craneFaultActive;
    state.sensorState.windKnots = state.sensorState.craneFaultActive ? 25 : 12;
    state.sensorState.berthQueue = state.sensorState.craneFaultActive ? 6 : 2;
    state.sensorState.craneAgeYears = state.sensorState.craneFaultActive ? 14 : 6;
    syncButtonStates();
    evaluateTwin();
  });

  document.getElementById('btn-reefer')?.addEventListener('click', () => {
    state.sensorState.reeferFaultActive = !state.sensorState.reeferFaultActive;
    state.sensorState.reeferTempC = state.sensorState.reeferFaultActive ? 15 : -18;
    state.sensorState.reeferLoadPct = state.sensorState.reeferFaultActive ? 86 : 52;
    syncButtonStates();
    evaluateTwin();
  });

  document.getElementById('btn-reset')?.addEventListener('click', () => {
    Object.assign(state.sensorState, {
      hazmatClass3Active: false,
      hazmatClass6Leak: false,
      craneFaultActive: false,
      reeferFaultActive: false,
      containerTempC: 31,
      gasPpm: 2,
      reeferTempC: -18,
      ambientTempC: 31,
      windKnots: 12,
      berthQueue: 2,
      reeferLoadPct: 52,
      craneAgeYears: 6
    });
    syncButtonStates();
    evaluateTwin();
  });

  // Viva Hyperparameter Controls
  document.getElementById('param-hazard-weight')?.addEventListener('input', (e) => {
    state.hyperparams.hazardWeight = Number(e.target.value);
    document.getElementById('val-hazard-weight').textContent = e.target.value;
    evaluateTwin();
  });

  document.getElementById('param-alpha')?.addEventListener('input', (e) => {
    state.hyperparams.laplaceAlpha = Number(e.target.value);
    document.getElementById('val-alpha').textContent = e.target.value;
    evaluateTwin('UPDATE_HYPERPARAMS');
  });

  document.getElementById('param-temp-thresh')?.addEventListener('input', (e) => {
    state.hyperparams.thermalThreshold = Number(e.target.value);
    document.getElementById('val-temp-thresh').textContent = `${e.target.value}°C`;
    evaluateTwin();
  });
}

worker.onmessage = (event) => {
  const { type, payload, error } = event.data;
  if (type === 'READY') {
    evaluateTwin();
  } else if (type === 'EVALUATION_RESULT') {
    update3DScene(payload);
  } else if (type === 'ERROR') {
    console.error('AI Worker Error:', error);
  }
};

document.addEventListener('DOMContentLoaded', () => {
  bindControls();
  worker.postMessage({ type: 'INIT', payload: { hyperparams: state.hyperparams } });
});

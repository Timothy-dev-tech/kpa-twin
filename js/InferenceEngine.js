/**
 * InferenceEngine.js — Hybrid Forward-Chaining + Non-Monotonic Belief Revision
 * Case Study A1: Mombasa Port Container Terminal (KPA)
 *
 * Combines:
 * - Declarative rules & FOPL constraints from kb.json
 * - Certainty Factor (CF in [-1, 1]) propagation & MYCIN combination
 * - Non-Monotonic Default Reasoning & Belief Revision (retracting cleared lanes)
 * - Explicit Conflict Resolution (Safety Isolation > Non-Monotonic > Reroute > Schedule)
 * - Explainable AI (XAI) Proof Trace generation
 */

export class HybridInferenceEngine {
  constructor(kb) {
    this.kb = kb;
    this.workingMemory = new Map();
    this.retractedDefaults = [];
    this.firedRules = [];
    this.conflictLog = [];
  }

  combineCF(cf1, cf2) {
    if (cf1 >= 0 && cf2 >= 0) {
      return Number((cf1 + cf2 * (1 - cf1)).toFixed(4));
    }
    if (cf1 < 0 && cf2 < 0) {
      return Number((cf1 + cf2 * (1 + cf1)).toFixed(4));
    }
    const denom = 1 - Math.min(Math.abs(cf1), Math.abs(cf2));
    if (denom <= 1e-6) return 0;
    return Number(((cf1 + cf2) / denom).toFixed(4));
  }

  assertFact(fact, value, cf = 1.0, source = 'SENSOR', meta = '') {
    const existing = this.workingMemory.get(fact);
    if (existing && existing.value === value && existing.source !== 'DEFAULT') {
      const combined = this.combineCF(existing.cf, cf);
      this.workingMemory.set(fact, {
        fact,
        value,
        cf: combined,
        source,
        meta: meta || existing.meta
      });
    } else {
      this.workingMemory.set(fact, { fact, value, cf, source, meta });
    }
  }

  retractFact(fact, reasonRuleId, reasonName) {
    const existing = this.workingMemory.get(fact);
    if (existing) {
      this.workingMemory.delete(fact);
      this.retractedDefaults.push({
        fact,
        previousValue: existing.value,
        previousCF: existing.cf,
        previousSource: existing.source,
        retractedByRule: reasonRuleId,
        reason: reasonName
      });
      return true;
    }
    return false;
  }

  evaluateCondition(cond) {
    const entry = this.workingMemory.get(cond.fact);
    if (!entry) {
      // For 'neq' on an unasserted boolean flag, treat absent as false
      if (cond.op === 'neq' && cond.value === true) {
        return { matched: true, cf: 0.85 };
      }
      return { matched: false, cf: 0 };
    }

    const v = entry.value;
    let matched = false;
    switch (cond.op) {
      case 'eq':
        matched = v === cond.value;
        break;
      case 'neq':
        matched = v !== cond.value;
        break;
      case 'gte':
        matched = Number(v) >= Number(cond.value);
        break;
      case 'gt':
        matched = Number(v) > Number(cond.value);
        break;
      case 'lte':
        matched = Number(v) <= Number(cond.value);
        break;
      case 'lt':
        matched = Number(v) < Number(cond.value);
        break;
      default:
        matched = false;
    }

    return { matched, cf: matched ? entry.cf : 0 };
  }

  evaluateRule(rule, dynamicOverrides = {}) {
    // Allow live Viva hyperparameter override of Rule R01 thermal threshold
    let minAntecedentCF = 1.0;
    for (const rawCond of rule.conditions) {
      const cond = { ...rawCond };
      if (
        rule.id === 'R01' &&
        cond.fact === 'container_temp_c' &&
        dynamicOverrides.thermalThreshold !== undefined
      ) {
        cond.value = Number(dynamicOverrides.thermalThreshold);
      }
      const res = this.evaluateCondition(cond);
      if (!res.matched) {
        return { satisfied: false, effectiveCF: 0 };
      }
      minAntecedentCF = Math.min(minAntecedentCF, Math.abs(res.cf));
    }

    const effectiveCF = Number((rule.cf * minAntecedentCF).toFixed(4));
    return { satisfied: true, effectiveCF };
  }

  run(sensorState, mlPrediction, dynamicOverrides = {}) {
    this.workingMemory.clear();
    this.retractedDefaults = [];
    this.firedRules = [];
    this.conflictLog = [];

    // 1. Seed Non-Monotonic Default Assumptions
    for (const def of this.kb.defaults || []) {
      this.assertFact(def.fact, def.value, def.cf, 'DEFAULT', def.label);
    }

    // 2. Assert Live Port Telemetry & Fault Injections
    const sensorEntries = {
      hazmat_class3_active: Boolean(sensorState.hazmatClass3Active),
      hazmat_class6_leak: Boolean(sensorState.hazmatClass6Leak),
      crane_fault_active: Boolean(sensorState.craneFaultActive),
      reefer_fault_active: Boolean(sensorState.reeferFaultActive),
      container_temp_c: Number(sensorState.containerTempC ?? 31),
      gas_ppm: Number(sensorState.gasPpm ?? 2),
      reefer_temp_c: Number(sensorState.reeferTempC ?? -18),
      ambient_temp_c: Number(sensorState.ambientTempC ?? 31),
      wind_knots: Number(sensorState.windKnots ?? 12),
      berth_queue: Number(sensorState.berthQueue ?? 2),
      reefer_load_pct: Number(sensorState.reeferLoadPct ?? 50),
      crane_age_years: Number(sensorState.craneAgeYears ?? 6)
    };

    for (const [k, v] of Object.entries(sensorEntries)) {
      this.assertFact(k, v, 0.98, 'SENSOR', 'Live Terminal Telemetry');
    }

    // 3. Fuse ML Classifier Predictions into Symbolic Working Memory
    if (mlPrediction) {
      this.assertFact('ml_delay_class', mlPrediction.predictedClass, mlPrediction.confidence, 'ML', 'NaiveBayesCranePredictor');
      this.assertFact('ml_delay_prob', mlPrediction.confidence, mlPrediction.confidence, 'ML', 'Posterior P(class|X)');
    }

    // 4. Iterative Forward-Chaining with Explicit Conflict Resolution
    const firedSet = new Set();
    let changed = true;
    let cycle = 0;

    while (changed && cycle < 15) {
      changed = false;
      cycle++;

      // Conflict Set: all unfired rules whose conditions currently hold
      const agenda = [];
      for (const rule of this.kb.rules) {
        if (firedSet.has(rule.id)) continue;
        const evalRes = this.evaluateRule(rule, dynamicOverrides);
        if (evalRes.satisfied) {
          agenda.push({ rule, effectiveCF: evalRes.effectiveCF });
        }
      }

      if (agenda.length === 0) break;

      // Conflict Resolution Strategy:
      // 1) Highest Priority Tier (SAFETY_ISOLATION=100 > NON_MONOTONIC=90 > ...)
      // 2) Highest Specificity (number of conditions)
      // 3) Highest Effective Certainty Factor
      agenda.sort((a, b) => {
        if (b.rule.priority !== a.rule.priority) return b.rule.priority - a.rule.priority;
        if (b.rule.conditions.length !== a.rule.conditions.length) {
          return b.rule.conditions.length - a.rule.conditions.length;
        }
        return b.effectiveCF - a.effectiveCF;
      });

      if (agenda.length > 1) {
        this.conflictLog.push({
          cycle,
          candidates: agenda.map((a) => `${a.rule.id}(P=${a.rule.priority},CF=${a.effectiveCF})`),
          selected: agenda[0].rule.id,
          rationale: `Selected ${agenda[0].rule.id} [${agenda[0].rule.tier}] over ${agenda
            .slice(1)
            .map((x) => x.rule.id)
            .join(', ')}`
        });
      }

      const chosen = agenda[0];
      const { rule, effectiveCF } = chosen;
      firedSet.add(rule.id);
      changed = true;

      // Non-Monotonic Retraction Step
      const retractedNow = [];
      for (const factToRetract of rule.retracts || []) {
        if (this.retractFact(factToRetract, rule.id, rule.name)) {
          retractedNow.push(factToRetract);
        }
      }

      // Assert Rule Conclusions
      for (const conc of rule.conclusions) {
        this.assertFact(conc.fact, conc.value, effectiveCF, 'DERIVED', `Fired by ${rule.id}`);
      }

      this.firedRules.push({
        cycle,
        id: rule.id,
        name: rule.name,
        tier: rule.tier,
        priority: rule.priority,
        ruleCF: rule.cf,
        effectiveCF,
        fopl: rule.fopl,
        retracted: retractedNow,
        conclusions: rule.conclusions.map((c) => `${c.fact}=${c.value}`),
        explanation: rule.explanation
      });
    }

    // 5. Derive Physical 3D Actuation Flags for A-Frame Bridge
    const wmObj = {};
    for (const [k, v] of this.workingMemory.entries()) {
      wmObj[k] = v;
    }

    const actions = {
      sprinklersEngaged: Boolean(wmObj.sprinklers_engaged?.value),
      safetyIsolationActive: Boolean(wmObj.safety_isolation_active?.value),
      toxicPlumeAlert: Boolean(wmObj.toxic_plume_alert?.value),
      fullYardEvacuation: Boolean(wmObj.full_yard_evacuation?.value),
      laneAClear: Boolean(wmObj.transit_lane_clear_A?.value),
      laneBClear: Boolean(wmObj.transit_lane_clear_B?.value),
      berthTurnaroundNormal: Boolean(wmObj.berth_turnaround_normal?.value),
      crane1Operational: Boolean(wmObj.crane_gantry_1_operational?.value),
      reeferSpoilageRisk: Boolean(wmObj.reefer_spoilage_risk?.value),
      agvRerouteRequired: Boolean(wmObj.agv_reroute_required?.value),
      thermalWatchActive: Boolean(wmObj.thermal_watch_active?.value)
    };

    const highestFired = this.firedRules[0] || null;
    const xaiSummary = {
      whyQueried: highestFired
        ? `Queried ${highestFired.fopl} because telemetry triggered ${highestFired.id} (${highestFired.tier}).`
        : 'Routine berth monitoring cycle active.',
      howCombined: mlPrediction
        ? `Naive Bayes classified ${mlPrediction.predictedClass} (P=${(mlPrediction.confidence * 100).toFixed(1)}%), fused with ${this.firedRules.length} symbolic rules (${this.retractedDefaults.length} default beliefs retracted).`
        : 'Symbolic evaluation complete.'
    };

    return {
      workingMemory: wmObj,
      firedRules: this.firedRules,
      retractedDefaults: this.retractedDefaults,
      conflictLog: this.conflictLog,
      actions,
      xaiSummary
    };
  }
}

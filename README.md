# KPA Mombasa Port — 3D Berth & Hazmat Triage Twin (Case Study A1)

**Course:** COM 316: Artificial Intelligence and Expert Systems (Karatina University)  
**Stream:** Group A — Transport, Energy & Critical Infrastructure  
**Case Study:** A1 — Mombasa Port Container Terminal (Kilindini Harbour)  
**Architecture:** Client-Side Neuro-Symbolic & Hybrid AI Control System (A-Frame + ES6+ Web Worker, zero backend dependencies)

---

## 1. System Overview & 4 AI Pillars

This 3D digital twin simulates container yard safety, crane delay forecasting, and Automated Guided Vehicle (AGV) routing at the Mombasa Port Container Terminal using four decoupled browser-native AI layers:

1. **Formal Logic & Declarative Knowledge Base (`kb.json`)**
   - **28 compound production rules** (`R01–R28`) covering IMDG Class 3 flammable thermal spikes, Class 6.1 toxic gas leaks, STS gantry crane breakdowns, and coastal reefer power faults.
   - **First-Order Predicate Logic (FOPL)** safety invariants (`FOPL-1` through `FOPL-4`).
   - **Non-Monotonic / Default Reasoning:** Seeds default operational beliefs (`transit_lane_clear_A`, `transit_lane_clear_B`, `berth_turnaround_normal`, `crane_gantry_1_operational`, `reefer_grid_stable`) and automatically retracts them when sensor anomalies trigger.
   - **Uncertainty Modeling:** MYCIN-style Certainty Factors ($CF \in [-1, 1]$).

2. **Client-Side Machine Learning & Heuristic Search (`js/MLModel.js`)**
   - **`NaiveBayesCranePredictor`:** Pure ES6+ Gaussian + Categorical Naive Bayes classifier trained client-side on 36 historical Kilindini terminal shift telemetry records (`berthQueue`, `windKnots`, `reeferLoadPct`, `craneAgeYears`, `hazmatActive`). Outputs posterior probabilities (`ON_TIME`, `MODERATE_DELAY`, `SEVERE_DELAY`) and log-likelihood feature importance weights.
   - **`AStarPortRouter`:** 2D Grid A\* pathfinder (`10 × 8` yard grid) with dynamic berth congestion penalties, crane outage blocks, and adjustable hazmat exclusion radii.

3. **Hybrid Inference & Web Worker Bridge (`js/InferenceEngine.js`, `js/aiWorker.js`)**
   - Forward-chaining inference engine with explicit **Conflict Resolution** (`SAFETY_ISOLATION` priority `100` > `NON_MONOTONIC_RETRACT` `90` > `HAZMAT_MITIGATION` `80` > `AGV_REROUTE` `65` > `REEFER_COOLING` `50` > `BERTH_SCHEDULE` `20`).
   - Fuses Naive Bayes posteriors with symbolic rules inside a dedicated ES6 Web Worker (`aiWorker.js`) to keep the 3D WebGL scene running smoothly at 60 FPS.

4. **3D Spatial Scene & Explainable AI (XAI) HUD (`index.html`, `js/aframeComponents.js`, `js/main.js`)**
   - Custom `AFRAME.registerComponent()` entities: `port-container` (raycast clickable fault injector), `sprinkler-particles` (3D fire-suppression droplets), `astar-path-visualizer` (glowing 3D A\* route lines & hazard rings), `agv-mover` (animated AGVs), and `xai-3d-hud` (floating 3D diegetic proof trace board).

---

## 2. Folder Structure

```text
kpa-twin/
├── index.html                 # A-Frame 3D port scene & operator HUD
├── README.md                  # Project overview, run guide & Viva playbook
├── kb.json                    # 28 production rules, FOPL constraints & defaults
├── css/
│   └── styles.css             # Operator HUD & viewport stylesheet
└── js/
    ├── MLModel.js             # Naive Bayes classifier & 2D Grid A* router
    ├── InferenceEngine.js     # Forward-chaining, CF algebra & belief revision
    ├── aiWorker.js            # Off-thread Web Worker orchestrator
    ├── aframeComponents.js    # Custom A-Frame 3D ECS components
    └── main.js                # UI event bindings & 3D-to-Worker bridge
```

---

## 3. Running Locally in VS Code

> **Important:** Because this project uses ES6 Modules (`<script type="module">`) and a module Web Worker (`aiWorker.js`), you must serve it over HTTP rather than opening `index.html` via `file://`.

### Option A: VS Code Live Server (Recommended)
1. Open the `kpa-twin/` folder in **VS Code**.
2. Install the **Live Server** extension (`ritwickdey.LiveServer`).
3. Right-click `index.html` and choose **Open with Live Server**.

### Option B: Terminal HTTP Server
```bash
cd kpa-twin
npx serve .
# or with Python:
python3 -m http.server 5500
```
Then open `http://localhost:5500` (or the printed port) in Chrome, Edge, or Firefox.

---

## 4. Interactive Controls & Fault Scenarios

- **3D Raycast Interaction:** Click directly on the **IMDG CLASS 3**, **IMDG CLASS 6**, or **REEFER STACK** containers in the 3D scene to inject or clear faults.
- **Operator Sidebar Buttons:**
  - **Class 3 Thermal Spike:** Raises container temperature to `54°C`, fires `R01`/`R04`, retracts `transit_lane_clear_B` and `berth_turnaround_normal`, activates 3D sprinkler particles, and reroutes AGVs via A\*.
  - **Class 6 Toxic Leak:** Raises gas concentration to `48 ppm`, fires `R02`, retracts both Lanes A & B, and displays toxic isolation rings.
  - **Crane #1 Breakdown:** Simulates crane outage (`windKnots = 25`, `berthQueue = 6`, `craneAgeYears = 14`), shifting Naive Bayes to `SEVERE_DELAY` and routing AGVs around Berth 11.
  - **Reefer Power Fault:** Raises reefer temperature to `+15°C` (`R07`, `R16`, `R19`), triggering cold-chain spoilage mitigation.

---

## 5. 4-Member Team Split & Viva Defense Cheatsheet

| Member | Primary Module(s) | Live Viva Modification Demo |
| :--- | :--- | :--- |
| **Member 1** | `kb.json` | Adjust a rule's Certainty Factor (`cf`), priority, or `container_temp_c` threshold live; explain FOPL invariants and non-monotonic `retracts`. |
| **Member 2** | `js/MLModel.js` | Adjust **Naive Bayes Laplace Alpha** or **A\* Hazard Weight** sliders live (or edit `KPA_TELEMETRY_DATASET`) and explain posterior probability & `f(n) = g(n) + h(n)` shifts. |
| **Member 3** | `js/InferenceEngine.js`, `js/aiWorker.js` | Explain MYCIN CF combination, conflict resolution order (`SAFETY_ISOLATION` > `BERTH_SCHEDULE`), and non-blocking Web Worker messaging. |
| **Member 4** | `index.html`, `css/styles.css`, `js/aframeComponents.js`, `js/main.js` | Explain A-Frame ECS registration, raycast click events, 3D sprinkler particles, and how the floating 3D XAI board updates from Working Memory. |

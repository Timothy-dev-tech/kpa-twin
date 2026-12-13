/**
 * aframeComponents.js — Custom AFRAME.registerComponent() Entities
 * Mutates 3D scene entities in real time from InferenceEngine & A* Worker outputs.
 */

/* global AFRAME, THREE */

// Convert 10x8 Grid (x: 0..9, z: 0..7) to A-Frame World Coordinates
export function gridToWorld(gx, gz) {
  const cellSize = 3.2;
  const originX = -14.4;
  const originZ = -11.2;
  return {
    x: originX + gx * cellSize,
    z: originZ + gz * cellSize
  };
}

export function registerPortComponents() {
  if (typeof AFRAME === 'undefined') return;

  // 1. Clickable Port Container with Fault Injection & Visual State
  if (!AFRAME.components['port-container']) {
    AFRAME.registerComponent('port-container', {
      schema: {
        stackId: { type: 'string', default: 'C1' },
        cargoType: { type: 'string', default: 'DRY' }, // DRY | REEFER | HAZMAT3 | HAZMAT6
        baseColor: { type: 'string', default: '#1e6091' },
        faulty: { type: 'boolean', default: false }
      },

      init() {
        this.el.classList.add('clickable');
        this.onClick = () => {
          window.dispatchEvent(
            new CustomEvent('kpa-container-clicked', {
              detail: {
                stackId: this.data.stackId,
                cargoType: this.data.cargoType
              }
            })
          );
        };
        this.el.addEventListener('click', this.onClick);
        this.updateAppearance();
      },

      update() {
        this.updateAppearance();
      },

      updateAppearance() {
        if (this.data.faulty) {
          const alertColor = this.data.cargoType === 'HAZMAT6' ? '#a855f7' : '#ef4444';
          this.el.setAttribute('material', {
            color: alertColor,
            emissive: alertColor,
            emissiveIntensity: 0.65,
            roughness: 0.35
          });
        } else {
          this.el.setAttribute('material', {
            color: this.data.baseColor,
            emissive: '#000000',
            emissiveIntensity: 0,
            roughness: 0.55
          });
        }
      },

      remove() {
        this.el.removeEventListener('click', this.onClick);
      }
    });
  }

  // 2. Automated 3D Fire-Suppression Sprinkler Particle System
  if (!AFRAME.components['sprinkler-particles']) {
    AFRAME.registerComponent('sprinkler-particles', {
      schema: {
        active: { type: 'boolean', default: false },
        count: { type: 'number', default: 120 }
      },

      init() {
        const count = this.data.count;
        const geo = new THREE.BufferGeometry();
        const positions = new Float32Array(count * 3);
        const velocities = new Float32Array(count);

        for (let i = 0; i < count; i++) {
          positions[i * 3] = (Math.random() - 0.5) * 3.4;
          positions[i * 3 + 1] = Math.random() * 4.2;
          positions[i * 3 + 2] = (Math.random() - 0.5) * 3.4;
          velocities[i] = 2.5 + Math.random() * 2.5;
        }

        geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
        const mat = new THREE.PointsMaterial({
          color: '#7dd3fc',
          size: 0.16,
          transparent: true,
          opacity: 0.85
        });

        this.velocities = velocities;
        this.points = new THREE.Points(geo, mat);
        this.points.visible = this.data.active;
        this.el.setObject3D('sprinkler-mesh', this.points);
      },

      update() {
        if (this.points) {
          this.points.visible = this.data.active;
        }
      },

      tick(time, dt) {
        if (!this.data.active || !this.points) return;
        const delta = Math.min(dt / 1000, 0.05);
        const posAttr = this.points.geometry.getAttribute('position');
        const arr = posAttr.array;

        for (let i = 0; i < this.data.count; i++) {
          arr[i * 3 + 1] -= this.velocities[i] * delta;
          if (arr[i * 3 + 1] < 0.1) {
            arr[i * 3] = (Math.random() - 0.5) * 3.4;
            arr[i * 3 + 1] = 4.2;
            arr[i * 3 + 2] = (Math.random() - 0.5) * 3.4;
          }
        }
        posAttr.needsUpdate = true;
      }
    });
  }

  // 3. Dynamic 3D A* Route Line & Hazard Cell Visualizer
  if (!AFRAME.components['astar-path-visualizer']) {
    AFRAME.registerComponent('astar-path-visualizer', {
      schema: {
        pathJson: { type: 'string', default: '[]' },
        hazardsJson: { type: 'string', default: '[]' },
        rerouted: { type: 'boolean', default: false }
      },

      update() {
        // Clear previous route markers
        while (this.el.firstChild) {
          this.el.removeChild(this.el.firstChild);
        }

        let path = [];
        let hazards = [];
        try {
          path = JSON.parse(this.data.pathJson);
          hazards = JSON.parse(this.data.hazardsJson);
        } catch {
          return;
        }

        const routeColor = this.data.rerouted ? '#f59e0b' : '#22d3ee';

        // Draw route segments & waypoint beacons
        for (let i = 0; i < path.length; i++) {
          const wp = gridToWorld(path[i].x, path[i].z);
          const node = document.createElement('a-cylinder');
          node.setAttribute('position', `${wp.x} 0.12 ${wp.z}`);
          node.setAttribute('radius', '0.28');
          node.setAttribute('height', '0.1');
          node.setAttribute('material', `color: ${routeColor}; emissive: ${routeColor}; emissiveIntensity: 0.7`);
          this.el.appendChild(node);

          if (i < path.length - 1) {
            const nextWp = gridToWorld(path[i + 1].x, path[i + 1].z);
            const midX = (wp.x + nextWp.x) / 2;
            const midZ = (wp.z + nextWp.z) / 2;
            const len = Math.hypot(nextWp.x - wp.x, nextWp.z - wp.z);
            const angleY = (Math.atan2(nextWp.x - wp.x, nextWp.z - wp.z) * 180) / Math.PI;

            const seg = document.createElement('a-box');
            seg.setAttribute('position', `${midX} 0.1 ${midZ}`);
            seg.setAttribute('rotation', `0 ${angleY} 0`);
            seg.setAttribute('width', '0.26');
            seg.setAttribute('height', '0.06');
            seg.setAttribute('depth', String(len));
            seg.setAttribute('material', `color: ${routeColor}; emissive: ${routeColor}; emissiveIntensity: 0.8`);
            this.el.appendChild(seg);
          }
        }

        // Draw translucent hazard isolation rings
        for (const hz of hazards) {
          const hw = gridToWorld(hz.x, hz.z);
          const ring = document.createElement('a-ring');
          ring.setAttribute('position', `${hw.x} 0.14 ${hw.z}`);
          ring.setAttribute('rotation', '-90 0 0');
          ring.setAttribute('radius-inner', String(hz.radius * 2.5));
          ring.setAttribute('radius-outer', String(hz.radius * 2.5 + 0.35));
          ring.setAttribute('material', 'color: #ef4444; emissive: #ef4444; emissiveIntensity: 0.85; side: double; opacity: 0.85');
          this.el.appendChild(ring);
        }
      }
    });
  }

  // 4. Automated Guided Vehicle (AGV) following Live A* Waypoints
  if (!AFRAME.components['agv-mover']) {
    AFRAME.registerComponent('agv-mover', {
      schema: {
        pathJson: { type: 'string', default: '[]' },
        speed: { type: 'number', default: 4.5 },
        phaseOffset: { type: 'number', default: 0 },
        halted: { type: 'boolean', default: false }
      },

      init() {
        this.waypoints = [];
        this.targetIdx = 1;
        this.progress = this.data.phaseOffset;
      },

      update(oldData) {
        if (oldData.pathJson !== this.data.pathJson) {
          try {
            const gridPath = JSON.parse(this.data.pathJson);
            this.waypoints = gridPath.map((p) => gridToWorld(p.x, p.z));
            if (this.waypoints.length > 0 && this.targetIdx >= this.waypoints.length) {
              this.targetIdx = Math.min(1, this.waypoints.length - 1);
            }
          } catch {
            this.waypoints = [];
          }
        }
      },

      tick(time, dt) {
        if (this.data.halted || this.waypoints.length < 2) return;
        const delta = Math.min(dt / 1000, 0.05);

        const target = this.waypoints[this.targetIdx];
        if (!target) return;

        const pos = this.el.object3D.position;
        const dx = target.x - pos.x;
        const dz = target.z - pos.z;
        const dist = Math.hypot(dx, dz);

        if (dist < 0.25) {
          this.targetIdx = (this.targetIdx + 1) % this.waypoints.length;
          if (this.targetIdx === 0) {
            const start = this.waypoints[0];
            pos.set(start.x, 0.35, start.z);
            this.targetIdx = 1;
          }
          return;
        }

        const step = Math.min(dist, this.data.speed * delta);
        pos.x += (dx / dist) * step;
        pos.z += (dz / dist) * step;
        pos.y = 0.35;

        const yaw = Math.atan2(dx, dz);
        this.el.object3D.rotation.y = yaw;
      }
    });
  }

  // 5. Floating 3D Diegetic Explainable AI (XAI) & Logic Trace HUD
  if (!AFRAME.components['xai-3d-hud']) {
    AFRAME.registerComponent('xai-3d-hud', {
      schema: {
        summaryText: { type: 'string', default: 'Initializing Neuro-Symbolic Engine...' }
      },

      update() {
        const textEl = this.el.querySelector('.xai-hud-text');
        if (textEl) {
          textEl.setAttribute('value', this.data.summaryText);
        }
      }
    });
  }
}

import { SlidersHorizontal, X, Cpu, Layers } from "lucide-react";
import { MODEL_SPECS, ZONE_CONFIG_FILES } from "../services/inferenceApi";
import type {
  InferenceConfig,
  ModelId,
  SeatCountingMethod,
  ZoneOption,
} from "../types/canteen";

interface ConfigSidebarProps {
  config: InferenceConfig;
  zoneOptions?: ZoneOption[];
  onChange: (patch: Partial<InferenceConfig>) => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

const MODEL_ORDER: ModelId[] = [
  "yolo11s-p2",
  "yolo11s",
  "rtdetr-l",
  "fasterrcnn-r50-fpn-v2",
];

const METHODS: Array<{ id: SeatCountingMethod; label: string; desc: string }> = [
  { id: "gap", label: "Gap", desc: "Contiguous free space" },
  { id: "slot", label: "Slot", desc: "Fixed grid slots" },
  { id: "capacity", label: "Capacity", desc: "Bench total minus dets" },
];

export function ConfigSidebar({
  config,
  zoneOptions,
  onChange,
  collapsed,
  onToggleCollapse,
  mobileOpen,
  onCloseMobile,
}: ConfigSidebarProps) {
  const activeModel = MODEL_SPECS[config.modelId];
  const zones =
    zoneOptions && zoneOptions.length > 0 ? zoneOptions : ZONE_CONFIG_FILES;

  return (
    <>
      {mobileOpen ? (
        <div
          className="drawer-backdrop"
          onClick={onCloseMobile}
          aria-hidden="true"
        />
      ) : null}

      <aside
        className={`floating-card config-sidebar ${
          collapsed ? "config-sidebar--collapsed" : ""
        } ${mobileOpen ? "config-sidebar--mobile-open" : ""}`}
        aria-label="Detection and Seat Logic Configuration"
      >
        <div className="panel-header">
          <div className="panel-header__title">
            <SlidersHorizontal size={15} />
            {!collapsed ? <span>Detection &amp; Seat Logic</span> : null}
          </div>
          <div className="panel-header__actions">
            <button
              type="button"
              className="icon-chip-btn desktop-only-btn"
              onClick={onToggleCollapse}
              title={collapsed ? "Expand configuration" : "Collapse configuration"}
              aria-label={collapsed ? "Expand configuration" : "Collapse configuration"}
            >
              {collapsed ? "»" : "«"}
            </button>
            <button
              type="button"
              className="icon-chip-btn mobile-only-btn"
              onClick={onCloseMobile}
              aria-label="Close configuration drawer"
            >
              <X size={15} />
            </button>
          </div>
        </div>

        {!collapsed ? (
          <div className="config-scroll">
            {/* 1. Model Selector */}
            <section className="config-group">
              <div className="config-group__label">
                <Cpu size={13} />
                <span>Detector Model</span>
              </div>
              <select
                className="field-select"
                value={config.modelId}
                onChange={(e) =>
                  onChange({ modelId: e.target.value as ModelId })
                }
                aria-label="Detector Model"
              >
                {MODEL_ORDER.map((id) => {
                  const spec = MODEL_SPECS[id];
                  return (
                    <option key={id} value={id}>
                      {spec.label}
                    </option>
                  );
                })}
              </select>
              <div className="model-meta-bar">
                <span>{activeModel.paradigm}</span>
                <span className="tabular-mono">
                  mAP {activeModel.map50.toFixed(3)} · {activeModel.gpuFps} FPS
                </span>
              </div>
            </section>

            {/* 2. Thresholds */}
            <section className="config-group">
              <div className="slider-row">
                <label htmlFor="conf-slider">Confidence Threshold</label>
                <span className="tabular-mono">
                  {config.confThreshold.toFixed(2)}
                </span>
              </div>
              <input
                id="conf-slider"
                type="range"
                min={0.1}
                max={0.85}
                step={0.05}
                value={config.confThreshold}
                onChange={(e) =>
                  onChange({ confThreshold: Number(e.target.value) })
                }
                className="range-input"
              />

              <div className="slider-row">
                <label htmlFor="iou-slider">IoU Threshold (NMS)</label>
                <span className="tabular-mono">
                  {config.iouThreshold.toFixed(2)}
                </span>
              </div>
              <input
                id="iou-slider"
                type="range"
                min={0.2}
                max={0.85}
                step={0.05}
                value={config.iouThreshold}
                onChange={(e) =>
                  onChange({ iouThreshold: Number(e.target.value) })
                }
                className="range-input"
              />
            </section>

            {/* 3. Seat-Counting Method */}
            <section className="config-group">
              <div className="config-group__label">
                <span>Seat-Counting Method</span>
              </div>
              <div className="segmented-3" role="group" aria-label="Seat counting method">
                {METHODS.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    className={`segmented-3__btn ${
                      config.method === m.id ? "segmented-3__btn--active" : ""
                    }`}
                    onClick={() => onChange({ method: m.id })}
                    title={m.desc}
                  >
                    {m.label}
                  </button>
                ))}
              </div>

              <div className="slider-row">
                <label htmlFor="seat-width-slider">Seat Width</label>
                <span className="tabular-mono">{config.seatWidthCm} cm</span>
              </div>
              <input
                id="seat-width-slider"
                type="range"
                min={35}
                max={70}
                step={5}
                value={config.seatWidthCm}
                onChange={(e) =>
                  onChange({ seatWidthCm: Number(e.target.value) })
                }
                className="range-input"
              />

              <div className="slider-row">
                <label htmlFor="min-item-slider">Min Item Width</label>
                <span className="tabular-mono">{config.minItemWidthCm} cm</span>
              </div>
              <input
                id="min-item-slider"
                type="range"
                min={15}
                max={45}
                step={5}
                value={config.minItemWidthCm}
                onChange={(e) =>
                  onChange({ minItemWidthCm: Number(e.target.value) })
                }
                className="range-input"
              />
            </section>

            {/* 4. Temporal Smoothing */}
            <section className="config-group">
              <div className="toggle-row">
                <label htmlFor="smoothing-toggle">Temporal Smoothing</label>
                <button
                  id="smoothing-toggle"
                  type="button"
                  role="switch"
                  aria-checked={config.smoothingEnabled}
                  className={`switch-pill ${
                    config.smoothingEnabled ? "switch-pill--on" : ""
                  }`}
                  onClick={() =>
                    onChange({ smoothingEnabled: !config.smoothingEnabled })
                  }
                >
                  <span className="switch-pill__knob" />
                </button>
              </div>
              {config.smoothingEnabled ? (
                <>
                  <div className="slider-row">
                    <label htmlFor="smooth-sec-slider">Window Duration</label>
                    <span className="tabular-mono">
                      {config.smoothingSeconds}s
                    </span>
                  </div>
                  <input
                    id="smooth-sec-slider"
                    type="range"
                    min={1}
                    max={6}
                    step={1}
                    value={config.smoothingSeconds}
                    onChange={(e) =>
                      onChange({ smoothingSeconds: Number(e.target.value) })
                    }
                    className="range-input"
                  />
                </>
              ) : null}
            </section>

            {/* 5. Zone Config & Overlay Visibility */}
            <section className="config-group">
              <div className="config-group__label">
                <Layers size={13} />
                <span>Camera Zone Config</span>
              </div>
              <select
                className="field-select"
                value={config.zoneConfigFile}
                onChange={(e) => onChange({ zoneConfigFile: e.target.value })}
                aria-label="Zone configuration JSON"
              >
                {zones.map((z) => (
                  <option key={z.id} value={z.id}>
                    {z.label}
                  </option>
                ))}
              </select>

              <div className="checkbox-stack">
                <label className="check-item">
                  <input
                    type="checkbox"
                    checked={config.showBoxes}
                    onChange={(e) => onChange({ showBoxes: e.target.checked })}
                  />
                  <span>Detection Bounding Boxes</span>
                </label>
                <label className="check-item">
                  <input
                    type="checkbox"
                    checked={config.showZonePolygons}
                    onChange={(e) =>
                      onChange({ showZonePolygons: e.target.checked })
                    }
                  />
                  <span>Seat &amp; Table Polygons</span>
                </label>
                <label className="check-item">
                  <input
                    type="checkbox"
                    checked={config.showZoneCoords}
                    onChange={(e) =>
                      onChange({ showZoneCoords: e.target.checked })
                    }
                  />
                  <span>Zone Vertex Coordinates</span>
                </label>
              </div>
            </section>
          </div>
        ) : null}
      </aside>
    </>
  );
}

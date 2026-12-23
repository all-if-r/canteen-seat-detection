import { Link, useSearchParams } from "react-router-dom";

export function AppWorkspacePlaceholder() {
  const [searchParams, setSearchParams] = useSearchParams();
  const mode = searchParams.get("mode") ?? "monitor";

  return (
    <div className="placeholder-shell">
      <header className="placeholder-header">
        <div>
          <strong style={{ fontFamily: "var(--font-display)", fontSize: "1.2rem" }}>
            ADA YANG DUDUK?
          </strong>
          <span
            style={{
              marginLeft: 12,
              fontFamily: "var(--font-mono)",
              fontSize: 12,
              color: "var(--ink-secondary)",
            }}
          >
            // Detection Workspace
          </span>
        </div>
        <Link to="/" className="action-btn">
          Back to 3D Stage
        </Link>
      </header>

      <main className="placeholder-main">
        <p className="placeholder-kicker">
          // Active route: /app{searchParams.get("mode") ? `?mode=${mode}` : ""} · WebGL stage unmounted
        </p>
        <h1 className="placeholder-title">
          {mode === "upload"
            ? "Upload Video or Photo"
            : mode === "live"
              ? "Connect CCTV or Camera Device"
              : "Canteen Monitoring Workspace"}
        </h1>
        <p className="placeholder-desc">
          The 3D WebGL stage has been cleanly unmounted to free GPU memory for
          real-time inference. Workspace controls and live multi-monitor room
          streaming will mount here in the next step.
        </p>
        <div className="placeholder-tabs">
          <button
            type="button"
            className={`action-btn ${mode === "monitor" ? "action-btn--primary" : ""}`}
            onClick={() => setSearchParams({})}
          >
            Overview
          </button>
          <button
            type="button"
            className={`action-btn ${mode === "upload" ? "action-btn--primary" : ""}`}
            onClick={() => setSearchParams({ mode: "upload" })}
          >
            Upload Media
          </button>
          <button
            type="button"
            className={`action-btn ${mode === "live" ? "action-btn--primary" : ""}`}
            onClick={() => setSearchParams({ mode: "live" })}
          >
            Live Camera
          </button>
          <Link to="/display/kantin-utama" className="action-btn">
            Preview Kiosk Display (/display/kantin-utama)
          </Link>
        </div>
      </main>

      <footer style={{ fontFamily: "var(--font-mono)", fontSize: 12, color: "var(--ink-secondary)" }}>
        Models ready: YOLO11s · Faster R-CNN ResNet50-FPN v2 · RT-DETR-L
      </footer>
    </div>
  );
}

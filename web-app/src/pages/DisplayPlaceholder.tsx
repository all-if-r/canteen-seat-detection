import { Link, useParams } from "react-router-dom";

export function DisplayPlaceholder() {
  const { roomId } = useParams<{ roomId: string }>();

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
            // Kiosk Display · Room: {roomId}
          </span>
        </div>
        <Link to="/app" className="action-btn">
          Open Workspace
        </Link>
      </header>

      <main className="placeholder-main">
        <p className="placeholder-kicker">
          // Active route: /display/{roomId} · Multi-monitor subscriber ready
        </p>
        <h1 className="placeholder-title">Canteen Live Status Board</h1>
        <p className="placeholder-desc">
          Subscribed to room <strong>{roomId}</strong>. Any number of canteen
          monitors can open this URL simultaneously without re-running model
          inference.
        </p>
        <div className="placeholder-tabs">
          <Link to="/" className="action-btn">
            Back to 3D Stage
          </Link>
        </div>
      </main>

      <footer style={{ fontFamily: "var(--font-mono)", fontSize: 12, color: "var(--ink-secondary)" }}>
        Zero frames persisted to disk · In-memory WebSocket broadcast
      </footer>
    </div>
  );
}

import { useCallback, useEffect, useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { Maximize, Minimize, Radio, Sparkles } from "lucide-react";
import {
  DEFAULT_INFERENCE_CONFIG,
  MODEL_SPECS,
  evaluateAllRooms,
  getBackendMode,
} from "../services/inferenceApi";
import {
  readStoredRoomSnapshot,
  subscribeRoomDisplay,
} from "../services/displaySync";
import type { EvaluatedRoom, ModelSpec } from "../types/canteen";

function formatClock(date: Date): string {
  return date.toLocaleTimeString("id-ID", {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  });
}

export function DisplayKioskPage() {
  const { roomId = "kantin-utama" } = useParams();
  const [clock, setClock] = useState(() => new Date());
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [syncedAt, setSyncedAt] = useState<number | null>(null);
  const [syncSource, setSyncSource] = useState<"channel" | "local">("local");

  const fallbackRooms = useMemo(
    () => evaluateAllRooms(DEFAULT_INFERENCE_CONFIG, 0),
    []
  );

  const initialSnapshot = useMemo(
    () => readStoredRoomSnapshot(roomId),
    [roomId]
  );

  const [room, setRoom] = useState<EvaluatedRoom>(
    () =>
      initialSnapshot?.room ??
      fallbackRooms.find((r) => r.id === roomId) ??
      fallbackRooms[0]
  );

  const [activeModel, setActiveModel] = useState<ModelSpec>(
    () => initialSnapshot?.activeModel ?? MODEL_SPECS.yolo11s
  );

  // Sync room if route parameter changes
  useEffect(() => {
    const snap = readStoredRoomSnapshot(roomId);
    if (snap) {
      setRoom(snap.room);
      setActiveModel(snap.activeModel);
      setSyncedAt(snap.sentAt);
      setSyncSource("channel");
    } else {
      const found =
        fallbackRooms.find((r) => r.id === roomId) ?? fallbackRooms[0];
      setRoom(found);
      setSyncSource("local");
    }
  }, [roomId, fallbackRooms]);

  // Subscribe to real-time BroadcastChannel updates from `/`
  useEffect(() => {
    return subscribeRoomDisplay(roomId, (msg) => {
      setRoom(msg.room);
      setActiveModel(msg.activeModel);
      setSyncedAt(msg.sentAt);
      setSyncSource("channel");
    });
  }, [roomId]);

  // Digital clock ticker
  useEffect(() => {
    const id = window.setInterval(() => setClock(new Date()), 1000);
    return () => window.clearInterval(id);
  }, []);

  useEffect(() => {
    const onFs = () => setIsFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener("fullscreenchange", onFs);
    return () => document.removeEventListener("fullscreenchange", onFs);
  }, []);

  const toggleFullscreen = useCallback(async () => {
    try {
      if (!document.fullscreenElement) {
        await document.documentElement.requestFullscreen();
      } else {
        await document.exitFullscreen();
      }
    } catch {
      // Ignore fullscreen denial in headless/sandbox environments
    }
  }, []);

  const { summary } = room;
  const occupancyPct =
    summary.totalCapacity > 0
      ? Math.round(
          ((summary.occupied + summary.reserved) / summary.totalCapacity) * 100
        )
      : 0;

  return (
    <div className="kiosk-shell">
      {/* Kiosk Top Header */}
      <header className="kiosk-header">
        <div className="kiosk-header__left">
          <span className="kiosk-brand">ADA YANG DUDUK?</span>
          <h1 className="kiosk-room-title">{room.name}</h1>
          <span className="kiosk-room-sub">
            {room.floorLabel} · {room.seatingTypeLabel}
          </span>
        </div>

        <div className="kiosk-header__right">
          <div className="kiosk-clock tabular-mono">{formatClock(clock)}</div>
          <div className="kiosk-controls">
            <span className="kiosk-sync-pill">
              <Radio size={13} />
              <span>
                {syncSource === "channel"
                  ? "Live Sync · BroadcastChannel"
                  : getBackendMode() === "fastapi"
                  ? "FastAPI Live"
                  : "Standby Snapshot"}
              </span>
            </span>
            <button
              type="button"
              className="ghost-btn"
              onClick={() => void toggleFullscreen()}
            >
              {isFullscreen ? <Minimize size={15} /> : <Maximize size={15} />}
              <span>{isFullscreen ? "Exit Fullscreen" : "Fullscreen"}</span>
            </button>
          </div>
        </div>
      </header>

      {/* Hero Sisa Kursi Kosong + 4-Color Summary Strip */}
      <section className="kiosk-hero" aria-label="Seat availability overview">
        <div className="kiosk-hero-counter">
          <span className="kiosk-hero-counter__label">SISA KURSI KOSONG</span>
          <div className="kiosk-hero-counter__row">
            <strong className="kiosk-hero-counter__num tabular-mono">
              {summary.free}
            </strong>
            <span className="kiosk-hero-counter__cap tabular-mono">
              / {summary.totalCapacity} kursi
            </span>
          </div>
          <div className="kiosk-occupancy-bar" aria-hidden="true">
            <div
              className="kiosk-occupancy-bar__fill"
              style={{ width: `${occupancyPct}%` }}
            />
          </div>
        </div>

        <div className="kiosk-kpi-strip">
          <div className="kiosk-kpi kiosk-kpi--free">
            <span>Free</span>
            <strong className="tabular-mono">{summary.free}</strong>
          </div>
          <div className="kiosk-kpi kiosk-kpi--occupied">
            <span>Occupied</span>
            <strong className="tabular-mono">{summary.occupied}</strong>
          </div>
          <div className="kiosk-kpi kiosk-kpi--reserved">
            <span>Reserved</span>
            <strong className="tabular-mono">{summary.reserved}</strong>
          </div>
          <div className="kiosk-kpi kiosk-kpi--cleaning">
            <span>Needs Cleaning</span>
            <strong className="tabular-mono">
              {summary.needsCleaningTables}
            </strong>
          </div>
        </div>
      </section>

      {/* Large High-Readability Table & Bench Status Grid */}
      <main className="kiosk-table-grid">
        {room.tables.map((table) => (
          <article
            key={table.id}
            className={`kiosk-table-card ${
              table.needsCleaning ? "kiosk-table-card--cleaning" : ""
            }`}
          >
            <div className="kiosk-table-card__head">
              <div>
                <span className="kiosk-table-id tabular-mono">{table.id}</span>
                <h2>{table.label}</h2>
              </div>
              <div
                className={`kiosk-free-badge tabular-mono ${
                  table.free > 0
                    ? "kiosk-free-badge--open"
                    : "kiosk-free-badge--full"
                }`}
              >
                {table.free} Kosong
              </div>
            </div>

            {table.needsCleaning ? (
              <div className="kiosk-cleaning-banner">
                <Sparkles size={15} />
                <span>Perlu Dibersihkan ({table.tablewareCount} piring/gelas sisa)</span>
              </div>
            ) : null}

            <div className="kiosk-bench-list">
              {table.benches.map((bench) => (
                <div key={bench.id} className="kiosk-bench-row">
                  <div className="kiosk-bench-row__label">
                    <span className="tabular-mono">{bench.id}</span>
                    <span className="tabular-mono">
                      {bench.free}/{bench.capacity} free
                    </span>
                  </div>
                  <div className="slot-bar slot-bar--kiosk">
                    {bench.slots.map((slot) => (
                      <span
                        key={slot.index}
                        className={`slot-pip slot-pip--${slot.status}`}
                      />
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </article>
        ))}
      </main>

      {/* Compact Footer with Room Quick-Switch Links */}
      <footer className="kiosk-footer">
        <div className="kiosk-footer__rooms">
          {fallbackRooms.map((r) => (
            <Link
              key={r.id}
              to={`/display/${r.id}`}
              className={`kiosk-room-link ${
                r.id === room.id ? "kiosk-room-link--active" : ""
              }`}
            >
              {r.shortName}
            </Link>
          ))}
        </div>
        <div className="kiosk-footer__meta tabular-mono">
          <span>Model: {activeModel.label}</span>
          {syncedAt ? (
            <span>
              Last sync: {new Date(syncedAt).toLocaleTimeString("id-ID", { hour12: false })}
            </span>
          ) : null}
        </div>
      </footer>
    </div>
  );
}

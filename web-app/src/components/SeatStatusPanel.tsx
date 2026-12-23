import { useMemo, useState } from "react";
import { Sparkles, UploadCloud, Users } from "lucide-react";
import type { EvaluatedRoom, EvaluatedTable } from "../types/canteen";

interface SeatStatusPanelProps {
  room: EvaluatedRoom | null;
  highlightedTableId: string | null;
  onSelectTable: (tableId: string | null) => void;
  emptyTitle?: string;
  emptyDescription?: string;
}

type TableFilter = "all" | "free" | "cleaning";

export function SeatStatusPanel({
  room,
  highlightedTableId,
  onSelectTable,
  emptyTitle = "No Active Analysis",
  emptyDescription = "Upload a canteen photo or video to evaluate seat occupancy, reservations, and cleaning flags.",
}: SeatStatusPanelProps) {
  const [filter, setFilter] = useState<TableFilter>("all");

  const filteredTables = useMemo<EvaluatedTable[]>(() => {
    if (!room) return [];
    if (filter === "free") {
      return room.tables.filter((t) => t.free > 0);
    }
    if (filter === "cleaning") {
      return room.tables.filter((t) => t.needsCleaning);
    }
    return room.tables;
  }, [room, filter]);

  if (!room) {
    return (
      <aside className="floating-card status-panel" aria-label="Seat and Table Availability">
        <div className="panel-header">
          <div className="panel-header__title">
            <Users size={15} />
            <span>Seat &amp; Table Status</span>
          </div>
          <span className="pill-badge pill-badge--neutral tabular-mono">
            Idle
          </span>
        </div>
        <div className="status-empty-state">
          <div className="status-empty-icon">
            <UploadCloud size={22} />
          </div>
          <h3>{emptyTitle}</h3>
          <p>{emptyDescription}</p>
        </div>
      </aside>
    );
  }

  const { summary, classCounts } = room;

  if (room.tables.length === 0) {
    const counts = classCounts ?? { person: 0, belonging: 0, tableware: 0 };
    const totalDets = counts.person + counts.belonging + counts.tableware;
    return (
      <aside className="floating-card status-panel" aria-label="Seat and Table Availability">
        <div className="panel-header">
          <div className="panel-header__title">
            <Users size={15} />
            <span>Detected Objects</span>
          </div>
          <span className="pill-badge pill-badge--neutral tabular-mono">
            {totalDets} dets
          </span>
        </div>
        <div className="kpi-grid-4">
          <div className="kpi-card kpi-card--occupied">
            <span className="kpi-card__label">Person</span>
            <strong className="kpi-card__value tabular-mono">{counts.person}</strong>
          </div>
          <div className="kpi-card kpi-card--reserved">
            <span className="kpi-card__label">Belonging</span>
            <strong className="kpi-card__value tabular-mono">{counts.belonging}</strong>
          </div>
          <div className="kpi-card kpi-card--cleaning">
            <span className="kpi-card__label">Tableware</span>
            <strong className="kpi-card__value tabular-mono">{counts.tableware}</strong>
          </div>
          <div className="kpi-card kpi-card--free">
            <span className="kpi-card__label">Zone Mode</span>
            <strong className="kpi-card__value kpi-card__value--sm">Off</strong>
          </div>
        </div>
        <div className="det-only-note">
          Tidak ada poligon kursi/bangku aktif pada frame ini (mode{" "}
          <strong>Detection Only</strong> atau area lesehan tanpa kursi fisik).
          Semua objek <code>person</code>, <code>belonging</code>, dan{" "}
          <code>tableware</code> tetap terdeteksi. Anda juga dapat memilih{" "}
          <code>Auto-Detect Seats &amp; Tables</code> atau file zona terkalibrasi di
          sidebar kiri.
        </div>
      </aside>
    );
  }

  return (
    <aside className="floating-card status-panel" aria-label="Seat and Table Availability">
      <div className="panel-header">
        <div className="panel-header__title">
          <Users size={15} />
          <span>Seat &amp; Table Status</span>
        </div>
        <span className="pill-badge pill-badge--free tabular-mono">
          {summary.free}/{summary.totalCapacity} free
        </span>
      </div>

      {/* 4 Semantic KPI Cards */}
      <div className="kpi-grid-4">
        <div className="kpi-card kpi-card--free">
          <span className="kpi-card__label">Free</span>
          <strong className="kpi-card__value tabular-mono">{summary.free}</strong>
        </div>
        <div className="kpi-card kpi-card--occupied">
          <span className="kpi-card__label">Occupied</span>
          <strong className="kpi-card__value tabular-mono">
            {summary.occupied}
          </strong>
        </div>
        <div className="kpi-card kpi-card--reserved">
          <span className="kpi-card__label">Reserved</span>
          <strong className="kpi-card__value tabular-mono">
            {summary.reserved}
          </strong>
        </div>
        <div className="kpi-card kpi-card--cleaning">
          <span className="kpi-card__label">Needs Clean</span>
          <strong className="kpi-card__value tabular-mono">
            {summary.needsCleaningTables}
          </strong>
        </div>
      </div>

      {/* Rounded-Full Filter Pills */}
      <div className="status-filter-bar" role="group" aria-label="Filter tables">
        <button
          type="button"
          className={`pill-filter ${filter === "all" ? "pill-filter--active" : ""}`}
          onClick={() => setFilter("all")}
        >
          All ({room.tables.length})
        </button>
        <button
          type="button"
          className={`pill-filter ${filter === "free" ? "pill-filter--active" : ""}`}
          onClick={() => setFilter("free")}
        >
          Has Free ({room.tables.filter((t) => t.free > 0).length})
        </button>
        <button
          type="button"
          className={`pill-filter ${filter === "cleaning" ? "pill-filter--active" : ""}`}
          onClick={() => setFilter("cleaning")}
        >
          Cleaning ({summary.needsCleaningTables})
        </button>
      </div>

      {/* Table & Bench List */}
      <div className="table-list">
        {filteredTables.length === 0 ? (
          <div className="empty-inline">No tables match this filter.</div>
        ) : (
          filteredTables.map((table) => {
            const isSelected = highlightedTableId === table.id;
            return (
              <article
                key={table.id}
                className={`table-card ${isSelected ? "table-card--selected" : ""} ${
                  table.needsCleaning ? "table-card--cleaning" : ""
                }`}
                onClick={() => onSelectTable(isSelected ? null : table.id)}
              >
                <div className="table-card__head">
                  <div>
                    <div className="table-card__title-row">
                      <span className="table-card__id">{table.id}</span>
                      <span className="table-card__name">{table.label}</span>
                    </div>
                    <span className="table-card__kind">
                      {table.kind === "lesehan"
                        ? "Lesehan"
                        : table.kind === "chair"
                        ? "Chairs"
                        : "Shared Bench"}
                    </span>
                  </div>

                  <span
                    className={`pill-badge tabular-mono ${
                      table.free > 0 ? "pill-badge--free" : "pill-badge--occupied"
                    }`}
                  >
                    {table.free}/{table.capacity}
                  </span>
                </div>

                {table.needsCleaning ? (
                  <div className="cleaning-flag">
                    <Sparkles size={12} />
                    <span>
                      Needs Cleaning · {table.tablewareCount} tableware item
                      {table.tablewareCount > 1 ? "s" : ""}
                    </span>
                  </div>
                ) : null}

                <div className="bench-list">
                  {table.benches.map((bench) => (
                    <div key={bench.id} className="bench-row">
                      <div className="bench-row__meta">
                        <span className="bench-id tabular-mono">{bench.id}</span>
                        <span className="bench-counts tabular-mono">
                          {bench.free}F · {bench.occupied}O · {bench.reserved}R
                        </span>
                      </div>
                      <div
                        className="slot-bar"
                        aria-label={`Bench ${bench.id}: ${bench.free} free, ${bench.occupied} occupied, ${bench.reserved} reserved`}
                      >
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
            );
          })
        )}
      </div>
    </aside>
  );
}

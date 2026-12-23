import type { DisplaySyncMessage, EvaluatedRoom, ModelSpec } from "../types/canteen";

const CHANNEL_NAME = "ayd_canteen_display_v1";
const STORAGE_PREFIX = "ayd_display_snapshot_";

export function broadcastRoomSnapshot(
  room: EvaluatedRoom,
  activeModel: ModelSpec,
  backendMode: "demo" | "fastapi"
): void {
  const payload: DisplaySyncMessage = {
    type: "ROOM_STATE_UPDATE",
    roomId: room.id,
    room,
    activeModel,
    backendMode,
    sentAt: Date.now(),
  };

  try {
    window.localStorage.setItem(
      `${STORAGE_PREFIX}${room.id}`,
      JSON.stringify(payload)
    );
  } catch {
    // Ignore private browsing quota errors
  }

  if (typeof BroadcastChannel !== "undefined") {
    try {
      const ch = new BroadcastChannel(CHANNEL_NAME);
      ch.postMessage(payload);
      ch.close();
    } catch {
      // Ignore closed context
    }
  }
}

export function readStoredRoomSnapshot(
  roomId: string
): DisplaySyncMessage | null {
  try {
    const raw = window.localStorage.getItem(`${STORAGE_PREFIX}${roomId}`);
    if (!raw) return null;
    return JSON.parse(raw) as DisplaySyncMessage;
  } catch {
    return null;
  }
}

export function subscribeRoomDisplay(
  roomId: string,
  onMessage: (msg: DisplaySyncMessage) => void
): () => void {
  let channel: BroadcastChannel | null = null;

  if (typeof BroadcastChannel !== "undefined") {
    channel = new BroadcastChannel(CHANNEL_NAME);
    channel.onmessage = (ev: MessageEvent<DisplaySyncMessage>) => {
      if (ev.data?.type === "ROOM_STATE_UPDATE" && ev.data.roomId === roomId) {
        onMessage(ev.data);
      }
    };
  }

  const handleStorage = (ev: StorageEvent) => {
    if (ev.key === `${STORAGE_PREFIX}${roomId}` && ev.newValue) {
      try {
        const parsed = JSON.parse(ev.newValue) as DisplaySyncMessage;
        onMessage(parsed);
      } catch {
        // Ignore malformed snapshot
      }
    }
  };

  window.addEventListener("storage", handleStorage);

  return () => {
    window.removeEventListener("storage", handleStorage);
    channel?.close();
  };
}

import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { CommandCenterPage } from "./pages/CommandCenterPage";
import { DisplayKioskPage } from "./pages/DisplayKioskPage";
import "./styles.css";

/**
 * App-First routing:
 * - `/` renders the primary Monitoring / Upload / Connect Command Center directly.
 * - `/display/:roomId` renders the high-readability Multi-Monitor / Kiosk TV view.
 * - Legacy 3D full-canteen files remain preserved in `src/pages/` and `src/scene/`
 *   but are intentionally disconnected here so they are never loaded or bundled.
 */
export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<CommandCenterPage />} />
        <Route path="/display/:roomId" element={<DisplayKioskPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  );
}

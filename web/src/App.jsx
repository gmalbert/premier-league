import { useEffect, useState } from "react";
import { BrowserRouter, NavLink, Route, Routes } from "react-router-dom";
import { getManifest } from "./api.js";
import { Footer, useTheme } from "./components.jsx";
import Overview from "./pages/Overview.jsx";
import Predictions from "./pages/Predictions.jsx";
import Standings from "./pages/Standings.jsx";
import TeamDeepDive from "./pages/TeamDeepDive.jsx";
import Statistics from "./pages/Statistics.jsx";
import ModelLab from "./pages/ModelLab.jsx";
import RawData from "./pages/RawData.jsx";

const NAV = [
  { group: "", items: [{ to: "/", title: "Overview", icon: "🏠", end: true }] },
  {
    group: "Match Center",
    items: [
      { to: "/predictions", title: "Predictions", icon: "🎯" },
      { to: "/standings", title: "Standings", icon: "🏆" },
      { to: "/team-deep-dive", title: "Team Deep Dive", icon: "🔎" },
    ],
  },
  {
    group: "Analysis",
    items: [
      { to: "/statistics", title: "Statistics", icon: "📊" },
      { to: "/model-lab", title: "Model Lab", icon: "🧠" },
      { to: "/raw-data", title: "Raw Data", icon: "🗃️" },
    ],
  },
];

export default function App() {
  const [manifest, setManifest] = useState(null);
  useTheme(manifest?.league);

  useEffect(() => {
    getManifest().then(setManifest).catch(() => setManifest(null));
  }, []);

  return (
    <BrowserRouter>
      <div className="app-shell">
        <aside className="sidebar">
          <div className="sidebar-nav">
            {NAV.map((section) => (
              <div key={section.group} className="nav-section">
                {section.group ? <div className="nav-section-label">{section.group}</div> : null}
                {section.items.map((item) => (
                  <NavLink
                    key={item.to}
                    to={item.to}
                    end={item.end}
                    className={({ isActive }) => `nav-link${isActive ? " active" : ""}`}
                  >
                    <span>{item.icon}</span>
                    <span className="nav-text">{item.title}</span>
                  </NavLink>
                ))}
              </div>
            ))}
          </div>
          {manifest?.league?.sidebar_logo ? (
            <div className="sidebar-footer">
              <img src={manifest.league.sidebar_logo} alt="Pitch Oracle" />
            </div>
          ) : (
            <div className="sidebar-footer">
              <span className="sidebar-brand-text">⚽ Pitch Oracle</span>
            </div>
          )}
        </aside>
        <main className="main-content">
          <Routes>
            <Route path="/" element={<Overview manifest={manifest} />} />
            <Route path="/predictions" element={<Predictions manifest={manifest} />} />
            <Route path="/standings" element={<Standings manifest={manifest} />} />
            <Route path="/team-deep-dive" element={<TeamDeepDive manifest={manifest} />} />
            <Route path="/statistics" element={<Statistics manifest={manifest} />} />
            <Route path="/model-lab" element={<ModelLab manifest={manifest} />} />
            <Route path="/raw-data" element={<RawData manifest={manifest} />} />
            <Route path="*" element={<Overview manifest={manifest} />} />
          </Routes>
          <Footer />
        </main>
      </div>
    </BrowserRouter>
  );
}

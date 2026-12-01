import { useEffect, useState } from "react";

const pages = ["Overview", "Match Predictions", "Team Form", "Model Analysis", "Best Bets", "About"];

export default function App() {
  const [active, setActive] = useState(pages[0]);
  const [data, setData] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    fetch("/data/site.json", { cache: "no-cache" })
      .then((response) => {
        if (!response.ok) throw new Error("The latest prediction data is not available.");
        return response.json();
      })
      .then(setData)
      .catch((reason) => setError(reason.message));
  }, []);

  return <div className="layout">
    <aside className="sidebar">
      <a className="brand" href="#"><span className="brand-mark">PO</span><span><b>Pitch Oracle</b><small>PREMIER LEAGUE</small></span></a>
      <nav aria-label="Main navigation">{pages.map((page) =>
        <button key={page} className={active === page ? "nav-item active" : "nav-item"} onClick={() => setActive(page)}>{page}</button>)}</nav>
      <div className="sidebar-foot">Independent football analysis</div>
    </aside>
    <main>
      <header className="topbar"><span>Premier League</span><span className="update">{data?.updated_at ? `Data updated ${new Date(data.updated_at).toLocaleString()}` : "Daily data updates"}</span></header>
      <section className="content">
        <p className="eyebrow">2026 / 27 SEASON</p>
        <h1>{active}</h1>
        <p className="intro">Data driven match forecasts, team form and model insights for the Premier League.</p>
        {error ? <div className="notice" role="status">{error}</div> :
          !data ? <div className="notice" role="status">Loading the latest league data…</div> :
          <section className="panel"><h2>Upcoming matches</h2>
            {data.fixtures?.length ? <div className="table-wrap"><table><thead><tr><th>Match</th><th>Kick-off</th><th>Home win</th><th>Draw</th><th>Away win</th><th>Forecast</th></tr></thead>
              <tbody>{data.fixtures.map((fixture) => <tr key={fixture.id}><td>{fixture.home_team} <span className="versus">v</span> {fixture.away_team}</td><td>{fixture.kickoff}</td><td>{fixture.home_probability}</td><td>{fixture.draw_probability}</td><td>{fixture.away_probability}</td><td>{fixture.prediction}</td></tr>)}</tbody></table></div> :
              <p className="empty">The nightly data build has not published upcoming forecasts yet.</p>}
          </section>}
      </section>
    </main>
  </div>;
}
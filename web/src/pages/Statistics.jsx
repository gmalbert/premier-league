import { useEffect, useState } from "react";
import { getStatistics } from "../api.js";
import { Metrics, Table } from "../components.jsx";
import { integer, percent } from "../format.jsx";

export default function Statistics({ manifest }) {
  const [data, setData] = useState(null);

  useEffect(() => {
    getStatistics().then(setData).catch(() => setData(null));
  }, []);

  if (!data) return <div className="empty-state">Loading statistics…</div>;
  if (!data.available) {
    return (
      <div>
        <h1>Statistics</h1>
        <p className="page-caption">
          {manifest?.league?.display_name ?? "League"} · League, team, and referee analysis
        </p>
        <div className="empty-state">Statistics will appear when historical data is available.</div>
      </div>
    );
  }

  return (
    <div>
      <h1>Statistics</h1>
      <p className="page-caption">
        {manifest?.league?.display_name ?? "League"} · League, team, and referee analysis
      </p>

      <Metrics
        items={[
          { label: "Matches", value: data.metrics.matches },
          { label: "Avg goals", value: data.metrics.averageGoals },
          { label: "Home wins", value: percent(data.metrics.homeWinRate) },
        ]}
      />

      <h2>League summary</h2>
      <Table
        columns={[
          { key: "measure", label: "Measure" },
          { key: "value", label: "Value", align: "right" },
          { key: "share", label: "Share", format: (row) => (row.share == null ? "—" : percent(row.share)) },
        ]}
        rows={data.summary}
      />

      <h2>Most productive teams</h2>
      <Table
        columns={[
          { key: "team", label: "Team" },
          { key: "goals", label: "Goals scored", align: "right" },
        ]}
        rows={data.topScorers}
      />

      <h2>Referee analysis</h2>
      {data.refereeAnalysis ? (
        <>
          <p className="subsection-caption">
            Upcoming {manifest?.league?.display_name ?? "league"} matches with published referee
            assignments. Career totals are provided by the Bzzoiro feed.
          </p>
          <Table
            columns={[
              { key: "referee", label: "Referee" },
              { key: "matches", label: "Upcoming matches", align: "right" },
              { key: "careerGames", label: "Career games", format: (row) => integer(row.careerGames) },
              { key: "careerYellow", label: "Career yellows", format: (row) => integer(row.careerYellow) },
              { key: "careerRed", label: "Career reds", format: (row) => integer(row.careerRed) },
            ]}
            rows={data.refereeAnalysis.byReferee}
          />
          <h2>Upcoming fixtures with referees</h2>
          <Table
            columns={[
              { key: "date", label: "Match date", format: (row) => row.date ?? "—" },
              { key: "home", label: "Home team" },
              { key: "away", label: "Away team" },
              { key: "referee", label: "Referee" },
            ]}
            rows={data.refereeAnalysis.fixtures}
          />
        </>
      ) : (
        <p className="subsection-caption">
          Referee assignments will appear here once they are published (typically 1–3 days before kickoff).
        </p>
      )}
    </div>
  );
}

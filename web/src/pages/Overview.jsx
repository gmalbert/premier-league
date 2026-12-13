import { useEffect, useState } from "react";
import { getOverview } from "../api.js";
import { Metrics, Table } from "../components.jsx";
import { shortDate } from "../format.jsx";

export default function Overview({ manifest }) {
  const [data, setData] = useState(null);

  useEffect(() => {
    getOverview().then(setData).catch(() => setData(null));
  }, []);

  if (!data) return <div className="empty-state">Loading overview…</div>;

  const columns = [
    { key: "date", label: "Match date", format: (row) => shortDate(row.date) },
    { key: "kickoff", label: "Kickoff" },
    { key: "home", label: "Home team" },
    { key: "away", label: "Away team" },
    { key: "status", label: "Status" },
  ];

  return (
    <div>
      <div className="page-header">
        {manifest?.league?.logo ? <img className="page-logo" src={manifest.league.logo} alt="" /> : null}
        <h1>{manifest?.league?.display_name ?? "League"} — Overview</h1>
      </div>
      <p className="page-caption">
        {manifest?.league?.display_name ?? "League"} · Fixtures, dataset coverage, and refresh status
      </p>

      <Metrics
        items={[
          { label: "Upcoming fixtures", value: data.metrics.upcoming },
          { label: "Historical matches", value: data.metrics.historical },
          { label: "Data refreshed", value: data.metrics.refreshed },
        ]}
      />

      <h2>Upcoming fixtures</h2>
      {data.fixtures.length ? (
        <Table columns={columns} rows={data.fixtures} empty="No upcoming fixtures are available yet." />
      ) : (
        <div className="empty-state">No upcoming fixtures are available yet.</div>
      )}
    </div>
  );
}

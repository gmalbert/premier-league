import { useEffect, useState } from "react";
import { getOverview } from "../api.js";
import { Metrics, PageHeader, Table } from "../components.jsx";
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
      <PageHeader manifest={manifest} title="Overview" />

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

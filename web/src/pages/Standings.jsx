import { useEffect, useState } from "react";
import { getStandings } from "../api.js";
import { Table } from "../components.jsx";

export default function Standings({ manifest }) {
  const [data, setData] = useState(null);

  useEffect(() => {
    getStandings().then(setData).catch(() => setData(null));
  }, []);

  if (!data) return <div className="empty-state">Loading standings…</div>;

  const columns = [
    { key: "pos", label: "Pos", width: "60px" },
    { key: "team", label: "Team" },
    { key: "played", label: "Played", align: "right" },
    { key: "wins", label: "W", align: "right" },
    { key: "draws", label: "D", align: "right" },
    { key: "losses", label: "L", align: "right" },
    { key: "gf", label: "GF", align: "right" },
    { key: "ga", label: "GA", align: "right" },
    { key: "gd", label: "GD", align: "right" },
    { key: "points", label: "Points", align: "right" },
  ];

  return (
    <div>
      <h1>Standings</h1>
      <p className="page-caption">
        {manifest?.league?.display_name ?? "League"} · Current league table
      </p>
      <Table
        columns={columns}
        rows={data.table}
        rowClass={(row) => (row.pos <= 4 ? "picked" : row.pos >= data.table.length - 3 ? "risk-critical" : undefined)}
        empty="Standings will appear when match-result data is available."
      />
    </div>
  );
}

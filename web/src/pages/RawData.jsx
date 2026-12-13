import { useEffect, useState } from "react";
import { getRawData } from "../api.js";
import { Table } from "../components.jsx";
import { timestamp } from "../format.jsx";

export default function RawData({ manifest }) {
  const [data, setData] = useState(null);

  useEffect(() => {
    getRawData().then(setData).catch(() => setData(null));
  }, []);

  if (!data) return <div className="empty-state">Loading data inventory…</div>;

  return (
    <div>
      <h1>Raw Data</h1>
      <p className="page-caption">
        {manifest?.league?.display_name ?? "League"} · Source files and cache inspection
      </p>
      <Table
        columns={[
          { key: "name", label: "File" },
          { key: "updated", label: "Updated", format: (row) => timestamp(row.updated) },
        ]}
        rows={data.files}
        empty="The data directory is not available yet."
      />
    </div>
  );
}

import { useEffect, useState } from "react";
import { getRawData } from "../api.js";
import { PageHeader, Table } from "../components.jsx";
import { timestamp } from "../format.jsx";

export default function RawData({ manifest }) {
  const [data, setData] = useState(null);

  useEffect(() => {
    getRawData().then(setData).catch(() => setData(null));
  }, []);

  if (!data) return <div className="empty-state">Loading data inventory…</div>;

  return (
    <div>
      <PageHeader manifest={manifest} title="Raw Data" />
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

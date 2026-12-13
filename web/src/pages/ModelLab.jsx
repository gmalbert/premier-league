import { useEffect, useState } from "react";
import { getModelLab } from "../api.js";
import { Metrics, Table } from "../components.jsx";
import { number, percent, shortDate } from "../format.jsx";

export default function ModelLab({ manifest }) {
  const [data, setData] = useState(null);

  useEffect(() => {
    getModelLab().then(setData).catch(() => setData(null));
  }, []);

  if (!data) return <div className="empty-state">Loading model lab…</div>;

  const body = (
    <>
      {data.available ? (
        <>
          <Metrics
            items={[
              { label: "Outcome accuracy", value: percent(data.latest.outcomeAccuracy) },
              { label: "Home-goal MAE", value: number(data.latest.homeMae) },
              { label: "Away-goal MAE", value: number(data.latest.awayMae) },
            ]}
          />
          <h2>Evaluation history</h2>
          <Table
            columns={[
              { key: "date", label: "Evaluation date", format: (row) => shortDate(row.date) },
              { key: "homeMae", label: "Home-goal MAE", format: (row) => number(row.homeMae, 3), align: "right" },
              { key: "awayMae", label: "Away-goal MAE", format: (row) => number(row.awayMae, 3), align: "right" },
              { key: "homeRmse", label: "Home-goal RMSE", format: (row) => number(row.homeRmse, 3), align: "right" },
              { key: "awayRmse", label: "Away-goal RMSE", format: (row) => number(row.awayRmse, 3), align: "right" },
              { key: "outcomeAccuracy", label: "Outcome accuracy", format: (row) => percent(row.outcomeAccuracy), align: "right" },
            ]}
            rows={data.history}
          />
        </>
      ) : (
        <div className="empty-state">
          Model evaluation history is not available in this deployment.
        </div>
      )}
      <p className="subsection-caption">
        Metrics shown here are from the persisted evaluation history used by the deployment.
      </p>
    </>
  );

  return (
    <div>
      <h1>Model Lab</h1>
      <p className="page-caption">
        {manifest?.league?.display_name ?? "League"} · Performance and feature inspection
      </p>
      {body}
    </div>
  );
}

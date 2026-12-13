import { useEffect, useMemo, useState } from "react";
import { getTeam, getTeamCatalog } from "../api.js";
import { Expander, Metrics, Select, Table } from "../components.jsx";
import { integer, number, shortDate, signed } from "../format.jsx";

const FORMATTERS = {
  "Match date": shortDate,
  "Venue form points (L5)": integer,
  "Rest days": integer,
  "Shots": integer,
  "Shots on target": integer,
  "Corners": integer,
  "Fouls": integer,
  "Yellow cards": integer,
  "Red cards": integer,
  "Rolling xG (L5)": (value) => number(value),
  "Rolling goal difference (L5)": (value) => signed(value),
};

export default function TeamDeepDive({ manifest }) {
  const [catalog, setCatalog] = useState(null);
  const [team, setTeam] = useState("");
  const [payload, setPayload] = useState(null);
  const [view, setView] = useState("Results");

  useEffect(() => {
    getTeamCatalog().then(setCatalog).catch(() => setCatalog(null));
  }, []);

  useEffect(() => {
    if (!team || !catalog) return;
    const entry = catalog.teams.find((candidate) => candidate.team === team);
    if (!entry) return;
    setPayload(null);
    getTeam(entry.slug).then(setPayload).catch(() => setPayload(null));
  }, [team, catalog]);

  const columns = useMemo(() => {
    if (!payload) return [];
    return (payload.views[view] ?? []).map((field) => ({
      key: field,
      label: field,
      format: (row) => {
        const value = row[field];
        const formatter = FORMATTERS[field];
        return formatter ? formatter(value) : (value ?? "—");
      },
    }));
  }, [payload, view]);

  if (!catalog) return <div className="empty-state">Loading teams…</div>;

  return (
    <div>
      <h1>Team Deep Dive</h1>
      <p className="page-caption">
        {manifest?.league?.display_name ?? "League"} · Form, scoring, and historical performance
      </p>

      <Select
        label="Select a team"
        value={team}
        onChange={setTeam}
        options={[
          { value: "", label: "— select a team —" },
          ...catalog.teams.map((entry) => ({ value: entry.team, label: entry.team })),
        ]}
      />

      {!team ? (
        <div className="empty-state">Pick a team to explore its matches and form.</div>
      ) : !payload ? (
        <div className="empty-state">Loading team profile…</div>
      ) : (
        <>
          <Metrics
            items={[
              { label: "Matches", value: payload.metrics.matches },
              { label: "Goals for", value: payload.metrics.goalsFor },
              { label: "Goals against", value: payload.metrics.goalsAgainst },
            ]}
          />

          <h2>Recent matches</h2>
          <p className="subsection-caption">
            The default views exclude bookmaker fields, model internals, duplicate indicators, and training targets.
          </p>

          <div className="radio-row" style={{ marginBottom: "0.75rem" }}>
            {Object.keys(payload.views).map((option) => (
              <label key={option} className={option === view ? "selected" : undefined}>
                <input
                  type="radio"
                  name="table-view"
                  checked={option === view}
                  onChange={() => setView(option)}
                />
                {option}
              </label>
            ))}
          </div>

          <Table columns={columns} rows={payload.log} empty="No matches recorded for this team." />

          <Expander title="Data dictionary">
            <p className="subsection-caption">
              L5 means the five prior matches; rolling fields exclude the match shown to avoid look-ahead leakage.
            </p>
            <Table
              columns={[
                { key: "field", label: "Field" },
                { key: "definition", label: "Definition" },
                { key: "source", label: "Source field" },
                { key: "view", label: "View" },
              ]}
              rows={catalog.dictionary.filter((row) => row.view === "All" || row.view === view)}
            />
          </Expander>
        </>
      )}
    </div>
  );
}

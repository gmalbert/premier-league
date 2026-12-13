import { useEffect, useMemo, useState } from "react";
import { getPredictions, riskBandFor } from "../api.js";
import { DownloadCsv, Expander, Metrics, RadioFilter, Select, Table } from "../components.jsx";
import { commentaryLines, integer, number, percent } from "../format.jsx";

const RISK_OPTIONS = ["All matches", "Low risk", "Moderate risk", "High risk", "Critical risk"];

function riskFilter(score, selection, bands) {
  if (selection === "All matches" || score == null) return true;
  if (selection === "Low risk") return score <= bands.low;
  if (selection === "Moderate risk") return score > bands.low && score <= bands.moderate;
  if (selection === "High risk") return score > bands.moderate && score <= bands.high;
  return score > bands.high;
}

export default function Predictions({ manifest }) {
  const [data, setData] = useState(null);
  const [team, setTeam] = useState("All teams");
  const [risk, setRisk] = useState("All matches");

  useEffect(() => {
    getPredictions().then(setData).catch(() => setData(null));
  }, []);

  const filtered = useMemo(() => {
    if (!data) return [];
    return data.matches.filter((match) => {
      const teamOk =
        team === "All teams" || match.home === team || match.away === team;
      const riskOk = riskFilter(match.riskScore, risk, data.riskBands);
      return teamOk && riskOk;
    });
  }, [data, team, risk]);

  if (!data) return <div className="empty-state">Loading predictions…</div>;
  if (!data.matches.length) {
    return (
      <div>
        <h1>Predictions</h1>
        <p className="page-caption">
          {manifest?.league?.display_name ?? "League"} · Upcoming matches, probabilities, and risk
        </p>
        <div className="empty-state">No upcoming prediction cache is available yet.</div>
      </div>
    );
  }

  const bands = data.riskBands;
  const riskScores = filtered.map((match) => match.riskScore);
  const lowRisk = riskScores.filter((score) => score != null && score <= bands.low).length;
  const highConfidence = filtered.filter((match) => match.confidence != null && match.confidence >= 0.60).length;
  const actionable = filtered.filter(
    (match) => /Strong|Consider/.test(match.recommendation ?? "")
  ).length;

  const columns = [
    { key: "date", label: "Match date", format: (row) => row.date ?? "—", width: "110px" },
    { key: "kickoff", label: "Kickoff", width: "80px" },
    { key: "home", label: "Home team" },
    { key: "probabilities.home", label: "Home win", format: (row) => (
        <span className={row.picked === "home" ? "picked" : undefined}>
          {row.picked === "home" ? "▲ " : ""}{percent(row.probabilities.home)}
        </span>
      ) },
    { key: "probabilities.draw", label: "Draw", format: (row) => percent(row.probabilities.draw) },
    { key: "probabilities.away", label: "Away win", format: (row) => (
        <span className={row.picked === "away" ? "picked" : undefined}>
          {row.picked === "away" ? "▲ " : ""}{percent(row.probabilities.away)}
        </span>
      ) },
    { key: "home", label: "Away team", format: (row) => row.away },
    { key: "confidence", label: "Confidence", format: (row) => percent(row.confidence), width: "90px" },
    { key: "riskScore", label: "Risk score", format: (row) => number(row.riskScore, 1), width: "90px" },
    { key: "riskCategory", label: "Risk level", format: (row) => row.riskCategory ?? "—", width: "100px" },
    { key: "modelLean", label: "Model lean", format: (row) => row.modelLean ?? row.modelPick ?? "—" },
    { key: "leanProbability", label: "Lean probability", format: (row) => percent(row.leanProbability) },
    { key: "recommendation", label: "Recommendation", format: (row) => row.recommendation ?? "—" },
    { key: "betRecommendation", label: "Bet recommendation", format: (row) => row.betRecommendation ?? "—" },
    { key: "betReason", label: "Bet rationale", format: (row) => row.betReason ?? "—" },
    { key: "expectedTotal", label: "Expected total goals", format: (row) => number(row.goalOutlook.expectedTotal), width: "130px" },
    { key: "over25", label: "Over 2.5", format: (row) => percent(row.goalOutlook.over25) },
    { key: "under25", label: "Under 2.5", format: (row) => percent(row.goalOutlook.under25) },
    { key: "btts", label: "BTTS", format: (row) => percent(row.goalOutlook.btts) },
    { key: "status", label: "Status", format: (row) => row.status ?? "—" },
  ];

  return (
    <div>
      <h1>Predictions</h1>
      <p className="page-caption">
        {manifest?.league?.display_name ?? "League"} · Upcoming matches, probabilities, and risk
      </p>

      <Select
        label="Team"
        value={team}
        onChange={setTeam}
        options={[
          { value: "All teams", label: "All teams" },
          ...data.teams.map((name) => ({ value: name, label: name })),
        ]}
      />
      <RadioFilter
        label="Risk level"
        options={RISK_OPTIONS}
        value={risk}
        onChange={setRisk}
        help="Risk measures how close the three predicted outcomes are; it is not a measure of betting value."
      />

      <Metrics
        items={[
          { label: "Matches shown", value: filtered.length },
          { label: "Low risk", value: lowRisk },
          { label: "High confidence", value: highConfidence },
          { label: "Actionable leans", value: actionable },
        ]}
      />

      <Expander title="Risk scoring methodology">
        <p className="subsection-caption">{data.methodology}</p>
      </Expander>

      <p className="subsection-caption">
        ▲ = highest-probability team. Green = more decisive; yellow/orange/red = progressively more ambiguous.
      </p>

      <Table
        columns={columns}
        rows={filtered}
        rowClass={(row) => (row.riskScore != null ? `risk-${riskBandFor(row.riskScore, bands)}` : undefined)}
        empty="No matches match the selected filters."
      />

      <DownloadCsv
        label="Download predictions as CSV"
        filename={`${manifest?.league?.key ?? "league"}_predictions_${new Date().toISOString().slice(0, 10)}.csv`}
        columns={columns.slice(0, 12)}
        rows={filtered}
      />

      <h2>Match breakdown</h2>
      <p className="subsection-caption">
        Open a fixture for its probabilities, model assessment, goal outlook, and forecast.
      </p>
      {filtered.map((match, index) => (
        <div key={index} className="match-breakdown">
          <div className="fixture">
            ⚽ {match.home} vs {match.away} — {match.date ?? ""} {match.kickoff ?? ""}
          </div>
          <Metrics
            items={[
              { label: "Home win", value: percent(match.probabilities.home) },
              { label: "Draw", value: percent(match.probabilities.draw) },
              { label: "Away win", value: percent(match.probabilities.away) },
            ]}
          />
          {match.referee?.name && match.referee.name !== "Not yet assigned" ? (
            <div className="referee-caption">Referee: {match.referee.name}</div>
          ) : null}
          <div className="commentary">
            {commentaryLines(match.commentary).map((line, lineIndex) => (
              <div key={lineIndex} className={`commentary-line${line.bullet ? " bullet" : ""}`}>
                {line.spans.map((span, spanIndex) => (
                  <span key={spanIndex} className={span.bold ? "bold" : undefined}>{span.text}</span>
                ))}
              </div>
            ))}
          </div>
        </div>
      ))}
    </div>
  );
}

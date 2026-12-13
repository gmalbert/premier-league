import { useEffect } from "react";

/** Page header with the league logo, matching the overview page. */
export function PageHeader({ manifest, title }) {
  const league = manifest?.league;
  return (
    <div className="page-header">
      {league?.logo ? <img className="page-logo" src={league.logo} alt="" /> : null}
      <div>
        <h1>{title}</h1>
        <p className="page-caption">
          {league?.display_name ?? "League"}
          {" · "}
          {title === "Overview" ? "Fixtures, dataset coverage, and refresh status"
            : title === "Predictions" ? "Upcoming matches, probabilities, and risk"
            : title === "Standings" ? "Current league table"
            : title === "Team Deep Dive" ? "Form, scoring, and historical performance"
            : title === "Statistics" ? "League, team, and referee analysis"
            : title === "Model Lab" ? "Performance and feature inspection"
            : title === "Raw Data" ? "Source files and cache inspection"
            : ""}
        </p>
      </div>
    </div>
  );
}

/** League metrics row. */
export function Metrics({ items }) {
  return (
    <div className="metrics">
      {items.map((item) => (
        <div key={item.label} className="metric">
          <div className="metric-label">{item.label}</div>
          <div className="metric-value">{item.value ?? "—"}</div>
          {item.help ? <div className="metric-help">{item.help}</div> : null}
        </div>
      ))}
    </div>
  );
}

/**
 * Generic data table.
 * columns: { key, label, format?, align?, width? }
 */
export function Table({ columns, rows, rowClass, empty }) {
  if (!rows.length) {
    return <div className="empty-state">{empty ?? "Nothing to display."}</div>;
  }
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            {columns.map((column) => (
              <th key={column.key} style={column.width ? { width: column.width } : undefined}>
                {column.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={index} className={rowClass ? rowClass(row) : undefined}>
              {columns.map((column) => (
                <td key={column.key} style={column.align ? { textAlign: column.align } : undefined}>
                  {column.format ? column.format(row) : (row[column.key] ?? "—")}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Collapsible section matching the Streamlit expanders. */
export function Expander({ title, icon, children, defaultOpen = false }) {
  return (
    <details className="expander" open={defaultOpen}>
      <summary>{icon ? <span className="expander-icon">{icon}</span> : null}{title}</summary>
      <div className="expander-body">{children}</div>
    </details>
  );
}

/** Horizontal radio filter. */
export function RadioFilter({ label, options, value, onChange, help }) {
  return (
    <div className="control">
      <span className="control-label">{label}</span>
      <div className="radio-row" role="radiogroup" aria-label={label}>
        {options.map((option) => (
          <label key={option} className={option === value ? "selected" : undefined}>
            <input
              type="radio"
              name={label}
              checked={option === value}
              onChange={() => onChange(option)}
            />
            {option}
          </label>
        ))}
      </div>
      {help ? <div className="control-help">{help}</div> : null}
    </div>
  );
}

/** Select dropdown. */
export function Select({ label, options, value, onChange }) {
  return (
    <div className="control">
      <span className="control-label">{label}</span>
      <select value={value} onChange={(event) => onChange(event.target.value)}>
        {options.map((option) => (
          <option key={option.value} value={option.value}>{option.label}</option>
        ))}
      </select>
    </div>
  );
}

/** Client-side CSV download. */
export function DownloadCsv({ label, filename, columns, rows }) {
  const download = () => {
    const header = columns.map((column) => column.label).join(",");
    const body = rows.map((row) =>
      columns.map((column) => {
        const value = column.format ? column.format(row) : row[column.key];
        const text = value == null ? "" : String(value);
        return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
      }).join(",")
    ).join("\n");
    const blob = new Blob([`${header}\n${body}\n`], { type: "text/csv;charset=utf-8" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = filename;
    link.click();
    URL.revokeObjectURL(link.href);
  };
  return (
    <button className="download" onClick={download}>⬇ {label}</button>
  );
}

/** Betting Oracle footer shared by every Pitch Oracle deployment. */
export function Footer() {
  return (
    <div className="footer">
      <p>Powered by <a href="https://www.betting-oracle.com" target="_blank" rel="noreferrer">Betting Oracle</a></p>
      <p className="footer-muted">Sports Prediction Analytics</p>
      <a href="https://www.betting-oracle.com" target="_blank" rel="noreferrer">
        <img
          src="https://raw.githubusercontent.com/gmalbert/betting-oracle/main/data_files/logo.png"
          alt="Betting Oracle"
          height={60}
        />
      </a>
    </div>
  );
}

/** Apply the league theme from the manifest as CSS variables. */
export function useTheme(league) {
  useEffect(() => {
    if (!league?.theme) return;
    const root = document.documentElement;
    for (const [key, value] of Object.entries(league.theme)) {
      root.style.setProperty(`--${key.replace(/_/g, "-")}`, value);
    }
    if (league.display_name) {
      document.title = `Pitch Oracle · ${league.display_name}`;
    }
  }, [league]);
}

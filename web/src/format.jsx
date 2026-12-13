/** Presentation helpers mirroring the shared core's display formatting. */

export function percent(value, digits = 1) {
  return value == null ? "—" : `${(value * 100).toFixed(digits)}%`;
}

export function number(value, digits = 2) {
  return value == null ? "—" : Number(value).toFixed(digits);
}

export function integer(value) {
  return value == null ? "—" : String(Math.round(value));
}

export function signed(value, digits = 2) {
  return value == null ? "—" : `${value >= 0 ? "+" : ""}${Number(value).toFixed(digits)}`;
}

export function shortDate(value) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" });
}

export function timestamp(value) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toLocaleString("en-US", {
    month: "short", day: "numeric", year: "numeric", hour: "2-digit", minute: "2-digit",
  });
}

/** Render the exporter's markdown-lite commentary (**bold** + "- " bullets). */
export function commentaryLines(markdown) {
  if (!markdown) return [];
  return markdown.split("\n").map((line) => {
    const bullet = line.startsWith("- ");
    const text = bullet ? line.slice(2) : line;
    const parts = text.split(/\*\*(.+?)\*\*/g);
    return {
      bullet,
      spans: parts.map((part, index) => ({ text: part, bold: index % 2 === 1 }))
        .filter((span) => span.text.length > 0),
    };
  });
}

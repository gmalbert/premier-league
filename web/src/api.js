/** Static data access layer: one fetch per bundle, client-side filtering. */

const cache = new Map();

async function fetchJson(name) {
  if (!cache.has(name)) {
    const promise = fetch(`/data/${name}`).then((response) => {
      if (!response.ok) throw new Error(`GET /data/${name} → ${response.status}`);
      return response.json();
    });
    promise.catch(() => cache.delete(name));
    cache.set(name, promise);
  }
  return cache.get(name);
}

export const getManifest = () => fetchJson("manifest.json");
export const getOverview = () => fetchJson("overview.json");
export const getPredictions = () => fetchJson("predictions.json");
export const getStandings = () => fetchJson("standings.json");
export const getStatistics = () => fetchJson("statistics.json");
export const getModelLab = () => fetchJson("model-lab.json");
export const getRawData = () => fetchJson("raw-data.json");
export const getTeamCatalog = () => fetchJson("teams.json");
export const getTeam = (slug) => fetchJson(`teams/${slug}.json`);

/** Risk bands are shipped with the predictions payload. */
export function riskBandFor(score, bands) {
  if (score == null) return null;
  if (score <= bands.low) return "low";
  if (score <= bands.moderate) return "moderate";
  if (score <= bands.high) return "high";
  return "critical";
}

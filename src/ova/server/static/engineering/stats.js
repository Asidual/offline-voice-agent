// Percentiles for the live page's session summary, computed as `ova report` does.
"use strict";

(function (root) {
  // numpy's default (linear): rank = (n - 1) * p / 100, interpolated between the two
  // neighbouring sorted values.
  function percentile(values, p) {
    const xs = values.filter((v) => typeof v === "number" && Number.isFinite(v)).sort((a, b) => a - b);
    if (xs.length === 0) return null;
    const rank = ((xs.length - 1) * p) / 100;
    const lo = Math.floor(rank);
    const hi = Math.ceil(rank);
    return xs[lo] + (xs[hi] - xs[lo]) * (rank - lo);
  }

  const api = { percentile };
  if (typeof module !== "undefined" && module.exports) module.exports = api; // tests (node)
  root.OvaStats = api;
})(typeof window !== "undefined" ? window : globalThis);

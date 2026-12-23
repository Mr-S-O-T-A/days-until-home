// Scores the wait-time model (exported scikit-learn gradient boosting trees) with no server.
export function waitProba(model, x) {           // x: array in model.cols order, null/NaN = missing
  const raw = model.baseline.slice();
  for (const iter of model.trees) {
    iter.forEach((t, k) => {
      let i = 0;
      while (!t.is_leaf[i]) {
        const v = x[t.feature_idx[i]];
        const left = (v === null || Number.isNaN(v)) ? t.missing_go_to_left[i] : v <= t.num_threshold[i];
        i = left ? t.left[i] : t.right[i];
      }
      raw[k] += t.value[i];
    });
  }
  const mx = Math.max(...raw), e = raw.map(r => Math.exp(r - mx)), s = e.reduce((a, b) => a + b, 0);
  return e.map(v => v / s);
}
// Adoption-speed classes -> days in care. Class 4 = "not adopted after 100 days"; 150 is an assumption (see notebook).
export const CLASS_DAYS = [0, 4, 19, 60, 150];
export const expectedDays = p => p.reduce((a, pk, k) => a + pk * CLASS_DAYS[k], 0);

// Browser port of dsm_project.product.advisor.UpgradeAdvisor.advise (no comparables).
// Mirrors the Python arithmetic order so results match to the dollar.
function predictModel(model, row) {
  let score = model.init;
  for (const tree of model.trees) {
    let node = tree[0];
    while (node.length === 4) node = tree[row[node[0]] <= node[1] ? node[2] : node[3]];
    score += model.rate * node[0];
  }
  return score;
}

function buildRow(M, house, neighborhood) {
  const name = M.neighborhoods.includes(neighborhood) ? neighborhood : "Other";
  const values = M.structure.map(c => Number(house[c]));
  if (values.some(v => !Number.isFinite(v))) throw new Error("Every house attribute must be a number.");
  const indicators = M.features.slice(M.structure.length).map(c => (c === "nbhd_" + name.toLowerCase() ? 1 : 0));
  return values.concat(indicators);
}

function applyUpgrade(M, house, key) {
  const h = Object.assign({}, house);
  if (key.startsWith("quality:")) {
    const [, column, level] = key.split(":");
    if (house[column] <= 0 && column === "bsmt_qual") throw new Error("This house has no basement to upgrade.");
    h[column] = Math.max(house[column], Number(level));
  } else if (key === "add_full_bath") h.full_bath = house.full_bath + 1;
  else if (key === "add_half_bath") h.half_bath = house.half_bath + 1;
  else if (key === "central_air") h.central_air = 1;
  else if (key === "add_fireplace") { h.fireplaces = house.fireplaces + 1; h.fireplace_qu = Math.max(house.fireplace_qu, 3); }
  else if (key === "add_garage_bay") { h.garage_cars = house.garage_cars + 1; h.garage_area = house.garage_area + M.area_per_car; }
  else if (key === "add_deck") h.wood_deck_sf = house.wood_deck_sf + 200;
  else throw new Error("Unknown upgrade " + key);
  return h;
}

function percentile(values, p) {
  const a = values.slice().sort((x, y) => x - y);
  const h = (a.length - 1) * p / 100, lo = Math.floor(h), hi = Math.min(lo + 1, a.length - 1);
  return a[lo] + (h - lo) * (a[hi] - a[lo]);
}

function outOfRange(M, house) {
  return M.structure.filter(c => !(M.ranges[c][0] <= house[c] && house[c] <= M.ranges[c][1]));
}

function advise(M, house, neighborhood, key) {
  const upgraded = applyUpgrade(M, house, key);
  const before = buildRow(M, house, neighborhood), after = buildRow(M, upgraded, neighborhood);
  const bLog = predictModel(M.main, before), aLog = predictModel(M.main, after);
  const diffs = M.bootstrap.map(m => Math.exp(predictModel(m, after)) - Math.exp(predictModel(m, before)));
  const tail = 100 * (1 - M.level) / 2, [ql, qh] = M.quantiles;
  const value = v => ({ estimate: Math.round(Math.exp(v)), low: Math.round(Math.exp(v + ql)), high: Math.round(Math.exp(v + qh)) });
  const changes = {};
  M.structure.forEach(c => { if (upgraded[c] !== house[c]) changes[c] = { from: house[c], to: upgraded[c] }; });
  const flags = new Set(outOfRange(M, house).concat(outOfRange(M, upgraded)));
  return {
    before: value(bLog), after: value(aLog),
    difference: { estimate: Math.round(Math.exp(aLog) - Math.exp(bLog)), low: Math.round(percentile(diffs, tail)), high: Math.round(percentile(diffs, 100 - tail)) },
    changes, no_change: Object.keys(changes).length === 0, out_of_range: Array.from(flags).sort(),
  };
}

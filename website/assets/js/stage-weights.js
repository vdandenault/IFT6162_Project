import { dateLabel, monthLabel } from "./peak-chart-data.js";

const fields = ["ontario_applied_m3_s", "ontario_end_m", "pointe_claire_m"];
const defaults = [2, 2, 2, 2];

/** Convert four dropdown positions into the exported Cartesian-product row. */
export function traceIndex(indices, axes) {
  return indices.reduce((index, value, i) => index * axes[i].length + value, 0);
}

/** Score the twelve flood-spring steps with the visitor's four stage weights. */
export function springCost(trace, weights) {
  return trace.stage_terms.reduce((cost, value, i) => cost + value * weights[i], 0);
}

/** Express each Pointe-Claire level relative to the target for that run and date. */
export function pointeClaireMargin(trace) {
  return trace.pointe_claire_m.map((level, i) =>
    Number((level - trace.downstream_target_m[i]).toFixed(2))
  );
}

/** Plot verified flood replays for one independently adjustable stage-cost weight per term. */
export function startWeightExplorer(Chart, theme) {
  const section = document.querySelector("#stage-weights");
  if (!section) return;
  const form = section.querySelector("form");
  const controls = [...form.querySelectorAll("[data-weight]")];
  const status = section.querySelector("[data-weight-status]");
  const results = section.querySelector("[data-weight-results]");
  const retry = section.querySelector("[data-weight-retry]");
  const table = results.querySelector("tbody");
  const charts = new Map();
  const years = new Map();
  const names = ["Selected weights", "Study weights", "Plan 2014 baseline"];
  const colors = [theme("focus"), theme("water"), theme("baseline")];
  const dashes = [[], [7, 4], [10, 4, 2, 4]];
  const figureNodes = [...results.querySelectorAll("figure")];
  let positions = defaults.slice();
  let activeYear;
  let data;

  /** Redraw from the selected closed-loop trace and score all three paths with the same weights. */
  function draw() {
    if (!data) return;
    const arm = data.policies[form.elements.policy.value];
    const selected = data.traces[arm[traceIndex(positions, data.weights)]];
    const study = data.traces[arm[traceIndex(defaults, data.weights)]];
    const paths = [selected, study, data.baseline];
    const weights = positions.map((position, i) => data.weights[i][position]);
    const periods = data.quarter_months.map(dateLabel);
    const changed = selected[fields[0]].filter((q, t) => Math.abs(q - study[fields[0]][t]) > 0.01).length;
    status.textContent = "Releases differ from the study weights in " + changed + " of " + periods.length + " spring quarter-months. " +
      "Under these weights, April–June costs are " + paths.map((path, i) => springCost(path, weights).toFixed(3) + " (" + names[i] + ")").join(" · ") + ".";
    results.hidden = false;
    for (const figure of figureNodes) {
      const field = figure.dataset.series;
      const relativeToTarget = field === "pointe_claire_m";
      const datasets = paths.map((path, i) => ({
        label: names[i], data: relativeToTarget ? pointeClaireMargin(path) : path[field],
        borderColor: colors[i], borderDash: dashes[i],
        borderWidth: i === 0 ? 2.5 : 2, pointRadius: 0, pointHitRadius: 7,
        stepped: field === fields[0] ? "middle" : false, order: i + 1
      }));
      if (field !== fields[0]) {
        datasets.push({
          label: relativeToTarget ? "At target" : "Lake Ontario flood threshold",
          data: Array(periods.length).fill(relativeToTarget ? 0 : data.lake_limit),
          borderColor: theme("limit"), borderWidth: 1.25, borderDash: [2, 3], pointRadius: 0, stepped: true, order: 4
        });
      }
      let chart = charts.get(field);
      if (chart) {
        chart.data.datasets = datasets;
        chart.update("none");
      } else {
        chart = new Chart(figure.querySelector("canvas"), {
          type: "line", data: { labels: periods, datasets },
          options: {
            responsive: true, interaction: { mode: "index", intersect: false },
            scales: { x: { ticks: { autoSkip: false, maxRotation: 0,
              callback: i => (data.quarter_months[i] - 1) % 4 === 0 ? monthLabel(data.quarter_months[i]).slice(0, 3) : "" } } },
            plugins: { title: { display: false }, legend: { display: false }, datalabels: { display: false } }
          }
        });
        charts.set(field, chart);
      }
    }
    const rows = document.createDocumentFragment();
    for (const [i, period] of periods.entries()) {
      paths.forEach((path, j) => {
        const row = document.createElement("tr");
        const values = [period, names[j], path[fields[0]][i].toFixed(0), path[fields[1]][i].toFixed(3),
          path[fields[2]][i].toFixed(2), path.downstream_target_m[i].toFixed(2)];
        values.forEach((value, index) => {
          const cell = document.createElement(index === 0 ? "th" : "td");
          if (index === 0) cell.scope = "row";
          cell.textContent = value;
          row.append(cell);
        });
        rows.append(row);
      });
    }
    table.replaceChildren(rows);
  }

  /** Load only the requested year and ignore an older fetch after a rapid switch. */
  async function loadYear(year) {
    if (activeYear === year) return;
    activeYear = year;
    data = null;
    results.hidden = true;
    retry.hidden = true;
    form.querySelector("fieldset").disabled = true;
    status.textContent = "Loading the " + year + " replays…";
    if (!years.has(year)) {
      years.set(year, fetch(section.getAttribute("data-year-" + year)).then(response => {
        if (!response.ok) throw new Error("Could not load the weight replays.");
        return response.json();
      }));
    }
    try {
      const loaded = await years.get(year);
      if (activeYear !== year) return;
      data = loaded;
      controls.forEach((select, i) => {
        const options = data.weights[i].map((value, j) => new Option(
          String(value) + (j === defaults[i] ? " (study)" : ""), String(j)
        ));
        select.replaceChildren(...options);
        select.selectedIndex = positions[i];
      });
      form.querySelector("fieldset").disabled = false;
      draw();
    } catch {
      years.delete(year);
      if (activeYear !== year) return;
      activeYear = undefined;
      status.textContent = "The " + year + " replays could not be loaded.";
      retry.hidden = false;
    }
  }

  form.addEventListener("change", event => {
    if (event.target === form.elements.year) {
      loadYear(form.elements.year.value);
    } else {
      if (controls.includes(event.target)) positions = controls.map(select => select.selectedIndex);
      draw();
    }
  });
  form.querySelector("[data-reset-weights]").addEventListener("click", () => {
    positions = defaults.slice();
    controls.forEach((select, i) => { select.selectedIndex = positions[i]; });
    draw();
  });
  document.addEventListener("replay-case-change", event => loadYear(event.detail.year));
  retry.addEventListener("click", () => loadYear(form.elements.year.value));
  loadYear(form.elements.year.value);
}

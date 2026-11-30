import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";

const dist = new URL("../dist/", import.meta.url);
const html = readFileSync(new URL("index.html", dist), "utf8");
const main = html.match(/<main\b[^>]*>([\s\S]*?)<\/main>/)[1];
const base = "/mark-anomaly-detection-benchmark/";

assert.equal((main.match(/<h1\b/g) || []).length, 1);
assert.match(main, /<h1\b[^>]*>Multivariate Anomaly Detection Benchmark<\/h1>/);
assert.match(main, /<blockquote class="landing-intro">/);
assert.match(main, /<ol[^>]*aria-label="Benchmark workflow"/);
assert.match(main, /<figcaption>/);
assert.match(html, /<html\b[^>]*data-has-sidebar/);
assert.match(html, /<html\b[^>]*data-has-toc/);
assert.match(html, /class="large [^"]*">Experiments<\/span>/);
const sidebarGroups = [...html.matchAll(/<details\b([^>]*)>\s*<summary\b[^>]*><span class="group-label/g)];
assert.equal(sidebarGroups.length, 6);
sidebarGroups.forEach(([, attributes]) => assert.doesNotMatch(attributes, /\bopen\b/, "Sidebar groups must start collapsed"));
for (const [path, title] of [["runs/", "Compare"], ["runs/explorer/", "Explore"]]) {
  assert.ok(html.includes(`href="${base}${path}"`));
  assert.match(html, new RegExp(`<span[^>]*>${title}<\\/span><\\/a>`));
  const page = readFileSync(new URL(`${path}index.html`, dist), "utf8");
  assert.match(page, new RegExp(`<h1[^>]*>${title}<\\/h1>`));
}
assert.match(main, /<strong>Experiments<\/strong>/);
for (const heading of ["1-a-framework-for-reproducible-evaluation", "2-current-study", "3-benchmark-design", "4-an-experiment-in-practice", "5-technical-documentation", "selected-references"]) {
  assert.match(html, new RegExp(`href="#${heading}"`));
  assert.match(main, new RegExp(`id="${heading}"`));
}
assert.doesNotMatch(html, /Mark&#39;s Multivariate|Mark's Multivariate/);
assert.doesNotMatch(main, /compact, interpretable baseline|More complexity does not guarantee/);
assert.match(main, /Anomalies in multivariate time series can involve individual variables, relationships between channels, or patterns over time\./);
assert.doesNotMatch(main, /Reproduce and explore/);
assert.match(main, /Experiment and figure provenance/);
assert.match(main, /Inside one experiment/);
assert.match(main, /Explore this experiment →/);
assert.match(main, /Compare these three experiments →/);
assert.doesNotMatch(main.replace(/<[^>]*>/g, ""), /\bruns?\b/i);
assert.match(main, /not the final experiment results/);

const source = readFileSync(new URL("../src/components/LandingResults.astro", import.meta.url), "utf8");
assert.doesNotMatch(source, /\bimport\s|\bfetch\s*\(|\breadFile|published-runs|runs\.json/);
const images = [...main.matchAll(/<img\b[^>]*src="([^"]+)"[^>]*alt="([^"]+)"/g)];
assert.deepEqual(images.map(([, src]) => src), [`${base}landing/creditcard-pca-run.svg`, `${base}landing/creditcard-precision-recall.svg`, `${base}landing/creditcard-roc.svg`]);
const svgs = images.map(([, src, alt]) => {
  assert.ok(alt.length > 30);
  const path = src.slice(base.length);
  const svg = readFileSync(new URL(path, dist), "utf8");
  assert.equal(svg, readFileSync(new URL(`../public/${path}`, import.meta.url), "utf8"));
  assert.match(svg, /xmlns="http:\/\/www.w3.org\/2000\/svg"/);
  assert.doesNotMatch(svg, /<script|<foreignObject|(?:href|src)="https?:|NaN|Infinity/);
  for (const [tag] of svg.matchAll(/<[A-Za-z][^>]*>/g)) {
    assert.match(tag.replace(/\s+[\w:-]+="[^"]*"/g, ""), /^<[A-Za-z][\w:-]*\s*\/?>$/, "Standalone SVG attributes must have quoted values");
  }
  return svg;
});
assert.match(svgs[0], /data-threshold="9\.122858104290925"/);

const panels = [...svgs[0].matchAll(/<g data-panel="([^"]+)">([\s\S]*?)<\/g>/g)];
assert.deepEqual(panels.map(([, label]) => label), ["Feature V1", "Feature V14", "Ground-truth labels", "Anomaly scores", "Predictions"]);
const panelX = panels.map(([, , content]) => [...content.match(/<path d="([^"]+)"/)[1].matchAll(/[MLH]([\d.-]+)/g)].map(([, x]) => Number(x)));
assert.equal(panelX[0].length, 300);
panelX.forEach((coordinates) => assert.deepEqual(coordinates, panelX[0], "All panels must share one time axis"));
const snapshot = [
  ["20261105T114329131323Z-creditcard-maxent-pca-inductive-validation-f1-quantile-test", ["27", "0.6309", "0.9075", "0.9844"]],
  ["20261105T121755831646Z-creditcard-convolutional-pca-order1-components-test", ["24", "0.5974", "0.9362", "0.9806"]],
  ["20261105T115413243925Z-creditcard-pca-inductive-validation-f1-quantile-test", ["25", "0.6982", "0.9093", "0.9731"]],
];
for (const [id, values] of snapshot) {
  const row = main.match(new RegExp(`<tr data-run-id="${id}">([\\s\\S]*?)<\\/tr>`))[1];
  const cells = [...row.matchAll(/<td>([\s\S]*?)<\/td>/g)].map(([, cell]) => cell.replace(/<[^>]*>/g, ""));
  assert.deepEqual(cells, values, `Table must preserve the fixed snapshot for ${id}`);
  assert.ok(svgs[1].includes(`data-run-id="${id}"`));
  assert.ok(svgs[2].includes(`data-run-id="${id}"`));
}
for (const style of [
  'stroke="#a21caf" stroke-width="2" stroke-dasharray=""',
  'stroke="#2563eb" stroke-width="2" stroke-dasharray="6 3"',
  'stroke="#4d7c0f" stroke-width="2" stroke-dasharray="2 3"',
]) assert.ok(svgs[2].includes(style));

const design = main.match(/<section aria-labelledby="3-benchmark-design">([\s\S]*?)<\/section>/)[1];
assert.doesNotMatch(design, /href="https?:/);
assert.match(design, /href="#ref-tsb-ad"/);
assert.match(design, /href="#ref-mtsbench"/);
assert.match(main, /<li id="ref-tsb-ad">[\s\S]*?href="https:\/\/github.com\/TheDatumOrg\/TSB-AD"/);
assert.match(main, /<li id="ref-mtsbench">[\s\S]*?href="https:\/\/openreview.net\/forum\?id=8LfB8HD1WU"/);

for (const [, href] of main.matchAll(/href="([^"]+)"/g)) {
  if (href.startsWith("#")) assert.ok(html.includes(`id="${href.slice(1)}"`), `Missing anchor: ${href}`);
  if (!href.startsWith("/")) continue;
  assert.ok(href.startsWith(base), `Link must respect the deployment base: ${href}`);
  const path = href.slice(base.length).split(/[?#]/)[0];
  assert.ok(existsSync(new URL(`${path}index.html`, dist)), `Missing page: ${href}`);
  for (const run of new URL(href.replaceAll("&amp;", "&"), "https://example.com").searchParams.getAll("run")) {
    assert.ok(snapshot.some(([id]) => id === run), `Link disagrees with the fixed snapshot: ${run}`);
  }
}

const usage = readFileSync(new URL("usage/index.html", dist), "utf8");
assert.match(usage, /data-has-sidebar/);
assert.doesNotMatch(usage, /class="landing-page/);
assert.match(usage, /Review Results Locally/);
assert.doesNotMatch(usage, /Visualize Runs|run comparison|run explorer/);
console.log("Landing page structure and built-link checks passed.");

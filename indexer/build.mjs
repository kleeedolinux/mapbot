// Stage B (light, CPU): turns embeddings into the site's data.
//   node build.mjs [--map-threshold 0] [--min-page-ratio 0.4] [--dim 256]
// Reads data/posts.jsonl, data/raw, data/emb/{images,texts}.f32+json and optional data/labels.json ({id: "bom"|"ruim"|"nao-mapa"}).
// Writes docs/data/{maps.json,emb.i8,suggest.json,qemb.i8}, docs/img/<id>.webp, docs/thumb/<id>.webp, data/build_report.json.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";
import { PROMPTS, suggestions } from "./texts.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const DATA = process.env.MAPBOT_DATA || path.join(ROOT, "data");
const DOCS = path.join(ROOT, "docs");
const arg = (k, d) => {
  const i = process.argv.indexOf("--" + k);
  return i > 0 ? process.argv[i + 1] : d;
};
const DIM = +arg("dim", 256);
const MAP_T = +arg("map-threshold", 0.02);
const PAGE_RATIO = +arg("min-page-ratio", 0.4);
const SIM_K = 12;
const QUALITY_BIAS = +arg("quality-bias", 0);

function loadStore(name) {
  const idx = JSON.parse(fs.readFileSync(path.join(DATA, "emb", name + ".json"), "utf8"));
  const buf = fs.readFileSync(path.join(DATA, "emb", name + ".f32"));
  const all = new Float32Array(buf.buffer, buf.byteOffset, Math.floor(buf.byteLength / 4));
  const rows = new Map();
  idx.keys.forEach((k, i) => rows.set(k, norm(all.subarray(i * idx.dim, (i + 1) * idx.dim))));
  return { rows, meta: idx };
}
function norm(v, d = v.length) {
  const o = new Float32Array(d);
  let s = 0;
  for (let i = 0; i < d; i++) s += v[i] * v[i];
  s = Math.sqrt(s) || 1;
  for (let i = 0; i < d; i++) o[i] = v[i] / s;
  return o;
}
const dot = (a, b) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
};
const mean = (a) => a.reduce((x, y) => x + y, 0) / (a.length || 1);
const std = (a) => {
  const m = mean(a);
  return Math.sqrt(mean(a.map((x) => (x - m) ** 2))) || 1e-6;
};
const topMean = (a, k) => mean([...a].sort((x, y) => y - x).slice(0, k));

const images = loadStore("images");
const texts = loadStore("texts");
const T = (list) => list.map((t) => texts.rows.get(t)).filter(Boolean);
const P = { map: T(PROMPTS.map), notmap: T(PROMPTS.notmap), good: T(PROMPTS.good), bad: T(PROMPTS.bad) };
for (const [k, v] of Object.entries(P)) if (!v.length) throw new Error(`no text embeddings for prompts "${k}": run embed.mjs first`);

const labels = fs.existsSync(path.join(DATA, "labels.json")) ? JSON.parse(fs.readFileSync(path.join(DATA, "labels.json"), "utf8")) : {};
const seen = new Set();
const posts = fs.readFileSync(path.join(DATA, "posts.jsonl"), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l))
  .filter((p) => !seen.has(p.id) && seen.add(p.id) && images.rows.has(p.id) && fs.existsSync(path.join(DATA, "raw", p.id + ".jpg")));
console.log(`${posts.length} posts with image + embedding (of ${seen.size})`);

// ---- 1. is it a map?  (zero-shot: closer to "map" prompts than to "not a map" prompts; Instagram's own alt text is a small prior)
for (const p of posts) {
  const v = images.rows.get(p.id);
  p.v = v;
  const m = topMean(P.map.map((t) => dot(v, t)), 3) - topMean(P.notmap.map((t) => dot(v, t)), 3);
  p.mapScore = m + (/\bmap\b/i.test(p.alt || "") ? 0.02 : 0);
  p.isMap = labels[p.id] === "nao-mapa" ? false : labels[p.id] ? true : p.mapScore > MAP_T;
}

// ---- 2. only map pages: a page stays when enough of its posts are maps
const byPage = new Map();
for (const p of posts) (byPage.get(p.page) || byPage.set(p.page, []).get(p.page)).push(p);
const pages = [];
const dropped = [];
let items = [];
for (const [handle, ps] of byPage) {
  const maps = ps.filter((p) => p.isMap);
  const ratio = maps.length / ps.length;
  if (maps.length >= 2 && ratio >= PAGE_RATIO) {
    pages.push({ handle, name: ps[0].page_name || handle, country: ps[0].country, posts: ps.length, maps: maps.length, good: 0 });
    items.push(...maps);
  } else dropped.push({ handle, posts: ps.length, maps: maps.length });
}

// ---- 3. good or bad map, by THEME: "ruim" = tosco (LARP, imaginary empires, alternate history, jokes), "bom" = serious and informative
async function imageStats(p) {
  const file = path.join(DATA, "raw", p.id + ".jpg");
  const meta = await sharp(file).metadata();
  const lap = await sharp(file).resize(512, 512, { fit: "inside" }).greyscale()
    .convolve({ width: 3, height: 3, kernel: [0, 1, 0, 1, -4, 1, 0, 1, 0], scale: 1, offset: 128 }).stats();
  return { w: meta.width, h: meta.height, sharp: lap.channels[0].stdev };
}
for (const p of items) {
  try {
    Object.assign(p, await imageStats(p));
  } catch {
    p.bad = true;
  }
}
items = items.filter((p) => !p.bad);
// closer to the "serious, real, informative" descriptions or to the "tosco" ones (LARP, fantasy, joke, made-up)?
const margins = items.map((p) => topMean(P.good.map((t) => dot(p.v, t)), 3) - topMean(P.bad.map((t) => dot(p.v, t)), 3));
const sM = std(margins);
items.forEach((p, i) => {
  const z = (margins[i] - QUALITY_BIAS) / sM;
  p.quality = 1 / (1 + Math.exp(-z));
  p.label = p.quality >= 0.5 ? "bom" : "ruim";
  if (labels[p.id] === "bom" || labels[p.id] === "ruim") {
    p.label = labels[p.id];
    p.quality = p.label === "bom" ? Math.max(p.quality, 0.75) : Math.min(p.quality, 0.25);
  }
});

items.sort((a, b) => (b.date || "").localeCompare(a.date || "") || a.id.localeCompare(b.id));
const N = items.length;
for (const pg of pages) pg.good = items.filter((p) => p.page === pg.handle && p.label === "bom").length;
pages.sort((a, b) => b.maps - a.maps);

// ---- 4. similar maps (image to image, full 768-d)
items.forEach((p, i) => {
  const s = items.map((q, j) => [j === i ? -2 : dot(p.v, q.v), j]).sort((a, b) => b[0] - a[0]);
  p.sim = s.slice(0, Math.min(SIM_K, N - 1)).map((x) => x[1]);
});

// ---- 5. export vectors (Matryoshka truncation to DIM, re-normalised, int8)
const toI8 = (vecs) => {
  const out = new Int8Array(vecs.length * DIM);
  vecs.forEach((v, r) => {
    const t = norm(v, DIM);
    for (let i = 0; i < DIM; i++) out[r * DIM + i] = Math.max(-127, Math.min(127, Math.round(t[i] * 127)));
  });
  return out;
};
const small = items.map((p) => norm(p.v, DIM));
fs.mkdirSync(path.join(DOCS, "data"), { recursive: true });
fs.writeFileSync(path.join(DOCS, "data", "emb.i8"), toI8(items.map((p) => p.v)));

// ---- 6. PT-BR suggestions: keep the ones that really match something, count their matches
const sug = [];
for (const q of suggestions()) {
  const v = texts.rows.get(q);
  if (!v || !N) continue;
  const t = norm(v, DIM);
  const sims = small.map((x) => dot(t, x));
  const m = mean(sims);
  const s = std(sims);
  const best = Math.max(...sims);
  sug.push({ q, v, best, z: (best - m) / s, n: sims.filter((x) => (x - m) / s >= 2).length });
}
const bests = sug.map((s) => s.best).sort((a, b) => a - b);
const cut = bests[Math.floor(bests.length * 0.25)] ?? 0; // drop the quarter of suggestions with the weakest best match
const keep = sug.filter((s) => s.best >= cut && s.n > 0).sort((a, b) => b.n - a.n || b.best - a.best).slice(0, 1500);
fs.writeFileSync(path.join(DOCS, "data", "suggest.json"), JSON.stringify({ items: keep.map((s) => ({ q: s.q, n: s.n })) }));
fs.writeFileSync(path.join(DOCS, "data", "qemb.i8"), toI8(keep.map((s) => s.v)));

// ---- 7. images for the site
for (const d of ["img", "thumb"]) fs.mkdirSync(path.join(DOCS, d), { recursive: true });
const wanted = new Set(items.map((p) => p.id + ".webp"));
for (const d of ["img", "thumb"]) for (const f of fs.readdirSync(path.join(DOCS, d))) if (!wanted.has(f)) fs.unlinkSync(path.join(DOCS, d, f));
let made = 0;
for (const p of items) {
  const src = path.join(DATA, "raw", p.id + ".jpg");
  const big = path.join(DOCS, "img", p.id + ".webp");
  const th = path.join(DOCS, "thumb", p.id + ".webp");
  if (!fs.existsSync(big)) {
    await sharp(src).resize(1080, 1350, { fit: "inside", withoutEnlargement: true }).webp({ quality: 80 }).toFile(big);
    made++;
  }
  if (!fs.existsSync(th)) await sharp(src).resize(360, 480, { fit: "inside", withoutEnlargement: true }).webp({ quality: 68 }).toFile(th);
}

// ---- 8. maps.json
const out = {
  generated_at: new Date().toISOString(),
  model: "google/embeddinggemma-2",
  dim: DIM,
  count: N,
  pages,
  items: items.map((p) => ({
    id: p.id, page: p.page, country: p.country, url: p.url, img: `img/${p.id}.webp`, thumb: `thumb/${p.id}.webp`,
    w: p.w, h: p.h, caption: p.caption || "", alt: p.alt || "", date: p.date || null,
    label: p.label, quality: +p.quality.toFixed(3), sim: p.sim,
  })),
};
fs.writeFileSync(path.join(DOCS, "data", "maps.json"), JSON.stringify(out));
fs.writeFileSync(path.join(DATA, "build_report.json"), JSON.stringify({
  posts: posts.length, maps: N, good: items.filter((p) => p.label === "bom").length, pages: pages.length, dropped,
  mapScores: posts.map((p) => [p.id, +p.mapScore.toFixed(4), p.isMap]),
  quality: items.map((p) => [p.id, +p.quality.toFixed(3)]),
}, null, 1));
const good = items.filter((p) => p.label === "bom").length;
console.log(`maps: ${N} (${good} bons, ${N - good} ruins) from ${pages.length} pages; ${dropped.length} pages dropped as not map pages`);
console.log(`not maps: ${posts.filter((p) => !p.isMap).length}; suggestions kept: ${keep.length}; new webp: ${made}`);

// Gera dados falsos (seguindo o contrato) em docs/data, docs/img, docs/thumb para testar o front.
// Imagens: BMP 24-bit gravado com extensão .webp (o Chromium detecta pelo conteúdo). Só para teste.
import fs from "node:fs"; import path from "node:path";
const root = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/(\w:)/, "$1")), "..", "docs");
const N = Number(process.argv[2] ?? 300), DIM = 256;
let seed = 42; const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32);
const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
const topics = [
  ["europe", "Map of Europe by GDP per capita", ["mapa da europa", "europa por pib", "países da europa"]],
  ["brazil", "Map of Brazil states by population", ["mapa do brasil", "estados do brasil", "população do brasil"]],
  ["america", "South America languages map", ["mapa da américa do sul", "américa latina", "idiomas da américa"]],
  ["africa", "Africa colonial borders in 1914", ["mapa da áfrica", "colonização da áfrica"]],
  ["asia", "Asia religions map", ["mapa da ásia", "religiões da ásia", "japão e china"]],
  ["world", "World map of time zones", ["mapa múndi", "fusos horários do mundo", "mapa do mundo"]],
  ["election", "US election results by county", ["eleições nos eua", "mapa eleitoral", "eleição presidencial"]],
  ["climate", "Average temperature map", ["mapa de clima", "temperatura média", "chuvas no mundo"]],
];
const unit = v => { const n = Math.hypot(...v) || 1; return v.map(x => x / n); };
const i8 = v => Int8Array.from(unit(v), x => Math.round(x * 127));
const centers = topics.map(() => Array.from({ length: DIM }, gauss));
const pagesDef = [["mapasdobrasil", "Mapas do Brasil", "br"], ["geografiaemmapas", "Geografia em Mapas", "br"], ["mapporn", "Map Porn", "intl"], ["terrible_maps", "Terrible Maps", "intl"], ["worldmaps", "World Maps", "intl"]];
function bmp(w, h, r, g, b) {
  const row = (w * 3 + 3) & ~3, buf = Buffer.alloc(54 + row * h);
  buf.write("BM"); buf.writeUInt32LE(buf.length, 2); buf.writeUInt32LE(54, 10); buf.writeUInt32LE(40, 14);
  buf.writeInt32LE(w, 18); buf.writeInt32LE(h, 22); buf.writeUInt16LE(1, 26); buf.writeUInt16LE(24, 28); buf.writeUInt32LE(row * h, 34);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const o = 54 + y * row + x * 3, k = (x + y) % 16 < 8 ? 1 : 0.8; buf[o] = b * k; buf[o + 1] = g * k; buf[o + 2] = r * k; }
  return buf;
}
for (const d of ["data", "img", "thumb"]) fs.rmSync(path.join(root, d), { recursive: true, force: true }), fs.mkdirSync(path.join(root, d), { recursive: true });
const items = [], embs = [];
for (let i = 0; i < N; i++) {
  const t = i % topics.length, p = pagesDef[i % pagesDef.length], sc = "C" + (100000 + i).toString(36).toUpperCase();
  const id = `${p[0]}_${sc}`, w = [1080, 1080, 800, 1200][i % 4], h = [1080, 1350, 1000, 800][i % 4];
  const v = centers[t].map(x => x + gauss() * 0.9); embs.push(i8(v));
  const col = [(t * 70) % 256, (t * 130 + 60) % 256, (t * 40 + 120) % 256];
  fs.writeFileSync(path.join(root, "img", id + ".webp"), bmp(Math.round(w / 6), Math.round(h / 6), ...col));
  fs.writeFileSync(path.join(root, "thumb", id + ".webp"), bmp(Math.round(w / 12), Math.round(h / 12), ...col));
  const q = Math.round(rnd() * 100) / 100;
  items.push({ id, page: p[0], country: p[2], url: `https://www.instagram.com/p/${sc}/`, img: `img/${id}.webp`, thumb: `thumb/${id}.webp`, w, h,
    caption: i % 7 === 0 ? "" : `${topics[t][1]} #${i} — via @${p[0]}`, alt: i % 5 === 0 ? "" : `Photo by ${p[1]}. May be a map of ${topics[t][0]}.`,
    date: i % 9 === 0 ? null : new Date(Date.UTC(2023, i % 12, 1 + (i % 27))).toISOString(), label: q >= 0.5 ? "bom" : "ruim", quality: q, sim: [] });
}
const dot = (a, b) => { let s = 0; for (let k = 0; k < DIM; k++) s += a[k] * b[k]; return s; };
for (let i = 0; i < N; i++) items[i].sim = [...Array(N).keys()].filter(j => j !== i).sort((a, b) => dot(embs[i], embs[b]) - dot(embs[i], embs[a])).slice(0, 12);
const pages = pagesDef.map(([handle, name, country]) => { const m = items.filter(x => x.page === handle); return { handle, name, country, posts: m.length + 3, maps: m.length, good: m.filter(x => x.label === "bom").length }; });
fs.writeFileSync(path.join(root, "data", "maps.json"), JSON.stringify({ generated_at: new Date().toISOString(), model: "google/embeddinggemma-2", dim: DIM, count: N, pages, items }));
const emb = new Int8Array(N * DIM); embs.forEach((e, i) => emb.set(e, i * DIM)); fs.writeFileSync(path.join(root, "data", "emb.i8"), emb);
const sug = [], qe = [];
topics.forEach((t, ti) => t[2].forEach(q => { sug.push({ q, n: 5 + Math.floor(rnd() * 60) }); qe.push(i8(centers[ti].map(x => x + gauss() * 0.3))); }));
fs.writeFileSync(path.join(root, "data", "suggest.json"), JSON.stringify({ items: sug }));
const qb = new Int8Array(sug.length * DIM); qe.forEach((e, i) => qb.set(e, i * DIM)); fs.writeFileSync(path.join(root, "data", "qemb.i8"), qb);
console.log(`fixture: ${N} itens, ${sug.length} sugestões em ${root}`);

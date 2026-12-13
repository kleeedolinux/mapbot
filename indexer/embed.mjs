// Stage A (heavy, CPU or GPU): EmbeddingGemma 2 embeddings of every downloaded image and of every text in texts.mjs.
//   node embed.mjs [--device auto|cpu|cuda|dml|webgpu] [--dtype fp32|fp16|q8|q4] [--budget 560] [--batch 8] [--limit N]
// Reads data/posts.jsonl + data/raw/<id>.jpg.
// Writes data/emb/{images,texts}.f32 + .json (incremental: a rerun only adds what is new).
import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import { fileURLToPath } from "node:url";
import { AutoConfig, AutoModel, AutoProcessor, RawImage, env } from "@huggingface/transformers";
import { QUERY_PREFIX, allTexts } from "./texts.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const DATA = process.env.MAPBOT_DATA || path.join(ROOT, "data");
const EMB = path.join(DATA, "emb");
const MODEL = "onnx-community/embeddinggemma-2-ONNX";
const DIM = 768;
env.cacheDir = process.env.MAPBOT_CACHE || path.join(ROOT, ".cache", "hf");

const arg = (k, d) => {
  const i = process.argv.indexOf("--" + k);
  return i > 0 ? process.argv[i + 1] : d;
};
const budget = +arg("budget", 560);
const limit = +arg("limit", 0);

async function load() {
  const want = arg("device", "auto");
  const tries = want !== "auto" ? [want] : os.platform() === "linux" ? ["cuda", "cpu"] : os.platform() === "win32" ? ["dml", "cpu"] : ["cpu"];
  const config = await AutoConfig.from_pretrained(MODEL);
  config.audio_config = null; // text + image only
  for (const device of tries) {
    const dtype = arg("dtype", device === "cpu" ? "q8" : "fp32");
    try {
      const t0 = Date.now();
      const model = await AutoModel.from_pretrained(MODEL, { config, device, dtype });
      console.log(`model loaded on ${device} (${dtype}) in ${((Date.now() - t0) / 1000).toFixed(1)}s`);
      return { model, device, dtype };
    } catch (e) {
      console.log(`device ${device} unavailable: ${String(e.message || e).split("\n")[0].slice(0, 200)}`);
    }
  }
  throw new Error("no usable device");
}

class Store {
  constructor(name) {
    this.bin = path.join(EMB, name + ".f32");
    this.idx = path.join(EMB, name + ".json");
    this.keys = fs.existsSync(this.idx) ? JSON.parse(fs.readFileSync(this.idx, "utf8")).keys : [];
    const size = fs.existsSync(this.bin) ? fs.statSync(this.bin).size : 0;
    if (size !== this.keys.length * DIM * 4) {
      // interrupted write: keep what both files agree on
      const n = Math.min(this.keys.length, Math.floor(size / (DIM * 4)));
      this.keys = this.keys.slice(0, n);
      if (fs.existsSync(this.bin)) fs.truncateSync(this.bin, n * DIM * 4);
    }
    this.set = new Set(this.keys);
  }
  add(keys, data, meta) {
    fs.appendFileSync(this.bin, Buffer.from(data.buffer, data.byteOffset, data.byteLength));
    for (const k of keys) {
      this.keys.push(k);
      this.set.add(k);
    }
    fs.writeFileSync(this.idx, JSON.stringify({ ...meta, dim: DIM, keys: this.keys }));
  }
}

fs.mkdirSync(EMB, { recursive: true });
const { model, device, dtype } = await load();
const processor = await AutoProcessor.from_pretrained(MODEL);
processor.image_processor.max_soft_tokens = budget;
const meta = { model: "google/embeddinggemma-2", onnx: MODEL, dtype, device, budget };
const batch = +arg("batch", device === "cpu" ? 2 : 8);

// ---- texts
const texts = new Store("texts");
const todoT = allTexts().filter((t) => !texts.set.has(t));
console.log(`texts: ${texts.keys.length} done, ${todoT.length} to embed`);
for (let i = 0; i < todoT.length; i += 32) {
  const part = todoT.slice(i, i + 32);
  const { sentence_embedding } = await model(await processor(part.map((t) => QUERY_PREFIX + t)));
  texts.add(part, sentence_embedding.data, meta);
  if (i % 320 === 0) console.log(`  texts ${i + part.length}/${todoT.length}`);
}

// ---- images
const images = new Store("images");
const posts = fs.readFileSync(path.join(DATA, "posts.jsonl"), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));
let todo = posts.map((p) => p.id).filter((id) => !images.set.has(id) && fs.existsSync(path.join(DATA, "raw", id + ".jpg")));
if (limit) todo = todo.slice(0, limit);
console.log(`images: ${images.keys.length} done, ${todo.length} to embed (batch ${batch}, ${budget} vision tokens)`);
const t0 = Date.now();
let done = 0;
let failed = 0;
for (let i = 0; i < todo.length; i += batch) {
  const ids = [];
  const imgs = [];
  for (const id of todo.slice(i, i + batch)) {
    try {
      imgs.push([await RawImage.read(path.join(DATA, "raw", id + ".jpg"))]);
      ids.push(id);
    } catch (e) {
      failed++;
      console.log(`  unreadable ${id}: ${String(e.message).slice(0, 80)}`);
    }
  }
  if (!ids.length) continue;
  const { sentence_embedding } = await model(await processor(null, imgs));
  images.add(ids, sentence_embedding.data, meta);
  done += ids.length;
  if ((i / batch) % 10 === 0 || done === todo.length) {
    const s = (Date.now() - t0) / 1000;
    console.log(`  images ${done}/${todo.length}  ${(done / s).toFixed(2)} img/s  eta ${(((todo.length - done) * s) / done / 60).toFixed(1)} min`);
  }
}
console.log(`done: ${images.keys.length} image embeddings, ${texts.keys.length} text embeddings, ${failed} unreadable`);

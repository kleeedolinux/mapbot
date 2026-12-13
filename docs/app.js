// mapbot — front-end estático (sem build). URLs sempre relativas (GitHub Pages em subcaminho).
import { norm, tokens, keyTokens, prepSuggest, suggest, closest } from "./js/text.js";

const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
const BATCH = 60, MODEL_ID = "onnx-community/embeddinggemma-2-ONNX";
const TF_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/+esm";
const S = { items: [], pages: [], dim: 256, emb: null, qemb: null, sidx: [], sugByNorm: new Map(), itemText: [],
  results: [], view: [], shown: 0, modalIdx: -1, sem: null, semLoading: null, lastInfo: { ms: 0, dym: null } };

const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmtN = n => n.toLocaleString("pt-BR");

async function load() {
  const get = (u, t) => fetch(u).then(r => { if (!r.ok) throw new Error(u + " " + r.status); return t === "b" ? r.arrayBuffer() : r.json(); });
  const [maps, sug] = await Promise.all([get("data/maps.json"), get("data/suggest.json").catch(() => ({ items: [] }))]);
  S.items = maps.items || []; S.pages = maps.pages || []; S.dim = maps.dim || 256;
  S.sidx = prepSuggest(sug.items || []); S.sidx.forEach(s => S.sugByNorm.set(s.nq.trim(), s));
  S.itemText = S.items.map(it => new Set(tokens(`${it.caption || ""} ${it.alt || ""} ${it.page || ""}`)));
  $("#modelName").textContent = maps.model || "";
  if (maps.generated_at) $("#genAt").textContent = "Índice gerado em " + new Date(maps.generated_at).toLocaleDateString("pt-BR") + ".";
  $("#stats").textContent = `${fmtN(S.items.length)} mapas de ${fmtN(S.pages.length)} páginas`;
  const sel = $("#pageSel");
  for (const p of [...S.pages].sort((a, b) => a.handle.localeCompare(b.handle))) { sel.add(new Option(`@${p.handle} (${p.maps})`, p.handle)); $("#qPageSel").add(new Option(`@${p.handle} (${p.maps})`, p.handle)); }
  renderPageStats();
  const [e, q] = await Promise.all([get("data/emb.i8", "b").catch(() => null), get("data/qemb.i8", "b").catch(() => null)]);
  if (e && e.byteLength === S.items.length * S.dim) S.emb = new Int8Array(e);
  if (q && q.byteLength === S.sidx.length * S.dim) S.qemb = new Int8Array(q);
}

// ---------- ranking ----------
function rankByVec(v) { // v: Float32Array com norma ~1 -> cosseno aproximado
  const n = S.items.length, d = S.dim, out = new Float32Array(n), E = S.emb;
  if (!E) return out;
  for (let i = 0; i < n; i++) { let s = 0; const o = i * d; for (let k = 0; k < d; k++) s += v[k] * E[o + k]; out[i] = s / 127; }
  return out;
}
const qrow = j => { const v = new Float32Array(S.dim); for (let k = 0; k < S.dim; k++) v[k] = S.qemb[j * S.dim + k] / 127; return v; };
function lexical(q) {
  const qt = keyTokens(q), out = new Float32Array(S.items.length);
  if (!qt.length) return out;
  S.itemText.forEach((set, i) => {
    let m = 0;
    for (const t of qt) {
      if (set.has(t)) { m++; continue; }
      if (t.length >= 3) for (const w of set) if (w.startsWith(t) || (t.length >= 5 && w.length >= 4 && t.startsWith(w))) { m += 0.7; break; }
    }
    out[i] = m / qt.length;
  });
  return out;
}
function cut(scores, min = 12) { // só o que se destaca do conjunto: acima da média + 1 desvio-padrão
  const idx = [...scores.keys()].sort((a, b) => scores[b] - scores[a]);
  if (!idx.length || scores[idx[0]] <= 0) return [];
  let m = 0, v = 0;
  for (const i of idx) m += scores[i];
  m /= idx.length;
  for (const i of idx) v += (scores[i] - m) ** 2;
  const lim = m + Math.sqrt(v / idx.length);
  return idx.filter((i, r) => (r < min ? scores[i] > 0 : scores[i] >= lim));
}
async function search(q) {
  const t0 = performance.now(), nq = norm(q).trim().replace(/\s+/g, " ");
  let dym = null, order;
  if (!nq) order = [...S.items.keys()].sort((a, b) => (S.items[b].quality ?? 0) - (S.items[a].quality ?? 0));
  else {
    const exact = S.sugByNorm.get(nq), lex = lexical(q);
    let vec = null;
    if (S.sem && S.emb) { try { vec = await embedQuery(q); } catch (e) { console.warn(e); semStatus("Falha na busca semântica; usando a busca rápida."); } }
    const cl = exact ? [] : closest(S.sidx, q, 3).filter(c => c.score >= 0.25);
    if (cl.length && cl[0].s.nq !== nq) dym = cl[0].s;
    if (!vec && S.qemb && S.emb) {
      if (exact) vec = qrow(exact.j);
      else if (cl.length) {
        vec = new Float32Array(S.dim);
        for (const c of cl) { const r = qrow(c.s.j); for (let k = 0; k < S.dim; k++) vec[k] += r[k] * c.score; }
        let nn = 0; for (let k = 0; k < S.dim; k++) nn += vec[k] ** 2; nn = Math.sqrt(nn) || 1;
        for (let k = 0; k < S.dim; k++) vec[k] /= nn;
      }
    }
    const sc = vec ? rankByVec(vec) : null;
    const lexW = !sc ? 1 : exact && !S.sem ? 0.15 : 0.4;
    order = cut(lex.map((l, i) => lexW * l + (sc ? (1 - lexW) * Math.max(0, sc[i]) : 0)));
  }
  S.results = order;
  return { ms: performance.now() - t0, dym };
}

// ---------- tier B: semântica no navegador (opcional) ----------
function semStatus(t) { $$(".semstatus").forEach(e => (e.textContent = t)); }
function loadSem() {
  if (S.sem) return Promise.resolve(S.sem);
  if (S.semLoading) return S.semLoading;
  S.semLoading = (async () => {
    semStatus("Carregando modelo semântico…");
    const { AutoConfig, AutoModel, AutoTokenizer } = await import(TF_URL);
    const files = new Map();
    const progress_callback = p => {
      if (p.status !== "progress" || !p.total) return;
      files.set(p.file, [p.loaded, p.total]); let l = 0, t = 0;
      for (const [a, b] of files.values()) { l += a; t += b; }
      semStatus(`Baixando modelo: ${Math.round((100 * l) / t)}% (${Math.round(l / 1e6)} de ${Math.round(t / 1e6)} MB)`);
    };
    const config = await AutoConfig.from_pretrained(MODEL_ID);
    config.vision_config = config.audio_config = null; // só texto
    const device = navigator.gpu && (await navigator.gpu.requestAdapter().catch(() => null)) ? "webgpu" : "wasm";
    const model = await AutoModel.from_pretrained(MODEL_ID, { config, device, dtype: "q4", progress_callback });
    const tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID);
    semStatus(`Busca semântica ativa (${device === "webgpu" ? "WebGPU" : "WASM"}).`);
    return (S.sem = { model, tokenizer });
  })().catch(e => {
    console.warn("busca semântica indisponível", e);
    S.semLoading = null; S.sem = null; setSemPref(false);
    semStatus("Não foi possível carregar a busca semântica; usando a busca rápida.");
    return null;
  });
  return S.semLoading;
}
async function embedQuery(text) {
  const { model, tokenizer } = S.sem;
  const { sentence_embedding } = await model(await tokenizer(["task: search result | query: " + text]));
  const full = sentence_embedding.data, v = new Float32Array(S.dim); let n = 0;
  for (let k = 0; k < S.dim; k++) { v[k] = full[k]; n += v[k] ** 2; }
  n = Math.sqrt(n) || 1; for (let k = 0; k < S.dim; k++) v[k] /= n;
  return v;
}
function setSemPref(on) { try { localStorage.setItem("mapbot.sem", on ? "1" : "0"); } catch {} $$(".semCb").forEach(c => (c.checked = on)); }

// ---------- caixa de busca com sugestões ----------
const boxes = [];
function makeBox(host, n) {
  host.innerHTML = `<div class="sbox"><input type="search" role="combobox" aria-autocomplete="list" aria-expanded="false" aria-controls="sug${n}" aria-label="Buscar mapas" placeholder="Buscar mapas…" autocomplete="off" spellcheck="false" enterkeyhint="search">
    <button type="button" class="sclear" aria-label="Limpar" hidden>×</button><button type="button" class="sbtn" aria-label="Buscar">⌕</button></div>
    <ul class="sug" id="sug${n}" role="listbox" aria-label="Sugestões" hidden></ul>`;
  const input = $("input", host), list = $("ul", host), clear = $(".sclear", host);
  let cur = [], sel = -1;
  const close = () => { list.hidden = true; host.classList.remove("open"); input.setAttribute("aria-expanded", "false"); input.removeAttribute("aria-activedescendant"); sel = -1; };
  const render = () => {
    cur = suggest(S.sidx, input.value, 8);
    if (!cur.length) return close();
    const typed = !!input.value.trim();
    list.innerHTML = cur.map((r, i) => `<li role="option" id="sug${n}_${i}" aria-selected="false"><span class="ico" aria-hidden="true">${typed ? "⌕" : "↗"}</span><span class="q">${hl(r.s.q, r.hl)}</span><span class="n">${fmtN(r.s.n)}</span></li>`).join("");
    list.hidden = false; host.classList.add("open"); input.setAttribute("aria-expanded", "true"); sel = -1;
  };
  const mark = () => $$("li", list).forEach((li, i) => {
    li.setAttribute("aria-selected", String(i === sel));
    if (i === sel) { input.setAttribute("aria-activedescendant", li.id); li.scrollIntoView({ block: "nearest" }); }
  });
  let typedValue = "";
  input.addEventListener("input", () => { typedValue = input.value; clear.hidden = !input.value; render(); });
  input.addEventListener("focus", render);
  input.addEventListener("blur", () => setTimeout(close, 150));
  input.addEventListener("keydown", e => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (list.hidden) { typedValue = input.value; render(); return; }
      sel += e.key === "ArrowDown" ? 1 : -1;
      if (sel >= cur.length) sel = -1; else if (sel < -1) sel = cur.length - 1;
      mark(); input.value = sel >= 0 ? cur[sel].s.q : typedValue;
    } else if (e.key === "Escape") { if (!list.hidden) { e.preventDefault(); e.stopPropagation(); close(); } }
    else if (e.key === "Enter") { e.preventDefault(); close(); go(input.value); }
  });
  list.addEventListener("mousedown", e => e.preventDefault());
  list.addEventListener("click", e => {
    const li = e.target.closest("li"); if (!li) return;
    const r = cur[[...list.children].indexOf(li)]; input.value = r.s.q; close(); go(r.s.q);
  });
  clear.addEventListener("click", () => { input.value = typedValue = ""; clear.hidden = true; input.focus(); render(); });
  $(".sbtn", host).addEventListener("click", () => { close(); go(input.value); });
  const b = { input, set: v => { input.value = typedValue = v; clear.hidden = !v; } };
  boxes.push(b); return b;
}
// destaca no texto original o trecho [a,b) do texto normalizado
function hl(orig, [a, b]) {
  const map = []; let pos = 0;
  for (const ch of orig) { const l = norm(ch).length; for (let k = 0; k < l; k++) map.push(pos); pos += ch.length; }
  map.push(orig.length);
  const A = map[Math.min(a, map.length - 1)], B = map[Math.min(b, map.length - 1)];
  return esc(orig.slice(0, A)) + (B > A ? `<b>${esc(orig.slice(A, B))}</b>` : "") + esc(orig.slice(B));
}

// ---------- estado na URL (?q=&f=&p=&id=) ----------
const readURL = () => { const p = new URLSearchParams(location.search); return { q: p.get("q"), f: (p.get("f") || "").split(",").filter(Boolean), p: p.get("p") || "", id: p.get("id") || "", lista: p.get("lista") || "", o: p.get("o") || "" }; };
function writeURL(st, push = true) {
  const p = new URLSearchParams();
  if (st.q != null) p.set("q", st.q);
  if (st.f?.length) p.set("f", st.f.join(","));
  if (st.p) p.set("p", st.p);
  if (st.lista) p.set("lista", st.lista);
  if (st.lista && st.o) p.set("o", st.o);
  if (st.id) p.set("id", st.id);
  const s = p.toString(), u = s ? "?" + s : "./";
  if (("?" + s) !== location.search) history[push ? "pushState" : "replaceState"](null, "", u);
}
function go(q) { const st = readURL(); writeURL({ q: q.trim(), f: st.f, p: st.p }); route(); }

// ---------- resultados ----------
let lastQ = null, lastSem = null;
async function route() {
  const st = readURL(), lista = ["bons", "ruins", "ranking"].includes(st.lista) ? st.lista : "", home = st.q == null && !lista;
  $("#home").hidden = !home; $("#results").hidden = home || !!lista; $("#top").hidden = home; $("#quality").hidden = !lista;
  if (lista) renderQuality(st, lista);
  boxes.forEach(b => b.set(st.q || ""));
  document.title = home ? "mapbot — busca de mapas" : lista ? "Qualidade — mapbot" : `${st.q || "Todos os mapas"} — mapbot`;
  if (!home && !lista) {
    if (st.q !== lastQ || !!S.sem !== lastSem) { S.lastInfo = await search(st.q); lastQ = st.q; lastSem = !!S.sem; }
    applyFilters(st, S.lastInfo);
  }
  const m = $("#modal");
  if (st.id) { const i = S.items.findIndex(x => x.id === st.id); if (i >= 0) openModal(i, false); }
  else if (m.open) m.close();
}
function applyFilters(st, info) {
  const lab = st.f.find(x => x === "bom" || x === "ruim") || "", cty = st.f.find(x => x === "br" || x === "intl") || "";
  S.view = S.results.filter(i => { const it = S.items[i]; return (!lab || it.label === lab) && (!cty || it.country === cty) && (!st.p || it.page === st.p); });
  $$(".chip[data-f]").forEach(c => c.setAttribute("aria-pressed", String(c.dataset.f === lab)));
  $$(".chip[data-c]").forEach(c => c.setAttribute("aria-pressed", String(c.dataset.c === cty)));
  $("#pageSel").value = st.p;
  $("#count").textContent = `${fmtN(S.view.length)} ${S.view.length === 1 ? "mapa" : "mapas"} (${(info.ms / 1000).toFixed(2).replace(".", ",")} s)`;
  const d = $("#dym");
  if (info.dym) { d.hidden = false; d.innerHTML = `Você quis dizer: <a href="?q=${encodeURIComponent(info.dym.q)}">${esc(info.dym.q)}</a>?`; }
  else d.hidden = true;
  $("#grid").innerHTML = ""; S.shown = 0; $("#empty").hidden = S.view.length > 0; more();
}
function cell(i) {
  const it = S.items[i], r = (it.w || 1) / (it.h || 1), good = it.label === "bom";
  const b = document.createElement("button");
  b.type = "button"; b.className = "cell"; b.dataset.i = i;
  b.style.cssText = `flex-grow:${r * 100};width:${r * 190}px`;
  b.setAttribute("aria-label", `${good ? "Bom" : "Ruim"}, @${it.page}: ${(it.caption || it.alt || "mapa").slice(0, 80)}`);
  b.innerHTML = `<i style="padding-bottom:${100 / r}%"></i><img loading="lazy" decoding="async" src="${esc(it.thumb)}" alt=""><span class="badge ${good ? "bom" : "ruim"}">${good ? "bom" : "ruim"}</span><span class="pg">@${esc(it.page)}</span>`;
  return b;
}
function more() {
  const g = $("#grid"), frag = document.createDocumentFragment(), end = Math.min(S.view.length, S.shown + BATCH);
  for (let k = S.shown; k < end; k++) frag.append(cell(S.view[k]));
  g.append(frag); S.shown = end; $("#moreBtn").hidden = S.shown >= S.view.length;
}

// ---------- listas de qualidade (?lista=bons|ruins|ranking&o=asc|desc) ----------
const Q = { order: [], shown: 0, mode: "" };
function renderQuality(st, lista) {
  const cty = st.f.find(x => x === "br" || x === "intl") || "";
  const asc = st.o ? st.o === "asc" : lista === "ruins";
  const q = it => it.quality ?? 0;
  const ord = [...S.items.keys()].filter(i => { const it = S.items[i];
    return (lista === "ranking" || it.label === (lista === "bons" ? "bom" : "ruim")) && (!cty || it.country === cty) && (!st.p || it.page === st.p); })
    .sort((a, b) => (asc ? q(S.items[a]) - q(S.items[b]) : q(S.items[b]) - q(S.items[a])));
  Q.order = ord; Q.shown = 0; Q.mode = lista; S.view = ord;
  $$("#quality .tabs .chip").forEach(c => c.setAttribute("aria-selected", String(c.dataset.lista === lista)));
  $$(".chip[data-qc]").forEach(c => c.setAttribute("aria-pressed", String(c.dataset.qc === cty)));
  $("#qPageSel").value = st.p;
  $("#qSort").textContent = asc ? "Ordem: pior → melhor" : "Ordem: melhor → pior";
  const name = { bons: "mapas bons", ruins: "mapas ruins", ranking: "mapas no ranking" }[lista];
  $("#qCount").textContent = `${fmtN(ord.length)} ${name}`;
  $("#qGrid").innerHTML = ""; $("#qRank").innerHTML = ""; $("#qEmpty").hidden = ord.length > 0;
  $("#qGrid").hidden = lista === "ranking"; $("#qRank").hidden = lista !== "ranking";
  qMore();
}
function qMore() {
  const end = Math.min(Q.order.length, Q.shown + (Q.mode === "ranking" ? 100 : BATCH)), frag = document.createDocumentFragment();
  for (let k = Q.shown; k < end; k++) {
    const i = Q.order[k];
    if (Q.mode !== "ranking") { frag.append(cell(i)); continue; }
    const it = S.items[i], good = it.label === "bom", pct = Math.round((it.quality ?? 0) * 100), li = document.createElement("li");
    li.tabIndex = 0; li.dataset.i = i; li.setAttribute("aria-label", `${k + 1}º, @${it.page}, ${good ? "bom" : "ruim"}, ${pct}%`);
    li.innerHTML = `<span class="pos">${k + 1}º</span><img loading="lazy" src="${esc(it.thumb)}" alt=""><span class="txt"><b>@${esc(it.page)}</b><span>${esc((it.caption || it.alt || "(sem legenda)").slice(0, 140))}</span></span><span class="qbar"><span class="badge ${good ? "bom" : "ruim"}">${good ? "bom" : "ruim"}</span><i><b style="width:${pct}%"></b></i>${pct}%</span>`;
    frag.append(li);
  }
  (Q.mode === "ranking" ? $("#qRank") : $("#qGrid")).append(frag);
  Q.shown = end; $("#qMore").hidden = Q.shown >= Q.order.length;
}
function renderPageStats() {
  $("#pStats").innerHTML = [...S.pages].sort((a, b) => (b.good / (b.maps || 1)) - (a.good / (a.maps || 1))).map(p =>
    `<tr><td><a href="?lista=ranking&p=${encodeURIComponent(p.handle)}" data-page="${esc(p.handle)}">@${esc(p.handle)}</a>${p.name ? " · " + esc(p.name) : ""}</td><td>${p.country === "br" ? "Brasil" : "Gringa"}</td><td>${fmtN(p.maps)}</td><td>${fmtN(p.good)}</td><td>${p.maps ? Math.round((100 * p.good) / p.maps) : 0}%</td></tr>`).join("")
    || `<tr><td colspan="5">Nenhuma página.</td></tr>`;
}

// ---------- modal ----------
function openModal(i, push = true) { // i = índice em items
  const it = S.items[i], m = $("#modal"); S.modalIdx = i;
  $("#mImg").src = it.img; $("#mImg").alt = it.alt || (it.caption || "").slice(0, 120) || "Mapa";
  $("#mTitle").textContent = `@${it.page} · ${it.label === "bom" ? "Bom" : "Ruim"} (${Math.round((it.quality ?? 0) * 100)}%)`;
  const pg = S.pages.find(p => p.handle === it.page);
  $("#mMeta").textContent = [pg?.name, it.country === "br" ? "Brasil" : "Gringa", it.date ? new Date(it.date).toLocaleDateString("pt-BR") : null].filter(Boolean).join(" · ");
  $("#mCap").textContent = it.caption || "(sem legenda)";
  $("#mLink").href = it.url;
  $("#mSim").innerHTML = (it.sim || []).filter(j => S.items[j]).map(j => `<button type="button" data-i="${j}" aria-label="Mapa parecido de @${esc(S.items[j].page)}"><img loading="lazy" src="${esc(S.items[j].thumb)}" alt=""></button>`).join("") || "<p>Nenhum.</p>";
  const pos = S.view.indexOf(i); $("#mPrev").hidden = pos <= 0; $("#mNext").hidden = pos < 0 || pos >= S.view.length - 1;
  if (!m.open) m.showModal();
  $(".minfo", m).scrollTop = 0;
  if (push) { const st = readURL(); writeURL({ ...st, id: it.id }, !st.id); }
}
function closeModal() { const m = $("#modal"); if (m.open) m.close(); }
function nav(d) { const pos = S.view.indexOf(S.modalIdx), nx = S.view[pos + d]; if (pos >= 0 && nx != null) openModal(nx); }

// ---------- init ----------
async function init() {
  $$("[data-box]").forEach((h, n) => makeBox(h, n));
  $("#homeForm").addEventListener("submit", e => { e.preventDefault(); go(boxes[1]?.input.value ?? ""); });
  $("#homeLink").addEventListener("click", e => { e.preventDefault(); history.pushState(null, "", "./"); route(); });
  $("#randomBtn").addEventListener("click", () => { if (!S.items.length) return; const i = Math.floor(Math.random() * S.items.length); if (!S.view.includes(i)) S.view = [i]; openModal(i); });
  $("#moreBtn").addEventListener("click", more);
  new IntersectionObserver(es => { if (!es[0].isIntersecting) return; if (!$("#results").hidden && S.shown < S.view.length) more(); else if (!$("#quality").hidden && Q.shown < Q.order.length) qMore(); }, { rootMargin: "600px" }).observe($("#sentinel"));
  $$(".chip[data-f], .chip[data-c]").forEach(c => c.addEventListener("click", () => {
    const st = readURL(); let f = st.f;
    if ("f" in c.dataset) f = f.filter(x => x !== "bom" && x !== "ruim").concat(c.dataset.f ? [c.dataset.f] : []);
    else f = f.includes(c.dataset.c) ? f.filter(x => x !== c.dataset.c) : f.filter(x => x !== "br" && x !== "intl").concat(c.dataset.c);
    writeURL({ q: st.q ?? "", f, p: st.p }); route();
  }));
  $("#pageSel").addEventListener("change", e => { const st = readURL(); writeURL({ q: st.q ?? "", f: st.f, p: e.target.value }); route(); });
  $("#grid").addEventListener("click", e => { const c = e.target.closest(".cell"); if (c) openModal(+c.dataset.i); });
  $("#mSim").addEventListener("click", e => { const b = e.target.closest("button"); if (b) openModal(+b.dataset.i); });
  const m = $("#modal");
  $("#mClose").addEventListener("click", closeModal);
  $("#mPrev").addEventListener("click", () => nav(-1));
  $("#mNext").addEventListener("click", () => nav(1));
  m.addEventListener("click", e => { if (e.target === m) closeModal(); });
  m.addEventListener("close", () => { const st = readURL(); if (st.id) writeURL({ ...st, id: "" }, false); });
  m.addEventListener("keydown", e => { if (e.key === "ArrowLeft") nav(-1); else if (e.key === "ArrowRight") nav(1); });
  $$(".semCb").forEach(cb => cb.addEventListener("change", async () => {
    setSemPref(cb.checked);
    if (cb.checked) { if (await loadSem()) route(); }
    else { S.sem = null; S.semLoading = null; semStatus(""); route(); }
  }));
  // qualidade
  document.addEventListener("click", e => {
    const a = e.target.closest("a[data-lista], #pStats a[data-page]"); if (!a || e.ctrlKey || e.metaKey || e.shiftKey) return;
    e.preventDefault(); const st = readURL();
    writeURL({ lista: a.dataset.lista || "ranking", f: st.f.filter(x => x === "br" || x === "intl"), p: a.dataset.page ?? (st.lista ? st.p : ""), o: "" }); route();
  });
  $$(".chip[data-qc]").forEach(c => c.addEventListener("click", () => { const st = readURL(); const f = st.f.includes(c.dataset.qc) ? [] : [c.dataset.qc]; writeURL({ ...st, f, id: "" }); route(); }));
  $("#qPageSel").addEventListener("change", e => { const st = readURL(); writeURL({ ...st, p: e.target.value, id: "" }); route(); });
  $("#qSort").addEventListener("click", () => { const st = readURL(); const asc = st.o ? st.o === "asc" : st.lista === "ruins"; writeURL({ ...st, o: asc ? "desc" : "asc", id: "" }); route(); });
  $("#qMore").addEventListener("click", qMore);
  $("#qGrid").addEventListener("click", e => { const c = e.target.closest(".cell"); if (c) openModal(+c.dataset.i); });
  $("#qRank").addEventListener("click", e => { const li = e.target.closest("li"); if (li) openModal(+li.dataset.i); });
  $("#qRank").addEventListener("keydown", e => { const li = e.target.closest("li"); if (li && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); openModal(+li.dataset.i); } });
  window.addEventListener("popstate", route);
  try { await load(); } catch (e) { console.error(e); $("#stats").textContent = "Não foi possível carregar o índice de mapas."; }
  let pref = false; try { pref = localStorage.getItem("mapbot.sem") === "1"; } catch {}
  setSemPref(pref);
  await route();
  if (pref) loadSem().then(ok => ok && !$("#results").hidden && route());
}
init();

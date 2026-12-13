// Utilidades de texto: normalização sem acento, tokens, distância de edição, sugestões.
export const norm = s => (s || "").normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase();
const STOP = new Set("a o as os de da do das dos e em no na nos nas um uma por para com the of in and by on to for map maps mapa mapas".split(" "));
export const tokens = s => norm(s).split(/[^a-z0-9]+/).filter(Boolean);
export const keyTokens = s => { const t = tokens(s); const k = t.filter(x => !STOP.has(x) && x.length > 1); return k.length ? k : t; };
export function lev(a, b, max = 3) {
  if (Math.abs(a.length - b.length) > max) return max + 1;
  let pp = null, prev = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    const cur = [i]; let m = i;
    for (let j = 1; j <= b.length; j++) { cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1)); if (pp && i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) cur[j] = Math.min(cur[j], pp[j - 2] + 1); m = Math.min(m, cur[j]); }
    if (m > max) return max + 1; pp = prev; prev = cur;
  }
  return prev[b.length];
}
const tol = t => (t.length >= 8 ? 2 : t.length >= 4 ? 1 : 0);
// t (do usuário) casa com a palavra w? isPrefix: última palavra ainda sendo digitada.
export function wordMatch(t, w, isPrefix) {
  if (w === t || (isPrefix && w.startsWith(t))) return 2;
  const k = tol(t); if (!k) return 0;
  if (lev(t, w, k) <= k || (isPrefix && w.length > t.length && lev(t, w.slice(0, t.length), k) <= k)) return 1;
  return 0;
}
// Index de sugestões: [{q,n,nq,words}]
export const prepSuggest = list => list.map((s, j) => ({ ...s, j, nq: norm(s.q), words: tokens(s.q) }));
// Retorna [{s, tier, hl:[ini,fim] no texto normalizado a destacar]}].
export function suggest(idx, query, max = 8) {
  const q = norm(query).replace(/\s+/g, " ").trimStart();
  if (!q.trim()) return [...idx].sort((a, b) => b.n - a.n).slice(0, max).map(s => ({ s, tier: 0, hl: [0, s.nq.length] }));
  const qt = tokens(q), endsSpace = /\s$/.test(q), out = [];
  for (const s of idx) {
    let tier = 0, hl = null;
    if (s.nq.startsWith(q.trimEnd())) { tier = 5; hl = [q.trimEnd().length, s.nq.length]; }
    else {
      const pos = s.nq.indexOf(" " + q.trimEnd());
      if (pos >= 0) { tier = 4; hl = [0, s.nq.length]; }
      else if (qt.length) {
        let sum = 0, ok = true;
        qt.forEach((t, i) => { const last = i === qt.length - 1 && !endsSpace; let b = 0; for (const w of s.words) b = Math.max(b, wordMatch(t, w, last)); const st = STOP.has(t) || t.length < 2; if (!b && !st) ok = false; if (!st) sum += b; });
        if (ok && sum > 0) { tier = sum >= 2 * qt.length ? 3 : 2; hl = [0, s.nq.length]; }
        else if (s.nq.includes(q.trim()) && q.trim().length >= 3) { tier = 1; hl = [0, s.nq.length]; }
      }
    }
    if (tier) out.push({ s, tier, hl });
  }
  out.sort((a, b) => b.tier - a.tier || b.s.n - a.s.n || a.s.q.length - b.s.q.length);
  return out.slice(0, max);
}
// Sugestão mais próxima para "Você quis dizer" e para vetor do tier A: [{s,score}]
export function closest(idx, query, k = 3) {
  const qt = keyTokens(query); if (!qt.length) return [];
  const r = [];
  for (const s of idx) {
    let sc = 0; for (const t of qt) { let b = 0; for (const w of s.words) b = Math.max(b, wordMatch(t, w, false)); sc += b; }
    if (sc) r.push({ s, score: sc / (2 * Math.max(qt.length, keyTokens(s.q).length)) });
  }
  return r.sort((a, b) => b.score - a.score || b.s.n - a.s.n).slice(0, k);
}

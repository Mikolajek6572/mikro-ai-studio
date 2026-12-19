/* MIKRO AI – silnik w przeglądarce: tokenizer (char/word/BPE) + Transformer (int8/f32) + próbkowanie.
   Ten sam model co w aplikacji MIKRO AI STUDIO – liczy się lokalnie u odwiedzającego, bez serwera.
   Działa w Web Workerze (importScripts) i w Node (require) – do testów zgodności z PyTorch. */
(function (root) {
  "use strict";
  const PAD = 0, UNK = 1, BOS = 2, EOS = 3;
  const SPECIALS = ["<PAD>", "<UNK>", "<BOS>", "<EOS>"];
  // ten sam podział co w Pythonie: litery, liczby po 3 cyfry, interpunkcja, białe znaki
  const PRETOKEN = / ?[\p{L}\p{Nl}\p{No}]+| ?\p{Nd}{1,3}| ?(?:[^\s\p{L}\p{N}_]|_)+|\s+(?!\S)|\s+/gu;

  const normalize = t => t.normalize("NFC").replace(/\r\n/g, "\n").replace(/\r/g, "\n");

  class Tokenizer {
    constructor(d) {
      if (d.format !== "mikro-tokenizer-1") throw new Error("Zły format tokenizera");
      this.kind = d.kind;
      this.vocab = d.vocab;
      this.stoi = new Map(d.vocab.map((t, i) => [t, i]));
      this.ranks = new Map((d.merges || []).map((m, i) => [m[0] + "\u0000" + m[1], i]));
      this.cache = new Map();
    }
    pretokenize(text) { return normalize(text).match(PRETOKEN) || []; }
    bpeWord(word) {
      const c = this.cache.get(word);
      if (c) return c;
      let parts = Array.from(word);
      while (parts.length > 1) {
        let best = Infinity, k = -1;
        for (let i = 0; i < parts.length - 1; i++) {
          const r = this.ranks.get(parts[i] + "\u0000" + parts[i + 1]);
          if (r !== undefined && r < best) { best = r; k = i; }
        }
        if (k < 0) break;
        parts.splice(k, 2, parts[k] + parts[k + 1]);
      }
      const ids = parts.map(p => this.stoi.has(p) ? this.stoi.get(p) : UNK);
      if (this.cache.size < 100000) this.cache.set(word, ids);
      return ids;
    }
    encode(text, addBos = false) {
      const ids = addBos ? [BOS] : [];
      if (this.kind === "char") {
        for (const ch of normalize(text)) ids.push(this.stoi.has(ch) ? this.stoi.get(ch) : UNK);
      } else if (this.kind === "word") {
        for (const pt of this.pretokenize(text)) {
          if (this.stoi.has(pt)) ids.push(this.stoi.get(pt));
          else for (const ch of pt) ids.push(this.stoi.has(ch) ? this.stoi.get(ch) : UNK);
        }
      } else {
        for (const pt of this.pretokenize(text)) for (const id of this.bpeWord(pt)) ids.push(id);
      }
      return ids;
    }
    decode(ids) {
      let s = "";
      for (const i of ids) {
        const t = this.vocab[i];
        if (t === undefined) continue;
        if (SPECIALS.includes(t)) { if (t === "<UNK>") s += "\ufffd"; continue; }
        s += t;
      }
      return s;
    }
  }

  // ---------------------------------------------------------------- matematyka
  function erf(x) { // Abramowitz-Stegun 7.1.26 (błąd < 1.5e-7)
    const s = x < 0 ? -1 : 1; x = Math.abs(x);
    const t = 1 / (1 + 0.3275911 * x);
    const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
    return s * y;
  }
  const gelu = x => 0.5 * x * (1 + erf(x / Math.SQRT2));

  function layerNorm(x, w, b, out) {
    const n = x.length; let m = 0, v = 0;
    for (let i = 0; i < n; i++) m += x[i];
    m /= n;
    for (let i = 0; i < n; i++) { const d = x[i] - m; v += d * d; }
    const inv = 1 / Math.sqrt(v / n + 1e-5);
    for (let i = 0; i < n; i++) out[i] = (x[i] - m) * inv * w[i] + b[i];
    return out;
  }

  // macierz [rows x cols]: int8 + skala per wiersz albo f32
  function matvec(W, x, out, bias) {
    const { rows, cols, q, f, scale } = W;
    if (q) {
      for (let r = 0; r < rows; r++) {
        let s = 0; const base = r * cols;
        for (let j = 0; j < cols; j++) s += q[base + j] * x[j];
        out[r] = s * scale[r] + (bias ? bias[r] : 0);
      }
    } else {
      for (let r = 0; r < rows; r++) {
        let s = 0; const base = r * cols;
        for (let j = 0; j < cols; j++) s += f[base + j] * x[j];
        out[r] = s + (bias ? bias[r] : 0);
      }
    }
    return out;
  }
  function rowOf(W, r, out) {
    const { cols, q, f, scale } = W; const base = r * cols;
    if (q) { const s = scale[r]; for (let j = 0; j < cols; j++) out[j] = q[base + j] * s; }
    else for (let j = 0; j < cols; j++) out[j] = f[base + j];
    return out;
  }

  // ---------------------------------------------------------------- model
  class Model {
    constructor(manifest, buffers) {
      this.m = manifest;
      const a = manifest.arch;
      this.C = a.d_model; this.H = a.n_heads; this.hd = a.d_model / a.n_heads; this.L = a.n_layers;
      this.ctx = a.ctx_len; this.V = manifest.n_vocab; this.ff = a.d_ff; this.rope = a.pos_encoding === "rope";
      const T = {};
      for (const t of manifest.tensors) {
        const [fi, off] = t.data, buf = buffers[fi], n = t.shape.reduce((p, c) => p * c, 1);
        const e = { rows: t.shape[0], cols: t.shape.length > 1 ? t.shape[1] : 1 };
        if (t.dtype === "i8") {
          e.q = new Int8Array(buf, off, n);
          e.scale = new Float32Array(buffers[t.scale[0]], t.scale[1], t.shape[0]);
        } else e.f = new Float32Array(buf, off, n);
        T[t.name] = e;
      }
      const g = n => { if (!T[n]) throw new Error("Brak tensora " + n); return T[n]; };
      const vec = n => g(n).f || Float32Array.from(g(n).q);
      this.emb = g("tok_emb.weight");
      this.head = T["head.weight"] || this.emb;
      this.pos = this.rope ? null : g("pos_emb.weight");
      this.blocks = [];
      for (let i = 0; i < this.L; i++) {
        const p = `blocks.${i}.`;
        this.blocks.push({
          ln1w: vec(p + "ln1.weight"), ln1b: vec(p + "ln1.bias"), ln2w: vec(p + "ln2.weight"), ln2b: vec(p + "ln2.bias"),
          qkv: g(p + "attn.qkv.weight"), qkvb: vec(p + "attn.qkv.bias"),
          proj: g(p + "attn.proj.weight"), projb: vec(p + "attn.proj.bias"),
          fc: g(p + "ff.fc.weight"), fcb: vec(p + "ff.fc.bias"), fp: g(p + "ff.proj.weight"), fpb: vec(p + "ff.proj.bias"),
        });
      }
      this.lnfw = vec("ln_f.weight"); this.lnfb = vec("ln_f.bias");
      // RoPE: cos/sin dla par (0,1),(2,3)... jak w PyTorch
      const half = this.hd / 2;
      this.inv = new Float64Array(half);
      for (let i = 0; i < half; i++) this.inv[i] = 1 / Math.pow(10000, (2 * i) / this.hd);
      // bufory robocze
      const C = this.C;
      this.x = new Float32Array(C); this.h = new Float32Array(C); this.qkvo = new Float32Array(3 * C);
      this.y = new Float32Array(C); this.o = new Float32Array(C); this.f1 = new Float32Array(this.ff);
      this.att = new Float32Array(this.ctx); this.logits = new Float32Array(this.V);
      this.reset();
    }
    reset() {
      this.K = this.blocks.map(() => new Float32Array(this.ctx * this.C));
      this.Vc = this.blocks.map(() => new Float32Array(this.ctx * this.C));
      this.n = 0;
    }
    applyRope(v, off, pos) {
      for (let h = 0; h < this.H; h++) {
        const b = off + h * this.hd;
        for (let i = 0; i < this.hd / 2; i++) {
          const ang = pos * this.inv[i], c = Math.cos(ang), s = Math.sin(ang);
          const x1 = v[b + 2 * i], x2 = v[b + 2 * i + 1];
          v[b + 2 * i] = x1 * c - x2 * s; v[b + 2 * i + 1] = x1 * s + x2 * c;
        }
      }
    }
    // jeden token -> logity (cache KV rośnie o 1)
    step(tid, wantLogits = true) {
      const C = this.C, pos = this.n, hd = this.hd, x = this.x;
      if (pos >= this.ctx) throw new Error("Kontekst pełny");
      rowOf(this.emb, tid, x);
      if (this.pos) { const p = rowOf(this.pos, pos, this.h); for (let i = 0; i < C; i++) x[i] += p[i]; }
      const sc = 1 / Math.sqrt(hd);
      for (let l = 0; l < this.L; l++) {
        const B = this.blocks[l], K = this.K[l], Vc = this.Vc[l];
        layerNorm(x, B.ln1w, B.ln1b, this.h);
        matvec(B.qkv, this.h, this.qkvo, B.qkvb);
        if (this.rope) { this.applyRope(this.qkvo, 0, pos); this.applyRope(this.qkvo, C, pos); }
        K.set(this.qkvo.subarray(C, 2 * C), pos * C);
        Vc.set(this.qkvo.subarray(2 * C, 3 * C), pos * C);
        const y = this.y.fill(0), att = this.att;
        for (let h = 0; h < this.H; h++) {
          const qo = h * hd; let mx = -Infinity;
          for (let t = 0; t <= pos; t++) {
            let s = 0; const ko = t * C + qo;
            for (let i = 0; i < hd; i++) s += this.qkvo[qo + i] * K[ko + i];
            s *= sc; att[t] = s; if (s > mx) mx = s;
          }
          let sum = 0;
          for (let t = 0; t <= pos; t++) { att[t] = Math.exp(att[t] - mx); sum += att[t]; }
          for (let t = 0; t <= pos; t++) {
            const w = att[t] / sum, vo = t * C + qo;
            for (let i = 0; i < hd; i++) y[qo + i] += w * Vc[vo + i];
          }
        }
        matvec(B.proj, y, this.o, B.projb);
        for (let i = 0; i < C; i++) x[i] += this.o[i];
        layerNorm(x, B.ln2w, B.ln2b, this.h);
        matvec(B.fc, this.h, this.f1, B.fcb);
        for (let i = 0; i < this.ff; i++) this.f1[i] = gelu(this.f1[i]);
        matvec(B.fp, this.f1, this.o, B.fpb);
        for (let i = 0; i < C; i++) x[i] += this.o[i];
      }
      this.n++;
      if (!wantLogits) return null;
      layerNorm(x, this.lnfw, this.lnfb, this.h);
      const head = { rows: this.V, cols: C, q: this.head.q, f: this.head.f, scale: this.head.scale };
      return matvec(head, this.h, this.logits, null);
    }
  }

  // ---------------------------------------------------------------- próbkowanie (jak generation/generator.py)
  function sample(logitsIn, p, recent, rnd = Math.random) {
    const V = logitsIn.length, lg = Float64Array.from(logitsIn);
    lg[PAD] = lg[BOS] = lg[UNK] = -Infinity;
    if (p.repetition_penalty > 1 && recent.length)
      for (const i of new Set(recent)) lg[i] = lg[i] > 0 ? lg[i] / p.repetition_penalty : lg[i] * p.repetition_penalty;
    const softmax = a => { let m = -Infinity; for (const v of a) if (v > m) m = v; let s = 0; const o = new Float64Array(a.length);
      for (let i = 0; i < a.length; i++) { o[i] = Math.exp(a[i] - m); s += o[i]; } for (let i = 0; i < a.length; i++) o[i] /= s; return o; };
    const base = softmax(lg);
    if (p.temperature <= 1e-5) { let b = 0; for (let i = 1; i < V; i++) if (lg[i] > lg[b]) b = i; return [b, base[b]]; }
    for (let i = 0; i < V; i++) lg[i] /= p.temperature;
    if (p.top_k && p.top_k < V) {
      const kth = Array.from(lg).sort((a, b) => b - a)[p.top_k - 1];
      for (let i = 0; i < V; i++) if (lg[i] < kth) lg[i] = -Infinity;
    }
    let pr = softmax(lg);
    if (p.top_p < 1) {
      const idx = Array.from(pr.keys()).sort((a, b) => pr[b] - pr[a]);
      let cum = 0; const keep = new Float64Array(V);
      for (const i of idx) { if (cum > p.top_p) break; keep[i] = pr[i]; cum += pr[i]; }
      let s = 0; for (const v of keep) s += v; for (let i = 0; i < V; i++) keep[i] /= s; pr = keep;
    }
    let r = rnd(), acc = 0;
    for (let i = 0; i < V; i++) { acc += pr[i]; if (r < acc) return [i, base[i]]; }
    for (let i = V - 1; i >= 0; i--) if (pr[i] > 0) return [i, base[i]];
    return [EOS, 0];
  }

  const USER = "Użytkownik:", BOT = "MIKRO:";
  const STOPS = ["\nUżytkownik:", "\nUzytkownik:", "Użytkownik:"];
  function buildPrompt(history, msg, maxChars = 4000) {
    const parts = history.map(m => `${m.role === "user" ? USER : BOT} ${m.text.trim()}`);
    parts.push(`${USER} ${msg.trim()}`);
    return (parts.join("\n") + `\n${BOT}`).slice(-maxChars);
  }

  /* Generowanie (async – oddaje sterowanie co token, żeby dało się zatrzymać).
     onPiece({text, replaceAll}) ; zwraca {text, used, reason}; used = przetworzone tokeny (prompt + odpowiedź). */
  async function generate(model, tok, prompt, p, { onPiece = () => {}, shouldStop = () => false, budget = Infinity } = {}) {
    const ctx = model.ctx;
    let ids = tok.encode(prompt, true);
    const keep = Math.max(ctx - Math.min(p.max_tokens, Math.floor(ctx / 2)), 1);
    ids = ids.slice(-keep);
    let used = 0, out = [], text = "", reason = "max_tokens";
    model.reset();
    let logits = null;
    for (let i = 0; i < ids.length; i++) {
      if (used >= budget) return { text, used, reason: "limit" };
      logits = model.step(ids[i], i === ids.length - 1); used++;
      if (i % 8 === 7) { await new Promise(r => setTimeout(r, 0)); if (shouldStop()) return { text, used, reason: "stopped" }; }
    }
    for (let n = 0; n < p.max_tokens; n++) {
      if (shouldStop()) { reason = "stopped"; break; }
      if (used >= budget) { reason = "limit"; break; }
      const [tid] = sample(logits, p, ids.concat(out).slice(-64));
      if (tid === EOS) { reason = "eos"; break; }
      out.push(tid);
      const nt = tok.decode(out), piece = nt.slice(text.length);
      text = nt;
      const hit = STOPS.find(s => text.includes(s));
      if (hit) { text = text.slice(0, text.indexOf(hit)); onPiece({ replaceAll: text }); reason = "stop_string"; break; }
      onPiece({ text: piece });
      if (model.n + 1 > ctx) { // kontekst pełny – przelicz okno od nowa
        const win = ids.concat(out).slice(-Math.floor(ctx / 2));
        model.reset();
        for (let i = 0; i < win.length; i++) { logits = model.step(win[i], i === win.length - 1); used++; }
      } else { logits = model.step(tid); used++; }
      await new Promise(r => setTimeout(r, 0));
    }
    return { text, used, reason };
  }

  // wczytanie z sieci (fetch) z postępem
  async function loadModel(base, onProgress = () => {}) {
    const get = async (u, type) => { const r = await fetch(u); if (!r.ok) throw new Error(`${u}: HTTP ${r.status}`); return type === "json" ? r.json() : r; };
    const manifest = await get(base + "manifest.json", "json");
    const tok = new Tokenizer(await get(base + "tokenizer.json", "json"));
    const total = manifest.bytes; let done = 0; const bufs = [];
    for (const f of manifest.files) {
      const r = await get(base + f.file);
      const reader = r.body && r.body.getReader ? r.body.getReader() : null;
      if (!reader) { bufs.push(await r.arrayBuffer()); done += f.bytes; onProgress(done / total); continue; }
      const buf = new Uint8Array(f.bytes); let off = 0;
      for (;;) { const { done: d, value } = await reader.read(); if (d) break; buf.set(value, off); off += value.length; onProgress((done + off) / total); }
      done += f.bytes; bufs.push(buf.buffer);
    }
    return { manifest, tok, model: new Model(manifest, bufs) };
  }

  const api = { Tokenizer, Model, sample, generate, buildPrompt, loadModel, normalize, PAD, UNK, BOS, EOS };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.MikroEngine = api;
})(typeof self !== "undefined" ? self : this);

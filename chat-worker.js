/* Web Worker zakładki „Rozmawiaj” – model liczy się tu, żeby strona się nie zacinała. */
importScripts("mikro-engine.js");
let cur = null, stop = false;

onmessage = async ({ data: m }) => {
  try {
    if (m.type === "load") {
      if (cur && cur.id === m.id) return postMessage({ type: "loaded", id: m.id, info: cur.info });
      cur = null;
      const r = await MikroEngine.loadModel(m.base, f => postMessage({ type: "progress", frac: f }));
      cur = { id: m.id, ...r, info: { name: r.manifest.name, params: r.manifest.params, ctx: r.manifest.arch.ctx_len } };
      postMessage({ type: "loaded", id: m.id, info: cur.info });
    } else if (m.type === "generate") {
      if (!cur) throw new Error("Model nie jest wczytany.");
      stop = false;
      const prompt = MikroEngine.buildPrompt(m.history, m.text);
      const res = await MikroEngine.generate(cur.model, cur.tok, prompt, m.params, {
        onPiece: p => postMessage({ type: "piece", ...p }),
        shouldStop: () => stop,
        budget: m.budget,
      });
      postMessage({ type: "done", ...res });
    } else if (m.type === "stop") {
      stop = true;
    }
  } catch (e) {
    postMessage({ type: "error", message: String(e && e.message || e) });
  }
};

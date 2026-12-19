/* Zakładka „Rozmawiaj”: wybór modelu, rozmowa, limit 1,2 mln tokenów na osobę (w tej przeglądarce). */
(function () {
  "use strict";
  const LIMIT = 1200000, KEY = "mikroai_tokens_used";
  const $ = id => document.getElementById(id);
  const box = $("talk-log"), input = $("talk-input"), send = $("talk-send"), sel = $("talk-model");
  const loadBtn = $("talk-load"), status = $("talk-status"), bar = $("talk-load-bar");
  if (!box) return;
  const esc = s => String(s).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
  const fmt = n => n.toLocaleString("pl-PL");
  const mb = b => (b / 1048576).toFixed(b < 10485760 ? 1 : 0) + " MB";

  let models = [], loaded = null, busy = false, history = [], worker = null, botEl = null, botText = "";
  const used = () => Math.max(0, parseInt(localStorage.getItem(KEY) || "0", 10) || 0);
  const addUsed = n => localStorage.setItem(KEY, String(used() + n));
  function showUsage() {
    const u = Math.min(used(), LIMIT), left = LIMIT - u;
    $("talk-used").textContent = fmt(u);
    $("talk-left").textContent = fmt(left);
    $("talk-usage-fill").style.width = (100 * u / LIMIT) + "%";
    if (left <= 0) { input.disabled = send.disabled = true; input.placeholder = "Wykorzystano limit 1 200 000 tokenów."; }
  }
  function setStatus(t, cls = "") { status.textContent = t; status.className = "talk-status " + cls; }
  function bubble(role, text, extra = "") {
    const d = document.createElement("div");
    d.className = "bubble " + (role === "user" ? "u" : "b");
    d.innerHTML = esc(text) + extra;
    box.appendChild(d); box.scrollTop = box.scrollHeight;
    return d;
  }
  function syncButtons() {
    const can = loaded && loaded === sel.value && !busy && used() < LIMIT;
    send.textContent = busy ? "Stop" : "Wyślij";
    send.disabled = !(busy || can);
    input.disabled = !can && !busy;
    loadBtn.disabled = busy || !sel.value || loaded === sel.value;
  }
  function getWorker() {
    if (worker) return worker;
    worker = new Worker("chat-worker.js");
    worker.onmessage = ({ data: m }) => {
      if (m.type === "progress") { bar.style.width = (m.frac * 100).toFixed(1) + "%"; setStatus("Pobieranie modelu… " + Math.round(m.frac * 100) + "%"); }
      else if (m.type === "loaded") {
        loaded = m.id; bar.style.width = "100%"; busy = false;
        setStatus(`Gotowy: ${m.info.name} · ${fmt(m.info.params)} parametrów · liczy się w Twojej przeglądarce`, "ok");
        history = []; box.innerHTML = ""; bubble("bot", "Cześć! Jestem modelem MIKRO AI wytrenowanym od zera. Napisz coś.");
        syncButtons(); input.focus();
      } else if (m.type === "piece") {
        botText = m.replaceAll !== undefined ? m.replaceAll : botText + m.text;
        botEl.textContent = botText || "…"; box.scrollTop = box.scrollHeight;
      } else if (m.type === "done") {
        addUsed(m.used); showUsage();
        const t = botText.trim() || "(model nic nie odpowiedział)";
        botEl.textContent = t;
        const small = document.createElement("small");
        small.textContent = `${fmt(m.used)} tokenów` + (m.reason === "limit" ? " · koniec limitu" : m.reason === "stopped" ? " · zatrzymano" : "");
        botEl.appendChild(small);
        history.push({ role: "bot", text: botText.trim() });
        history = history.slice(-8);
        busy = false; syncButtons(); input.focus();
      } else if (m.type === "error") {
        busy = false; setStatus("Błąd: " + m.message, "err"); syncButtons();
      }
    };
    return worker;
  }
  function load() {
    const m = models.find(x => x.id === sel.value); if (!m) return;
    busy = true; loaded = null; bar.style.width = "0%"; syncButtons();
    setStatus(`Pobieranie modelu ${m.name} (${mb(m.bytes)})…`);
    getWorker().postMessage({ type: "load", id: m.id, base: `models/${m.id}/` });
  }
  function talk() {
    if (busy) { worker && worker.postMessage({ type: "stop" }); return; }
    const text = input.value.trim(); if (!text || !loaded) return;
    const left = LIMIT - used(); if (left <= 0) return showUsage();
    input.value = ""; bubble("user", text);
    botText = ""; botEl = bubble("bot", "", '<span class="typing"><span></span><span></span><span></span></span>');
    busy = true; syncButtons();
    worker.postMessage({ type: "generate", text, history: history.slice(), budget: left,
      params: { temperature: parseFloat($("talk-temp").value), top_k: 40, top_p: 0.92,
                max_tokens: parseInt($("talk-max").value, 10), repetition_penalty: 1.1 } });
    history.push({ role: "user", text });
  }
  send.addEventListener("click", talk);
  input.addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); talk(); } });
  loadBtn.addEventListener("click", load);
  sel.addEventListener("change", () => {
    const m = models.find(x => x.id === sel.value);
    $("talk-model-info").textContent = m ? `${fmt(m.params)} parametrów · ${m.layers} warstw · kontekst ${m.ctx_len} · do pobrania ${mb(m.bytes)}` : "";
    syncButtons();
  });
  $("talk-temp").addEventListener("input", e => $("talk-temp-v").textContent = (+e.target.value).toFixed(2));

  showUsage();
  fetch("models/index.json", { cache: "no-store" }).then(r => r.ok ? r.json() : null).then(d => {
    models = (d && d.models) || [];
    if (!models.length) { setStatus("Nie opublikowano jeszcze żadnego modelu do rozmowy."); sel.disabled = true; return syncButtons(); }
    sel.innerHTML = models.map(m => `<option value="${esc(m.id)}">${esc(m.icon || "🧠")} ${esc(m.name)} (v${esc(m.version)})</option>`).join("");
    sel.dispatchEvent(new Event("change"));
    setStatus("Wybierz model i kliknij „Wczytaj model”.");
  }).catch(() => setStatus("Nie udało się pobrać listy modeli.", "err"));
})();

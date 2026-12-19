// MIKRO AI - strona: animacje, podglad DEMO i dane z data/status.json (eksport z aplikacji).
(() => {
  document.getElementById("year").textContent = new Date().getFullYear();

  // --- pojawianie sie sekcji
  const io = new IntersectionObserver(es => es.forEach(e => e.isIntersecting && e.target.classList.add("in")), {threshold: .12});
  document.querySelectorAll(".reveal").forEach(el => io.observe(el));
  document.querySelectorAll(".nav nav a").forEach(a => a.addEventListener("click", () => document.body.classList.remove("menu-open")));

  // --- animowana siec neuronowa w tle
  const cv = document.getElementById("net"), ctx = cv.getContext("2d");
  let W, H, pts = [];
  const resize = () => {
    W = cv.width = cv.offsetWidth * devicePixelRatio; H = cv.height = cv.offsetHeight * devicePixelRatio;
    const n = Math.min(90, Math.floor(W * H / 26000));
    pts = Array.from({length: n}, () => ({x: Math.random() * W, y: Math.random() * H, vx: (Math.random() - .5) * .35, vy: (Math.random() - .5) * .35}));
  };
  resize(); addEventListener("resize", resize);
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const draw = () => {
    ctx.clearRect(0, 0, W, H);
    const R = 150 * devicePixelRatio;
    for (const p of pts) { p.x += p.vx; p.y += p.vy; if (p.x < 0 || p.x > W) p.vx *= -1; if (p.y < 0 || p.y > H) p.vy *= -1; }
    for (let i = 0; i < pts.length; i++) for (let j = i + 1; j < pts.length; j++) {
      const a = pts[i], b = pts[j], d = Math.hypot(a.x - b.x, a.y - b.y);
      if (d < R) { ctx.strokeStyle = `rgba(61,220,132,${(1 - d / R) * .35})`; ctx.lineWidth = devicePixelRatio; ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke(); }
    }
    ctx.fillStyle = "#3ddc84";
    for (const p of pts) { ctx.beginPath(); ctx.arc(p.x, p.y, 2.2 * devicePixelRatio, 0, 7); ctx.fill(); }
    if (!reduce) requestAnimationFrame(draw);
  };
  draw();

  // --- podglad aplikacji (DEMO, przykladowe dane)
  const btns = document.querySelectorAll(".app-side button");
  btns.forEach(b => b.addEventListener("click", () => {
    btns.forEach(x => x.classList.toggle("on", x === b));
    document.querySelectorAll(".screen").forEach(s => s.classList.toggle("on", s.id === "s-" + b.dataset.s));
    if (b.dataset.s === "train") demoTrain();
  }));
  let tTimer;
  function demoTrain() {
    clearInterval(tTimer);
    let step = 0; const pts = [];
    tTimer = setInterval(() => {
      step += 6; const loss = 1.8 + 6.7 * Math.exp(-step / 38) + Math.random() * .05;
      pts.push(`${step},${80 - (loss - 1.5) * 9}`);
      document.getElementById("d-step").textContent = `${step}/300`;
      document.getElementById("d-loss").textContent = loss.toFixed(2);
      document.getElementById("d-tok").textContent = (step * 2048).toLocaleString("pl");
      document.getElementById("d-eta").textContent = `${Math.max(0, Math.round((300 - step) * .14))} s`;
      document.getElementById("d-prog").style.width = (step / 3) + "%";
      document.getElementById("d-pct").textContent = Math.round(step / 3) + "%";
      document.getElementById("d-line").setAttribute("points", pts.join(" "));
      if (step >= 300) clearInterval(tTimer);
    }, 120);
  }
  // suwak mocy - te same wzory co w aplikacji (config/model_config.py)
  const labels = [[10, "Bardzo słaby model edukacyjny"], [20, "Podstawowy model eksperymentalny"], [30, "Mały model językowy"],
    [40, "Rozwijany model z większym kontekstem"], [50, "Średniozaawansowany model"], [60, "Rozbudowany model"],
    [70, "Mocny model eksperymentalny"], [80, "Bardzo rozbudowany model"], [90, "Zaawansowany model"], [100, "Maksymalna konfiguracja systemu"]];
  const pw = document.getElementById("pw");
  const fmt = n => n >= 1e6 ? (n / 1e6).toFixed(2) + "M" : (n / 1e3).toFixed(0) + "K";
  const upd = () => {
    const P = +pw.value, p = P / 100, d = 64 * (1 + Math.round(Math.pow(p, .9) * 11)), L = Math.max(1, Math.round(1 + p * 11));
    const ctxl = 64 * Math.pow(2, Math.round(p * 4)), V = Math.round((2000 + p * 30000) / 500) * 500, ff = 4 * d;
    const params = V * d + L * (d * 3 * d + 3 * d + d * d + d + d * ff + ff + ff * d + d + 4 * d) + 2 * d;
    document.getElementById("pw-v").textContent = P + "%";
    document.getElementById("pw-d").textContent = labels.find(l => P <= l[0])[1] + " – procent to rozmiar, nie gwarancja inteligencji.";
    document.getElementById("pw-l").textContent = L; document.getElementById("pw-e").textContent = d;
    document.getElementById("pw-c").textContent = ctxl; document.getElementById("pw-p").textContent = fmt(params);
  };
  pw.addEventListener("input", upd); upd();
  const bars = document.getElementById("g-bars");
  for (let i = 0; i < 40; i++) bars.appendChild(document.createElement("i"));
  setInterval(() => {
    let last = 0;
    bars.querySelectorAll("i").forEach(b => { last = 40 + Math.random() * 55; b.style.height = last + "%"; });
    document.getElementById("g-u").textContent = Math.round(last) + "%";
  }, 1200);

  // --- prawdziwe dane (opcjonalnie) z data/status.json
  const fmtN = n => n == null ? "–" : n >= 1e9 ? (n / 1e9).toFixed(2) + " mld" : n >= 1e6 ? (n / 1e6).toFixed(2) + " mln" : n >= 1e3 ? (n / 1e3).toFixed(1) + " tys." : String(n);
  const esc = s => String(s).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
  fetch("data/status.json", {cache: "no-store"}).then(r => r.ok ? r.json() : null).then(s => {
    if (!s || s.progress == null) {
      document.getElementById("dev-pct").textContent = "brak danych";
      document.getElementById("dev-note").textContent = "Postęp nie został jeszcze opublikowany z aplikacji (synchronizacja jest domyślnie wyłączona).";
      return;
    }
    const p = Math.max(0, Math.min(100, s.progress));
    document.getElementById("dev-pct").textContent = p + "%";
    setTimeout(() => document.getElementById("dev-fill").style.width = p + "%", 300);
    const f = Math.round(p / 5);
    document.getElementById("dev-ascii").textContent = "[" + "█".repeat(f) + "░".repeat(20 - f) + "] " + p + "%";
    if (s.milestones) document.getElementById("milestones").innerHTML = s.milestones.map(m =>
      `<li class="${m.done ? "done" : ""}">${m.done ? "✅" : "⬜"} ${esc(m.name)}</li>`).join("");
    const models = s.models || [];
    if (models.length) document.getElementById("models").innerHTML = models.map(m => {
      const st = m.stats || {};
      const sk = st.skills_total ? Math.round(100 * st.skills_confirmed / st.skills_total) : 0;
      return `<div class="card model-card"><div class="ic">${esc(m.icon || "🧠")}</div><h3>${esc(m.name || "model")}</h3>
        <p class="muted">wersja ${esc(m.version || "–")}${m.updated ? " · " + esc(m.updated.slice(0, 10)) : ""}</p>
        <p>${st.params ? fmtN(st.params) + " parametrów · " + st.layers + " warstw · kontekst " + st.ctx_len : ""}</p>
        <p class="muted">${st.steps != null ? "kroki: " + fmtN(st.steps) + " · tokeny: " + fmtN(st.tokens) : ""}
        ${st.best_val_loss != null ? " · best val loss " + st.best_val_loss.toFixed(3) : ""}</p>
        ${st.skills_total ? `<div class="bar"><i style="width:${sk}%"></i></div><small class="muted">umiejętności potwierdzone: ${st.skills_confirmed}/${st.skills_total}</small>` : ""}</div>`;
    }).join("");
    document.getElementById("st-models").textContent = models.length;
    const sum = k => models.reduce((a, m) => a + ((m.stats || {})[k] || 0), 0);
    document.getElementById("st-tokens").textContent = fmtN(sum("tokens"));
    document.getElementById("st-steps").textContent = fmtN(sum("steps"));
    document.getElementById("st-skills").textContent = sum("skills_confirmed");
    if (s.generated) document.getElementById("st-updated").textContent = "Ostatnia aktualizacja z aplikacji: " + s.generated.replace("T", " ");
  }).catch(() => { document.getElementById("dev-pct").textContent = "brak danych"; });
})();

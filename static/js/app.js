const $ = id => document.getElementById(id);
const pct = v => (v * 100).toFixed(1) + " %";
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const show = (el, on) => el.hidden = !on;
const msg = (el, text) => { el.textContent = text || ""; el.hidden = !text; };
const post = (url, body) => fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

/* ---------- navigation par pages ---------- */
const loaders = { stats: () => loadStats(), history: () => loadHistory(), train: () => { restorePath(); pollTrain(); }, dataset: restorePath };
function go(name) {
  document.querySelectorAll(".view").forEach(v => v.classList.toggle("on", v.id === "v-" + name));
  document.querySelectorAll(".side button").forEach(b => b.classList.toggle("on", b.dataset.go === name));
  if (location.hash !== "#" + name) history.replaceState(null, "", "#" + name);
  (loaders[name] || (() => {}))();
}
document.addEventListener("click", e => { const b = e.target.closest("[data-go]"); if (b) go(b.dataset.go); });

fetch("/api/status").then(r => r.json()).then(s => show($("demo-bar"), s.demo));

/* ---------- barres ---------- */
function bars(el, entries, max = 1, fmt = pct) {
  el.innerHTML = "";
  entries.forEach(([name, v]) => {
    const li = document.createElement("li");
    li.innerHTML = `<span>${esc(name)}</span><div class="track"><div class="fill"></div></div><b>${fmt(v)}</b>`;
    el.appendChild(li);
    requestAnimationFrame(() => li.querySelector(".fill").style.width = (max ? Math.min(100, v / max * 100) : 0) + "%");
  });
}

/* ---------- analyser ---------- */
const fileInput = $("file"), drop = $("drop"), preview = $("preview");
let files = [];

function setFiles(list) {
  msg($("error"), "");
  const ok = [...list].filter(f => /\.(jpe?g|png)$/i.test(f.name));
  if (!ok.length) return msg($("error"), "Format non pris en charge. Utilise un fichier JPG, JPEG ou PNG.");
  files = ok;
  preview.src = URL.createObjectURL(files[0]);
  show(preview, true); show($("hint"), false); drop.classList.add("has");
  $("count").textContent = files.length + " image" + (files.length > 1 ? "s" : "");
  show($("count"), files.length > 1);
  $("btn-analyse").disabled = $("btn-clear").disabled = false;
  show($("result"), false); show($("batch"), false); show($("res-empty"), true);
}
function clearAll() {
  files = []; fileInput.value = ""; show(preview, false); preview.removeAttribute("src");
  show($("hint"), true); show($("count"), false); drop.classList.remove("has");
  $("btn-analyse").disabled = $("btn-clear").disabled = true;
  show($("result"), false); show($("batch"), false); show($("res-empty"), true); msg($("error"), "");
}
$("btn-import").onclick = () => fileInput.click();
drop.onclick = () => { if (!files.length) fileInput.click(); };
drop.onkeydown = e => { if ((e.key === "Enter" || e.key === " ") && !files.length) { e.preventDefault(); fileInput.click(); } };
fileInput.onchange = () => fileInput.files.length && setFiles(fileInput.files);
["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", e => setFiles(e.dataTransfer.files));
$("btn-clear").onclick = clearAll;

async function predictOne(f) {
  const fd = new FormData(); fd.append("image", f);
  const r = await fetch("/api/predict", { method: "POST", body: fd });
  const d = await r.json();
  if (!r.ok) throw new Error(d.error || "Erreur pendant l'analyse.");
  return d;
}
$("btn-analyse").onclick = async () => {
  if (!files.length) return;
  msg($("error"), ""); show($("scan"), true); $("btn-analyse").disabled = true;
  show($("res-empty"), false); show($("result"), false); show($("batch"), false);
  try {
    if (files.length === 1) {
      const [d] = await Promise.all([predictOne(files[0]), new Promise(r => setTimeout(r, 800))]);
      $("verdict").className = "verdict v-" + d.label;
      $("verdict").innerHTML = `<i></i><div>${esc(d.label_fr)}<small>Score du modèle : ${pct(d.confidence)}</small></div>`;
      show($("result"), true);
      bars($("bars"), Object.entries(d.scores).sort((a, b) => b[1] - a[1]));
    } else {
      const out = $("batch"); out.innerHTML = ""; show(out, true);
      const tally = {};
      for (const f of files) {
        try {
          const d = await predictOne(f);
          tally[d.label_fr] = (tally[d.label_fr] || 0) + 1;
          out.insertAdjacentHTML("beforeend", `<li class="l-${d.label}"><span>${esc(f.name)}</span><b>${esc(d.label_fr)} (${pct(d.confidence)})</b></li>`);
        } catch (e) { out.insertAdjacentHTML("beforeend", `<li><span>${esc(f.name)}</span><b>${esc(e.message)}</b></li>`); }
        out.lastElementChild.scrollIntoView({ block: "nearest" });
      }
      out.insertAdjacentHTML("afterbegin", `<li style="background:#000;color:#ffc400"><span>Résumé</span><b>${Object.entries(tally).map(([k, v]) => v + " " + k.toLowerCase()).join(", ")}</b></li>`);
    }
  } catch (e) { msg($("error"), e.message); show($("res-empty"), true); }
  finally { show($("scan"), false); $("btn-analyse").disabled = false; }
};

/* ---------- dataset ---------- */
const savedPath = () => localStorage.getItem("rg_path") || "";
function restorePath() { const p = savedPath(); if (p) { $("ds-path").value = $("ds-path").value || p; $("tr-path").value = $("tr-path").value || p; } }

const mapKey = root => "rg_map:" + root;
const getMap = root => { try { return JSON.parse(localStorage.getItem(mapKey(root)) || "null"); } catch { return null; } };
function readMapping() {
  const m = {};
  document.querySelectorAll("#ds-folders select").forEach(sel => { if (!sel.disabled) m[sel.dataset.path] = sel.value; });
  return m;
}
async function analyzeDataset(useForm = false) {
  const path = $("ds-path").value.trim();
  msg($("ds-error"), ""); msg($("ds-info"), "Analyse du dossier en cours…");
  $("btn-ds").disabled = true;
  try {
    const mapping = useForm === true ? readMapping() : getMap(path);
    const r = await post("/api/dataset/analyze", { path, mapping });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error);
    localStorage.setItem("rg_path", d.root); $("tr-path").value = d.root;
    if (useForm === true) localStorage.setItem(mapKey(d.root), JSON.stringify(mapping));
    renderDataset(d); msg($("ds-info"), "");
  } catch (e) { msg($("ds-info"), ""); msg($("ds-error"), e.message); show($("ds-body"), false); show($("ds-empty"), true); }
  finally { $("btn-ds").disabled = false; }
}
function renderDataset(d) {
  show($("ds-empty"), false); show($("ds-body"), true);
  $("kpis").innerHTML = [
    [d.total_original.toLocaleString("fr-FR"), "images originales"],
    [d.size_mb + " Mo", "taille totale"],
    [d.total_extra.toLocaleString("fr-FR"), "augmentées ou prétraitées (ignorées)"],
    [Object.entries(d.formats).map(([k, v]) => k.toUpperCase() + " " + v).join(" · ") || "-", "formats"],
  ].map(([b, s]) => `<div class="kpi"><b>${esc(b)}</b><small>${esc(s)}</small></div>`).join("");
  const max = Math.max(1, ...d.classes.map(c => c.original));
  bars($("ds-bars"), d.classes.map(c => [c.label, c.original]), max, v => v.toLocaleString("fr-FR"));
  $("ds-warns").innerHTML = d.warnings.map(w => `<li>${esc(w)}</li>`).join("");
  const opts = [["", "Ignorer"], ["Good", "Route normale"], ["Pothole", "Nid-de-poule"], ["Crack", "Fissure"]];
  $("ds-folders").innerHTML = "<thead><tr><th>Dossier</th><th>Images</th><th>Classe</th></tr></thead><tbody>" + d.folders.map(f =>
    `<tr><td>${esc(f.path)}${f.extra ? " <small>(augmentées, ignorées)</small>" : ""}</td><td>${f.n}</td><td><select data-path="${esc(f.path)}" ${f.extra ? "disabled" : ""}>${
      opts.map(([v, l]) => `<option value="${v}" ${v === f.cls ? "selected" : ""}>${l}</option>`).join("")}</select></td></tr>`).join("") + "</tbody>";
  $("ds-samples").innerHTML = d.classes.map(c => `<div><h3>${esc(c.label)} <span>exemples</span></h3><div class="thumbs">${
    (d.samples[c.key] || []).map(p => `<img loading="lazy" src="/api/dataset/image?p=${encodeURIComponent(p)}" alt="${esc(c.label)}">`).join("") || '<p class="empty">Aucune image.</p>'}</div></div>`).join("");
}
$("btn-ds").onclick = () => analyzeDataset();
$("btn-apply").onclick = () => analyzeDataset(true);
$("ds-path").onkeydown = e => e.key === "Enter" && analyzeDataset();
$("btn-zip").onclick = () => $("zip").click();
$("zip").onchange = async () => {
  const f = $("zip").files[0]; if (!f) return;
  msg($("ds-error"), ""); msg($("ds-info"), "Envoi et décompression du ZIP… cela peut prendre une minute.");
  const fd = new FormData(); fd.append("zip", f);
  try {
    const r = await fetch("/api/dataset/upload", { method: "POST", body: fd });
    const d = await r.json(); if (!r.ok) throw new Error(d.error);
    $("ds-path").value = d.path; await analyzeDataset();
  } catch (e) { msg($("ds-info"), ""); msg($("ds-error"), e.message); }
  $("zip").value = "";
};

/* ---------- entraînement ---------- */
let timer = null;
function renderResults(m) {
  const t = $("tr-table");
  if (!m.results) { t.innerHTML = ""; return; }
  let h = "<thead><tr><th>Modèle</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead><tbody>";
  for (const [n, r] of Object.entries(m.results)) {
    const s = r.test;
    h += `<tr class="${n === m.best_model ? "best" : ""}"><td>${esc(n)}</td><td>${pct(s.accuracy)}</td><td>${pct(s.precision)}</td><td>${pct(s.recall)}</td><td>${pct(s.f1)}</td></tr>`;
  }
  t.innerHTML = h + `</tbody><caption>Jeu de test : ${m.split.test} images. Modèle retenu en gras.</caption>`;
}
async function pollTrain() {
  clearInterval(timer);
  const tick = async () => {
    const j = await (await fetch("/api/train/status")).json();
    if (j.state === "idle") return;
    show($("prog"), true); $("prog-fill").style.width = j.progress + "%";
    $("tr-step").textContent = j.state === "error" ? "Erreur : " + j.error : j.state === "done" ? "Terminé. Le nouveau modèle est actif." : j.step;
    $("btn-train").disabled = j.state === "running";
    if (j.state !== "running") {
      clearInterval(timer);
      if (j.state === "done") { const s = await (await fetch("/api/stats")).json(); renderResults(s.model); show($("demo-bar"), false); }
      if (j.state === "error") msg($("tr-error"), j.error);
    }
  };
  await tick(); timer = setInterval(tick, 1200);
}
$("btn-train").onclick = async () => {
  msg($("tr-error"), "");
  const path = $("tr-path").value.trim();
  const r = await post("/api/train", { path, mapping: getMap(path), max_per_class: +$("tr-max").value || 0, include_augmented: $("tr-aug").checked });
  const d = await r.json();
  if (!r.ok) return msg($("tr-error"), d.error);
  localStorage.setItem("rg_path", path); $("tr-table").innerHTML = ""; pollTrain();
};

/* ---------- statistiques ---------- */
async function loadStats() {
  const d = await (await fetch("/api/stats")).json();
  $("total").textContent = `(${d.total})`;
  bars($("count-bars"), Object.entries(d.counts), Math.max(1, ...Object.values(d.counts)), v => v);
  const m = d.model || {};
  $("model-line").textContent = m.best_model ? `Modèle actif : ${m.best_model}${m.demo ? " (démonstration)" : ""}` : "";
  const t = $("perf");
  if (!m.results) { t.innerHTML = "<tr><td>Aucune métrique.</td></tr>"; return; }
  let h = "<thead><tr><th>Modèle</th><th>Acc.</th><th>Prec.</th><th>Rec.</th><th>F1</th></tr></thead><tbody>";
  for (const [n, r] of Object.entries(m.results)) {
    const s = r.test;
    h += `<tr class="${n === m.best_model ? "best" : ""}"><td>${esc(n)}</td><td>${pct(s.accuracy)}</td><td>${pct(s.precision)}</td><td>${pct(s.recall)}</td><td>${pct(s.f1)}</td></tr>`;
  }
  t.innerHTML = h + "</tbody>";
  $("cm").src = "/model/confusion_matrix.png?t=" + Date.now();
}

/* ---------- historique ---------- */
async function loadHistory() {
  const rows = await (await fetch("/api/history")).json();
  $("hist-grid").innerHTML = rows.length
    ? rows.map(r => `<div class="h-item"><img src="${r.url}" alt="${esc(r.filename)}" loading="lazy"><div><b class="l-${r.label}">${esc(r.label_fr)}</b>${pct(r.confidence)}<br>${esc(r.date)}</div></div>`).join("")
    : '<p class="empty big">Aucune analyse pour l\'instant. Va dans Analyser pour commencer.</p>';
}
$("btn-purge").onclick = async () => {
  if (!confirm("Supprimer tout l'historique ?")) return;
  await fetch("/api/history", { method: "DELETE" }); loadHistory();
};

const first = (location.hash || "").slice(1);
go(document.getElementById("v-" + first) ? first : "home");
window.addEventListener("hashchange", () => {
  const n = location.hash.slice(1);
  if (document.getElementById("v-" + n)) go(n);
});

// ===== Predicteur Pro V14 — tableau de bord (polling /api/state) =====
"use strict";

const $ = (id) => document.getElementById(id);

function fmtPct(x, digits = 1) {
  if (x === null || x === undefined) return "—";
  return (x * 100).toFixed(digits).replace(".", ",") + " %";
}
function fmtEv(x) {
  if (x === null || x === undefined) return "—";
  const v = (x * 100).toFixed(1).replace(".", ",");
  return (x >= 0 ? "+" : "") + v + " %";
}
function fmtTime(ts) {
  if (!ts) return "—";
  return new Date(ts * 1000).toLocaleTimeString("fr-FR");
}
function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

async function api(path, method = "GET") {
  const res = await fetch(path, { method });
  if (!res.ok) throw new Error("HTTP " + res.status);
  return res.json();
}

// ---------------------------------------------------------------- rendu général
function renderStatus(s) {
  const modeBadge = $("modeBadge");
  if (s.mode === "live") {
    modeBadge.textContent = "MODE LIVE (API)";
    modeBadge.className = "pill mode-live";
  } else {
    modeBadge.textContent = "MODE SIMULATION";
    modeBadge.className = "pill mode-simulate";
  }

  const c = s.collector || {};
  const dot = $("statusDot");
  const text = $("statusText");
  if (c.running && c.state === "ok") { dot.className = "dot ok"; text.textContent = "Collecte en cours"; }
  else if (c.running && c.state === "error") { dot.className = "dot error"; text.textContent = "Erreur API"; }
  else { dot.className = "dot"; text.textContent = "Inactif"; }

  $("btnStart").disabled = !!c.running;
  $("btnStop").disabled = !c.running;
  $("collectorMsg").textContent = c.message || "";
}

function renderRecommendation(s) {
  const p = s.prediction;
  const active = $("recActive");
  const idle = $("recIdle");
  const warn = $("evWarning");

  if (p) {
    active.style.display = "";
    idle.style.display = "none";
    $("recTarget").textContent = Number(p.target).toFixed(2) + "x";
    $("recProb").textContent = fmtPct(p.prob);
    $("recEmp").textContent = fmtPct(p.baseline_prob);
    const evEl = $("recEv");
    evEl.textContent = fmtEv(p.ev);
    evEl.style.color = (p.ev !== null && p.ev >= 0) ? "#34d399" : "#f87171";
    $("recConf").textContent = (p.conf ?? "—") + " %";

    const badge = $("roundBadge");
    if (p.current_round > 1 || (p.observed && p.observed.length > 0)) {
      badge.style.display = "";
      badge.textContent = "Vérification · Round " + Math.max(1, p.current_round) + "/3";
    } else {
      badge.style.display = "none";
    }
    $("penBadge").style.display = p.penalized ? "" : "none";

    const obs = (p.observed || []).map((o) => Number(o.coefficient).toFixed(2) + "x").join(" · ");
    $("recObserved").textContent = obs
      ? "Manches observées depuis la prédiction : " + obs
      : "En attente des prochaines manches…";

    if (p.ev !== null && p.ev < 0) {
      warn.style.display = "";
      warn.innerHTML = "⚠️ <strong>Espérance mathématique estimée négative</strong> (" + fmtEv(p.ev) +
        " par unité misée) : aucun avantage détecté sur cette cible. La recommandation est le meilleur " +
        "compromis statistique trouvé, pas une garantie de gain. Sur la durée, l'avantage maison reprend le dessus.";
    } else {
      warn.style.display = "none";
    }
  } else {
    active.style.display = "none";
    idle.style.display = "";
    warn.style.display = "none";
    const n = s.rounds.total;
    const need = s.config_public.min_history;
    const lastAbstain = (s.learning.log || []).find((e) => e.kind === "abstain");
    if (n < need) {
      $("recIdleText").textContent =
        "⏳ Collecte en cours : " + n + " / " + need + " manches observées avant la première prédiction.";
    } else if (lastAbstain) {
      $("recIdleText").textContent = "⏸️ " + lastAbstain.message;
    } else {
      $("recIdleText").textContent = "⏳ Prête — la prochaine manche finale déclenchera une analyse.";
    }
  }

  const last = (s.learning.log || [])[0];
  $("recLast").textContent = last
    ? "🧠 Dernier apprentissage (" + fmtTime(last.created_at) + ") : " + last.message
    : "🧠 Dernier apprentissage : —";
}

function renderStats(s) {
  const st = s.stats;
  $("statSuccess").textContent = st.success;
  $("statFail").textContent = st.failed;
  $("statRate").textContent = st.rate === null ? "—" : fmtPct(st.rate, 0);
  $("statWilson").textContent = st.wilson === null ? "" : "(borne basse 95 % : " + fmtPct(st.wilson, 0) + ")";

  $("statsSub").textContent =
    st.completed + " prédictions terminées · aucune manche partagée entre deux prédictions (échantillon indépendant par construction).";

  $("metricIndependent").textContent = st.completed;
  $("metricDaily").textContent = st.today.success + " / " + st.today.done;
  $("metricDailyNote").textContent = st.today.done === 0
    ? "Aucune prédiction terminée aujourd'hui."
    : "Taux du jour : " + fmtPct(st.today.success / st.today.done, 0) + " (prédictions terminées).";
  $("metricRounds").textContent = s.rounds.total;

  const cal = st.calibration;
  if (cal.ece !== null && cal.ece !== undefined) {
    $("metricCalib").textContent = (cal.ece * 100).toFixed(1) + " / 100";
    $("metricCalibNote").textContent =
      "Probabilité moyenne annoncée : " + fmtPct(cal.mean_announced) + " · réussite observée : " +
      fmtPct(cal.mean_observed) + ". Score plus bas = meilleure calibration.";
  } else {
    $("metricCalib").textContent = "—";
    $("metricCalibNote").textContent = "Il faut des prédictions terminées pour calculer ce score.";
  }

  // Validation par round
  const rm = $("roundMetrics");
  rm.innerHTML = st.round_validation.map((r) => {
    const rate = r.rate === null ? 0 : r.rate;
    return (
      '<div class="round-row">' +
      '<div class="rr-head"><span>Round ' + r.round + " · " + r.success + "/" + r.attempts + "</span>" +
      "<strong>" + (r.rate === null ? "—" : fmtPct(r.rate)) + "</strong></div>" +
      '<div class="track"><div class="fill" style="width:' + (rate * 100).toFixed(1) + '%"></div></div>' +
      "</div>"
    );
  }).join("");

  // Table de calibration
  const body = $("calibBody");
  if (!cal.bins.some((b) => b.count > 0)) {
    body.innerHTML = '<tr><td colspan="4">Pas encore de données.</td></tr>';
  } else {
    body.innerHTML = cal.bins.map((b) =>
      "<tr><td>" + esc(b.label) + "</td><td>" +
      (b.mean_announced === null ? "—" : fmtPct(b.mean_announced)) + "</td><td>" +
      (b.observed === null ? "—" : fmtPct(b.observed)) + "</td><td>" + b.count + "</td></tr>"
    ).join("");
  }

  // Modèle vs référence
  const sig = st.signal;
  if (sig) {
    $("sigModel").textContent = fmtPct(sig.model_prob);
    $("sigBase").textContent = fmtPct(sig.baseline_prob);
    $("sigObs").textContent = fmtPct(sig.observed);
    $("signalVerdict").textContent = sig.verdict;
  } else {
    $("sigModel").textContent = "—";
    $("sigBase").textContent = "—";
    $("sigObs").textContent = "—";
    $("signalVerdict").textContent =
      "Il faut au moins 30 prédictions terminées (" + st.completed + "/30) pour comparer le modèle à la référence statistique.";
  }
}

function renderLearning(s) {
  const lrn = s.learning;
  const mem = lrn.memory;
  const model = lrn.model;

  $("tauValue").textContent = lrn.tau.toFixed(3);
  const arrows = { hausse: "⬆️", baisse: "⬇️", stable: "➖" };
  $("tauArrow").textContent = arrows[lrn.tau_direction] || "";
  $("tauNote").textContent =
    "Resserré après chaque erreur, relâché après chaque réussite. " +
    "Bornes : " + lrn.tau_bounds[0].toFixed(2) + " – " + lrn.tau_bounds[1].toFixed(2) +
    ". En dessous du seuil : abstention (aucune recommandation).";

  $("memValue").textContent = mem.stored + " échecs";
  $("memNote").textContent =
    mem.fresh + " récents (≤ " + Math.round(mem.max_age_s / 3600) + " h) · " + mem.vetoes +
    " vetos · " + mem.penalties + " pénalisations. Distance de veto ≤ " + mem.veto_distance +
    " sur la même zone de cible (±" + mem.target_tol + "x).";

  $("modelValue").textContent = model.samples + " apprentissages";
  $("modelNote").textContent =
    "pas adaptatif η = " + model.eta + " · calibration isotonique : " +
    (model.calibration_active ? "active (" + model.calibration_samples + " résultats)" : "en attente de données") +
    " · replay : " + lrn.replay_size + " · dérivées détectées : " + lrn.drift.events + ".";

  // Journal
  const logEl = $("learnLog");
  const entries = lrn.log || [];
  if (!entries.length) {
    logEl.innerHTML = '<div class="log-empty">En attente d\u2019événements\u2026</div>';
  } else {
    logEl.innerHTML = entries.map((e) =>
      '<div class="log-item ' + esc(e.kind) + '"><span class="log-time">' + fmtTime(e.created_at) + "</span>" +
      esc(e.message) + "</div>"
    ).join("");
  }
}

function renderRounds(s) {
  const chips = $("coefChips");
  const recent = s.rounds.recent || [];
  if (!recent.length) {
    chips.innerHTML = '<span class="log-empty">Aucun coefficient enregistré.</span>';
    return;
  }
  chips.innerHTML = recent.map((r) => {
    const hi = r.coefficient >= 2 ? " hi" : "";
    return '<div class="chip' + hi + '"><div class="c-val">' + Number(r.coefficient).toFixed(2) +
      "x</div><div class=\"c-time\">" + esc(r.time) + "</div></div>";
  }).join("");
}

let historyVisible = true;
function renderHistory(s) {
  const list = $("histList");
  const items = s.history || [];
  if (!items.length) {
    list.innerHTML = '<div class="log-empty">Aucune prédiction.</div>';
    return;
  }
  list.innerHTML = items.map((p) => {
    const st = p.status === "success" ? "success" : p.status === "failed" ? "failed" : "pending";
    const icon = st === "success" ? "✅" : st === "failed" ? "❌" : "⏳";
    let roundTxt;
    if (p.status === "success") roundTxt = "Round " + p.verified_round;
    else if (p.status === "failed") roundTxt = "Échoué (3 rounds)";
    else roundTxt = "Round " + (p.current_round || 1) + "/3";
    const obs = (p.observed || []).map((c) => Number(c).toFixed(2) + "x").join(" · ");
    return (
      '<div class="hist-item">' +
      '<div class="hist-icon ' + st + '">' + icon + "</div>" +
      '<div class="hist-info">' +
      '<div class="hist-odds">' + Number(p.target).toFixed(2) + "x</div>" +
      '<div class="hist-meta">P(3r) : ' + fmtPct(p.prob) + " · réf. " + fmtPct(p.baseline_prob) +
      " · Conf : " + (p.conf ?? "—") + " % · EV : " + fmtEv(p.ev) +
      (obs ? " · observe : " + esc(obs) : "") + "</div></div>" +
      '<div class="hist-right"><div class="hist-round ' + st + '">' + roundTxt + "</div>" +
      '<div class="hist-time">' + fmtTime(p.created_at) + "</div></div></div>"
    );
  }).join("");
  list.style.display = historyVisible ? "" : "none";
}

function renderAll(s) {
  renderStatus(s);
  renderRecommendation(s);
  renderStats(s);
  renderLearning(s);
  renderRounds(s);
  renderHistory(s);
}

async function refresh() {
  try {
    const s = await api("/api/state");
    renderAll(s);
  } catch (err) {
    $("statusText").textContent = "Déconnecté";
    $("statusDot").className = "dot error";
    $("collectorMsg").textContent = "Serveur injoignable — nouvelle tentative…";
  }
}

// ---------------------------------------------------------------- contrôles
$("btnStart").addEventListener("click", async () => {
  await api("/api/collector/start", "POST");
  refresh();
});
$("btnStop").addEventListener("click", async () => {
  await api("/api/collector/stop", "POST");
  refresh();
});
$("histToggle").addEventListener("click", () => {
  historyVisible = !historyVisible;
  $("histList").style.display = historyVisible ? "" : "none";
  $("histToggle").textContent = historyVisible ? "Masquer" : "Afficher";
});

refresh();
setInterval(refresh, 1500);

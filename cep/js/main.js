/* peniruwarna panel UI. Host and engine calls go ONLY through bridge.js; copy and state rules live in panel-logic.js. */
"use strict";

(function () {
  const $ = (id) => document.getElementById(id);
  const cep = window.__adobe_cep__;
  const extPath = decodeURI(cep.getSystemPath("extension")).replace(/^file:\/\//, "");
  const bridge = require(extPath + "/js/bridge.js");
  const L = require(extPath + "/js/panel-logic.js");
  const path = require("path");
  const root = bridge.repoRootFrom(extPath);
  const evalScript = (script, cb) => cep.evalScript(script, cb);
  const PREFS_KEY = "peniruwarna.prefs.v1";

  const S = {
    showSetup: false, setup: null, loaded: false,
    logs: [], library: [], reference: null, analyzing: false,
    ctx: null, ctxM: L.contextModel(null),
    busy: null, step: -1, startedAt: 0, editingStrength: false,
  };
  let prefs = { log: "rec709", gamut: "rec709", strength: 70, separate: true, protect: true, libOpen: true };
  let bannerTimer = null;
  let tick = null;

  /* ---------------------------------------------------------------- small helpers */
  function el(tag, attrs, children) {
    const n = document.createElement(tag);
    Object.keys(attrs || {}).forEach((k) => {
      if (k === "text") n.textContent = attrs[k]; else n.setAttribute(k, attrs[k]);
    });
    (children || []).forEach((c) => n.appendChild(c));
    return n;
  }
  const icon = (id) => {
    const s = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    s.setAttribute("class", "icon");
    const u = document.createElementNS("http://www.w3.org/2000/svg", "use");
    u.setAttribute("href", "#" + id);
    s.appendChild(u);
    return s;
  };
  function savePrefs() { try { localStorage.setItem(PREFS_KEY, JSON.stringify(prefs)); } catch (e) { /* private mode */ } }
  function loadPrefs() {
    try { prefs = Object.assign(prefs, JSON.parse(localStorage.getItem(PREFS_KEY) || "{}")); } catch (e) { /* keep defaults */ }
  }
  function copyText(text) {
    const t = el("textarea", { style: "position:fixed;opacity:0;pointer-events:none" });
    t.value = text;
    document.body.appendChild(t);
    t.select();
    document.execCommand("copy");
    t.remove();
  }

  /* Follow AE's own panel colour when it is a dark theme; Spectrum Dark otherwise. */
  function applySkin() {
    try {
      const c = JSON.parse(cep.getHostEnvironment()).appSkinInfo.panelBackgroundColor.color;
      if ((c.red + c.green + c.blue) / 3 < 110) {
        document.documentElement.style.setProperty("--bg", "rgb(" + [c.red, c.green, c.blue].map(Math.round).join(",") + ")");
      }
    } catch (e) { /* keep the default */ }
  }

  /* ---------------------------------------------------------------- banner */
  function clearBanner() { clearTimeout(bannerTimer); $("banner").hidden = true; }
  function showBanner(kind, lines, autoMs) {
    clearTimeout(bannerTimer);
    const b = $("banner");
    b.textContent = "";
    b.setAttribute("data-kind", kind);
    b.appendChild(el("div", { style: "flex:1 1 auto;min-width:0" }, lines.filter(Boolean).map((t) => el("p", { text: t }))));
    const x = el("button", { class: "x", type: "button", "aria-label": "Tutup pesan" }, [icon("i-cross")]);
    x.addEventListener("click", clearBanner);
    b.appendChild(x);
    b.hidden = false;
    if (autoMs) bannerTimer = setTimeout(clearBanner, autoMs);
  }
  function failBanner(err) {
    console.error("[peniruwarna]", err);
    showBanner("bad", [L.friendlyError(err)]);
  }

  /* ---------------------------------------------------------------- render */
  function renderSetup() {
    const m = S.setup;
    if (!m) return;
    $("setupLede").textContent = m.ready
      ? "Semua syarat terpenuhi."
      : m.missingRequired + " syarat belum terpenuhi. Panel aktif setelah semuanya hijau.";
    const ul = $("checks");
    ul.textContent = "";
    m.items.forEach((i) => {
      const li = el("li", { "data-s": i.status }, [
        icon(i.status === "ok" ? "i-check" : (i.status === "warn" ? "i-warn" : "i-cross")),
        el("div", { class: "t" }, [el("div", { text: i.label })].concat(
          i.status === "ok" ? [] : [el("div", { class: "d mono", text: i.fix || i.detail })])),
      ]);
      ul.appendChild(li);
    });
    $("setupCmdSec").hidden = !m.command;
    $("setupCmd").textContent = m.command || "";
    $("closeSetup").hidden = !m.ready;
  }

  function renderBadge() {
    const b = $("badge");
    const state = !S.setup ? "check" : (S.setup.ready ? "ready" : "setup");
    b.setAttribute("data-state", state);
    $("badgeText").textContent = { check: "Memeriksa…", ready: "Ready", setup: "Perlu Setup" }[state];
  }

  function renderReference() {
    const r = S.reference;
    $("refCard").hidden = !r;
    document.querySelectorAll(".thumb").forEach((t) => t.setAttribute("aria-pressed", String(!!r && t.dataset.path === r.path)));
    if (!r) return;
    const d = r.data;
    $("refImg").src = L.fileUrl(r.path);
    $("kindText").textContent = L.kindLabel(d.detectedKind) + " · " + Math.round(d.confidence * 100) + "%";
    $("kindPill").classList.toggle("low", d.confidence < 0.75);
    $("kind").value = r.kind;
    const strip = $("strip");
    strip.textContent = "";
    d.swatches.forEach((s) => {
      const i = el("i", { title: s.hex });
      i.style.background = s.hex;
      i.style.flex = String(Math.max(s.weight, 0.02));
      strip.appendChild(i);
    });
    strip.hidden = d.swatches.length === 0;
    const bits = [path.basename(r.path), d.swatches.length + " warna", d.faces.length ? d.faces.length + " wajah" : "tanpa wajah"];
    $("refMeta").textContent = bits.join(" · ");
  }

  function setStrengthUI(v) {
    $("strength").value = v;
    $("strength").style.setProperty("--pct", v + "%");
    if (document.activeElement !== $("strengthNum")) $("strengthNum").value = v;
  }

  function render() {
    const m = S.ctxM, lock = !!S.busy;
    const showSetup = !!S.setup && (!S.setup.ready || S.showSetup);
    $("setupView").hidden = !showSetup;
    $("mainView").hidden = showSetup || !S.setup;
    $("dock").hidden = showSetup || !S.setup;
    renderBadge();
    if (showSetup) renderSetup();
    if (!S.setup || showSetup) return;

    ["pick", "kind", "camera", "gamut", "separate", "protect"].forEach((id) => { $(id).disabled = lock; });
    $("kind").disabled = lock || !S.reference;
    document.querySelectorAll(".thumb").forEach((t) => { t.disabled = lock; });
    $("texture").disabled = lock || !m.hasGrade;
    $("texture").checked = m.hasGrade && m.texture;
    $("texRow").classList.toggle("off", lock || !m.hasGrade);

    const notes = [];
    if (m.unsaved && S.ctx && S.ctx.comp) notes.push(L.unsavedNote(S.ctx));
    if (m.hasGrade) notes.push(m.grouped ? "Grade sudah di-group. Strength dan Film Texture tetap bisa diubah." : "Create Grade lagi akan mengganti grade yang ada.");
    $("ctxNote").hidden = notes.length === 0;
    $("ctxNote").querySelector("span").textContent = notes.join("\n");

    const blocker = L.createBlocker({ ready: true, reference: S.reference, analyzing: S.analyzing, context: m });
    $("create").disabled = lock || !!blocker;
    $("blocker").hidden = lock || !blocker;
    $("blocker").textContent = blocker || "";
    $("group").disabled = lock || !(m.hasGrade && !m.grouped && S.ctx && S.ctx.layer);
    $("restore").disabled = lock || !m.hasGrade;
    $("progress").hidden = !lock;
    $("app").setAttribute("aria-busy", String(lock));
  }

  /* ---------------------------------------------------------------- setup + data */
  async function checkSetup() {
    S.setup = null;
    renderBadge();
    const report = await bridge.preflight(root);
    S.setup = L.setupModel(report, root);
    if (S.setup.ready && !S.loaded) {
      const ok = await loadColorSpaces();
      await loadLibrary();
      S.loaded = ok;
    }
    render();
    if (S.setup.ready) pollContext();
  }

  async function loadColorSpaces() {
    const env = await bridge.engine(root, "color-spaces", {});
    if (!env.ok) { failBanner(env.error); return false; }
    S.logs = env.data.logs;
    const cam = $("camera");
    cam.textContent = "";
    L.groupLogs(S.logs).forEach((g) => {
      const og = el("optgroup", { label: g.vendor });
      g.items.forEach((l) => og.appendChild(el("option", { value: l.id, text: l.id === "rec709" ? "Rec.709 (no log)" : l.label })));
      cam.appendChild(og);
    });
    const gam = $("gamut");
    gam.textContent = "";
    env.data.gamuts.forEach((g) => gam.appendChild(el("option", { value: g.id, text: g.label })));
    cam.value = S.logs.some((l) => l.id === prefs.log) ? prefs.log : "rec709";
    gam.value = Array.prototype.some.call(gam.options, (o) => o.value === prefs.gamut) ? prefs.gamut : S.logs.find((l) => l.id === cam.value).defaultGamut;
    renderCstNote();
    return true;
  }

  function renderCstNote() {
    const log = S.logs.find((l) => l.id === $("camera").value);
    const note = $("cstNote");
    note.hidden = !(log && log.approximate);
    if (!note.hidden) note.querySelector("span").textContent = L.friendlyWarning({ code: "APPROXIMATE_CURVE" });
  }

  async function loadLibrary() {
    const env = await bridge.engine(root, "list-references", { dir: path.join(root, "Film Color Palette") });
    S.library = env.ok ? env.data.items : [];
    const grid = $("library");
    grid.textContent = "";
    S.library.forEach((i) => {
      const img = el("img", { src: L.fileUrl(i.path), alt: "", loading: "lazy", draggable: "false" });
      const b = el("button", { class: "thumb", type: "button", title: i.name + " · " + L.kindLabel(i.detectedKind), "aria-label": i.name, "aria-pressed": "false" }, [img]);
      b.dataset.path = i.path;
      b.addEventListener("click", () => setReference(i.path, "auto"));
      grid.appendChild(b);
    });
    $("libWrap").hidden = S.library.length === 0;
    $("libCount").textContent = "(" + S.library.length + ")";
    setLibOpen(prefs.libOpen);
  }

  function setLibOpen(open) {
    prefs.libOpen = open;
    $("libToggle").setAttribute("aria-expanded", String(open));
    $("library").hidden = !open;
    savePrefs();
  }

  async function setReference(p, kind) {
    if (S.busy || !p) return;
    S.analyzing = true;
    render();
    const env = await bridge.engine(root, "analyze-reference", { path: p, kind: kind || "auto" });
    S.analyzing = false;
    if (!env.ok) {
      console.error("[peniruwarna]", env.error);
      showBanner("bad", [L.friendlyError(env.error)]);
    } else {
      clearBanner();
      S.reference = { path: p, kind: kind || "auto", data: env.data };
      const warns = env.warnings.map(L.friendlyWarning).filter(Boolean);
      if (warns.length) showBanner("warn", warns, 8000);
    }
    renderReference();
    render();
  }

  /* ---------------------------------------------------------------- AE context + live controls */
  let polling = false;
  async function pollContext() {
    if (polling || S.busy || !S.setup || !S.setup.ready || S.showSetup || document.visibilityState !== "visible") return;
    polling = true;
    try {
      const res = await bridge.jsx(evalScript, "getContext");
      S.ctx = res.ok ? res.data : null;
      S.ctxM = L.contextModel(S.ctx);
      if (S.ctxM.hasGrade && !S.editingStrength && !strengthPush.active && S.ctxM.strength !== Number($("strength").value)) {
        setStrengthUI(S.ctxM.strength);
      }
      render();
    } finally { polling = false; }
  }

  /* Latest-wins queue: dragging stays smooth and AE never gets a backlog. */
  const strengthPush = { active: false, pending: null };
  async function pushStrength(v) {
    if (!S.ctxM.hasGrade || !S.ctx || !S.ctx.comp) return;
    strengthPush.pending = v;
    if (strengthPush.active) return;
    strengthPush.active = true;
    while (strengthPush.pending !== null) {
      const next = strengthPush.pending;
      strengthPush.pending = null;
      const r = await bridge.jsx(evalScript, "setStrength", { compId: S.ctx.comp.id, opacity: next });
      if (!r.ok) { failBanner(r.error); break; }
    }
    strengthPush.active = false;
  }

  function onStrength(v) {
    prefs.strength = v;
    savePrefs();
    setStrengthUI(v);
    pushStrength(v);
  }

  async function onTexture() {
    const want = $("texture").checked;
    S.ctxM.texture = want;
    const r = await bridge.jsx(evalScript, "setTexture", { compId: S.ctx.comp.id, enabled: want });
    if (!r.ok) { S.ctxM.texture = !want; failBanner(r.error); render(); }
  }

  /* ---------------------------------------------------------------- actions */
  function startProgress() {
    S.busy = "create"; S.step = 0; S.startedAt = Date.now();
    updateProgress();
    tick = setInterval(updateProgress, 250);
  }
  function stopProgress() { clearInterval(tick); S.busy = null; S.step = -1; }
  function updateProgress() {
    const total = L.STEPS.length;
    const i = Math.max(0, S.step);
    $("progLabel").textContent = (i + 1) + "/" + total + " · " + L.STEPS[i].label + "…";
    $("progTime").textContent = Math.floor((Date.now() - S.startedAt) / 1000) + " dtk";
    $("progBar").style.width = ((i + 0.5) / total * 100) + "%";
  }

  async function createGrade() {
    if (S.busy || !S.reference) return;
    clearBanner();
    startProgress();
    render();
    try {
      const out = await bridge.createGradeFlow({
        root, evalScript,
        reference: { path: S.reference.path, kind: $("kind").value },
        colorSpace: { log: $("camera").value, gamut: $("gamut").value },
        options: { strength: Number($("strength").value) / 100, separateSkin: $("separate").checked, protectSkin: $("protect").checked },
        lutPromptFallback: true,
        onStep: (id) => { S.step = Math.max(0, L.STEPS.findIndex((s) => s.id === id)); updateProgress(); },
      });
      $("progBar").style.width = "100%";
      const lines = ["Grade dibuat: " + out.created.length + " layer [PW] di atas " + out.layer.layerName + "."];
      out.warnings.map(L.friendlyWarning).filter(Boolean).forEach((w) => lines.push(w));
      if (out.lutAttach && Object.keys(out.lutAttach).some((k) => out.lutAttach[k] === "prompt")) {
        lines.push("After Effects meminta file LUT. Pilih file .cube di folder peniruwarna_luts.");
      }
      showBanner(lines.length > 1 ? "warn" : "ok", lines, lines.length > 1 ? 0 : 7000);
    } catch (e) {
      failBanner(e);
    } finally {
      stopProgress();
      render();
      pollContext();
    }
  }

  async function groupGrade() {
    if (S.busy) return;
    const ctx = await bridge.jsx(evalScript, "getContext");
    if (!ctx.ok || !ctx.data.layer) { showBanner("bad", [L.friendlyError({ code: "NO_LAYER" })]); return; }
    const r = await bridge.jsx(evalScript, "groupGrade", { layer: ctx.data.layer.ref });
    if (!r.ok) { failBanner(r.error); return; }
    showBanner("ok", ["Grade dan footage sekarang satu precomp: " + r.data.compName + "."], 7000);
    pollContext();
  }

  async function restoreOriginal() {
    if (S.busy || !S.ctx || !S.ctx.comp) return;
    const r = await bridge.jsx(evalScript, "restoreOriginal", { compId: S.ctx.comp.id });
    if (!r.ok) { failBanner(r.error); return; }
    showBanner("ok", ["Grade dihapus (" + r.data.removedLayers + " layer). Footage tidak disentuh.", "Salah klik? Batalkan dengan ⌘Z."], 8000);
    pollContext();
  }

  async function pickFile() {
    const r = window.cep.fs.showOpenDialogEx(false, false, "Choose Reference", "", ["jpg", "jpeg", "png", "webp"]);
    if (r && r.data && r.data.length) setReference(r.data[0], "auto");
  }

  /* ---------------------------------------------------------------- drag & drop */
  let dragDepth = 0;
  const hasFiles = (e) => e.dataTransfer && Array.prototype.indexOf.call(e.dataTransfer.types || [], "Files") >= 0;
  function endDrag() { dragDepth = 0; document.body.classList.remove("dragging"); }
  window.addEventListener("dragenter", (e) => { if (!hasFiles(e)) return; e.preventDefault(); dragDepth++; if (S.setup && S.setup.ready && !S.busy) document.body.classList.add("dragging"); });
  window.addEventListener("dragover", (e) => { if (!hasFiles(e)) return; e.preventDefault(); e.dataTransfer.dropEffect = "copy"; });
  window.addEventListener("dragleave", (e) => { if (!hasFiles(e)) return; dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) endDrag(); });
  window.addEventListener("drop", (e) => {
    e.preventDefault();
    endDrag();
    const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (!f || S.busy || !S.setup || !S.setup.ready || S.showSetup) return;
    if (!f.path || !L.isImagePath(f.path)) { showBanner("warn", ["Format tidak didukung. Pakai JPEG, PNG, atau WEBP."], 6000); return; }
    setReference(f.path, "auto");
  });

  /* ---------------------------------------------------------------- wiring */
  function wire() {
    $("badge").addEventListener("click", () => {
      if (!S.setup) return;
      S.showSetup = !S.setup.ready || !S.showSetup;
      render();
    });
    $("closeSetup").addEventListener("click", () => { S.showSetup = false; render(); pollContext(); });
    $("recheck").addEventListener("click", async () => {
      const b = $("recheck");
      b.disabled = true;
      b.textContent = "Memeriksa…";
      await checkSetup();
      b.disabled = false;
      b.textContent = "Cek Ulang";
    });
    $("copyCmd").addEventListener("click", () => {
      copyText(S.setup.command);
      const b = $("copyCmd");
      b.textContent = "Tersalin";
      setTimeout(() => { b.textContent = "Salin perintah"; }, 1600);
    });

    $("pick").addEventListener("click", pickFile);
    $("libToggle").addEventListener("click", () => setLibOpen($("libToggle").getAttribute("aria-expanded") !== "true"));
    $("kind").addEventListener("change", () => { if (S.reference) setReference(S.reference.path, $("kind").value); });

    $("camera").addEventListener("change", () => {
      const log = S.logs.find((l) => l.id === $("camera").value);
      if (log) $("gamut").value = log.defaultGamut;
      prefs.log = $("camera").value; prefs.gamut = $("gamut").value; savePrefs();
      renderCstNote();
    });
    $("gamut").addEventListener("change", () => { prefs.gamut = $("gamut").value; savePrefs(); });

    const sl = $("strength");
    sl.addEventListener("pointerdown", () => { S.editingStrength = true; });
    sl.addEventListener("input", () => onStrength(Number(sl.value)));
    sl.addEventListener("change", () => { S.editingStrength = false; });
    window.addEventListener("pointerup", () => { S.editingStrength = false; });
    const num = $("strengthNum");
    num.addEventListener("focus", () => { S.editingStrength = true; num.select(); });
    num.addEventListener("input", () => { num.value = num.value.replace(/[^0-9]/g, "").slice(0, 3); });
    const commitNum = () => { S.editingStrength = false; onStrength(L.clampPercent(num.value, prefs.strength)); num.value = $("strength").value; };
    num.addEventListener("change", commitNum);
    num.addEventListener("blur", commitNum);
    num.addEventListener("keydown", (e) => {
      if (e.key === "Enter") num.blur();
      if (e.key === "ArrowUp" || e.key === "ArrowDown") {
        e.preventDefault();
        onStrength(L.clampPercent(Number($("strength").value) + (e.key === "ArrowUp" ? 1 : -1) * (e.shiftKey ? 10 : 1), prefs.strength));
        num.value = $("strength").value;
      }
    });

    $("separate").addEventListener("change", () => { prefs.separate = $("separate").checked; savePrefs(); });
    $("protect").addEventListener("change", () => { prefs.protect = $("protect").checked; savePrefs(); });
    $("texture").addEventListener("change", onTexture);

    $("create").addEventListener("click", createGrade);
    $("group").addEventListener("click", groupGrade);
    $("restore").addEventListener("click", restoreOriginal);
    document.addEventListener("visibilitychange", pollContext);
    window.addEventListener("focus", pollContext);
  }

  /* ---------------------------------------------------------------- start */
  loadPrefs();
  applySkin();
  setStrengthUI(L.clampPercent(prefs.strength, 70));
  $("separate").checked = prefs.separate;
  $("protect").checked = prefs.protect;
  wire();
  new ResizeObserver((es) => document.body.classList.toggle("narrow", es[0].contentRect.width < 280)).observe($("app"));
  checkSetup();
  setInterval(pollContext, 1500);
})();

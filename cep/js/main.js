/* Tahap 1 placeholder panel logic. All host/engine calls go through bridge.js. */
"use strict";

(function () {
  const $ = (id) => document.getElementById(id);
  const log = (msg) => { $("log").textContent = new Date().toLocaleTimeString() + "  " + msg + "\n" + $("log").textContent; };

  const cep = window.__adobe_cep__;
  const extPath = decodeURI(cep.getSystemPath("extension")).replace(/^file:\/\//, "");
  const bridge = require(extPath + "/js/bridge.js");
  const path = require("path");
  const root = bridge.repoRootFrom(extPath);
  const evalScript = (script, cb) => cep.evalScript(script, cb);
  let reference = null;

  function setBusy(busy) {
    ["create", "restore", "group", "pick"].forEach((id) => { $(id).disabled = busy; });
  }

  async function checkSetup() {
    const rep = await bridge.preflight(root);
    const bad = rep.checks.filter((c) => c.status !== "ok");
    $("status").innerHTML = "";
    const head = document.createElement("li");
    head.textContent = rep.ready ? "Ready" : "Setup needed (" + bad.filter((c) => c.required).length + ")";
    $("status").appendChild(head);
    bad.forEach((c) => {
      const li = document.createElement("li");
      li.className = c.required ? "bad" : "";
      li.textContent = c.label + ": " + (c.fix || c.detail);
      $("status").appendChild(li);
    });
    return rep.ready;
  }

  async function loadColorSpaces() {
    const env = await bridge.engine(root, "color-spaces", {});
    if (!env.ok) { log("color spaces: " + env.error.message); return; }
    const logs = env.data.logs;
    logs.forEach((l) => $("camera").add(new Option(l.vendor + " " + l.label + (l.approximate ? " (approx.)" : ""), l.id)));
    env.data.gamuts.forEach((g) => $("gamut").add(new Option(g.label, g.id)));
    $("camera").onchange = () => { $("gamut").value = logs.find((l) => l.id === $("camera").value).defaultGamut; };
  }

  async function loadLibrary() {
    const dir = path.join(root, "Film Color Palette");
    const env = await bridge.engine(root, "list-references", { dir });
    const sel = $("library");
    sel.add(new Option("— Library: Film Color Palette —", ""));
    if (!env.ok) { log("library: " + env.error.message); return; }
    env.data.items.forEach((i) => sel.add(new Option(i.name + "  [" + i.detectedKind + "]", i.path)));
    sel.onchange = () => setReference(sel.value);
  }

  async function setReference(p) {
    if (!p) return;
    const env = await bridge.engine(root, "analyze-reference", { path: p, kind: $("kind").value });
    if (!env.ok) { log("reference: " + env.error.message); return; }
    reference = p;
    const d = env.data;
    $("refinfo").textContent = path.basename(p) + " → " + d.kind + " (" + Math.round(d.confidence * 100) + "%), "
      + d.swatches.length + " swatches, " + d.faces.length + " faces";
  }

  $("pick").onclick = () => {
    const r = window.cep.fs.showOpenDialogEx(false, false, "Choose Reference", "", ["jpg", "jpeg", "png", "webp"]);
    if (r && r.data && r.data.length) setReference(r.data[0]);
  };
  $("kind").onchange = () => reference && setReference(reference);
  $("strength").oninput = () => { $("strengthv").textContent = $("strength").value + "%"; };

  $("create").onclick = async () => {
    if (!reference) { log("choose a reference first"); return; }
    setBusy(true);
    try {
      const out = await bridge.createGradeFlow({
        root, evalScript,
        reference: { path: reference, kind: $("kind").value },
        colorSpace: { log: $("camera").value, gamut: $("gamut").value },
        options: { strength: Number($("strength").value) / 100, separateSkin: $("separate").checked, protectSkin: $("protect").checked },
        lutPromptFallback: true,
        onStep: (s) => log("… " + s),
      });
      log("created " + out.created.length + " layers; LUT: " + JSON.stringify(out.lutAttach));
      out.warnings.forEach((w) => log("warning: " + w.message));
    } catch (e) {
      log("failed at " + (e.step || "?") + ": " + e.message);
    } finally { setBusy(false); }
  };

  $("restore").onclick = async () => {
    const ctx = await bridge.jsx(evalScript, "getContext");
    if (!ctx.ok || !ctx.data.comp) { log("open a composition first"); return; }
    const r = await bridge.jsx(evalScript, "restoreOriginal", { compId: ctx.data.comp.id });
    log(r.ok ? "removed " + r.data.removedLayers + " [PW] layers" : r.error.message);
  };

  $("group").onclick = async () => {
    const ctx = await bridge.jsx(evalScript, "getContext");
    if (!ctx.ok || !ctx.data.layer) { log("select the graded footage layer"); return; }
    const r = await bridge.jsx(evalScript, "groupGrade", { layer: ctx.data.layer.ref });
    log(r.ok ? "pre-composed into " + r.data.compName : r.error.message);
  };

  (async () => {
    setBusy(true);
    const ready = await checkSetup();
    if (ready) { await loadColorSpaces(); await loadLibrary(); }
    setBusy(!ready);
    log(ready ? "ready (" + root + ")" : "finish setup, then reopen the panel");
  })();
})();

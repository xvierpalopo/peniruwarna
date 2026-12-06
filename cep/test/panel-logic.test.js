// node --test cep/test/  (pure panel logic: copy, error mapping, state)
"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const L = require("../js/panel-logic.js");

test("fileUrl encodes spaces, parens and #", () => {
  assert.equal(L.fileUrl("/a b/images (1)#x.jpeg"), "file:///a%20b/images%20(1)%23x.jpeg");
});

test("isImagePath accepts jpeg/png/webp only", () => {
  ["a.JPG", "b.jpeg", "c.png", "d.webp"].forEach((p) => assert.equal(L.isImagePath(p), true, p));
  ["a.gif", "b.mp4", "c", "", null].forEach((p) => assert.equal(L.isImagePath(p), false, String(p)));
});

test("clampPercent rounds, clamps and falls back", () => {
  assert.equal(L.clampPercent("72.6", 70), 73);
  assert.equal(L.clampPercent("150", 70), 100);
  assert.equal(L.clampPercent("-4", 70), 0);
  assert.equal(L.clampPercent("", 70), 70);
  assert.equal(L.clampPercent("abc", 70), 70);
});

test("every contract error code has friendly copy without technical leakage", () => {
  const codes = ["BAD_REQUEST", "FILE_NOT_FOUND", "UNSUPPORTED_IMAGE", "UNSUPPORTED_COLOR_SPACE", "DEPENDENCY_MISSING", "ENGINE_FAILURE",
    "NO_PROJECT", "NO_COMP", "NO_LAYER", "LAYER_NOT_FOUND", "NO_GRADE", "WRITE_DENIED", "AE_ERROR"];
  codes.forEach((code) => {
    const t = L.friendlyError({ code, message: "Traceback (most recent call last)" });
    assert.ok(t.length > 10 && !/Traceback|undefined|\[object/.test(t), code);
  });
  assert.match(L.friendlyError({ step: "frame", code: "AE_ERROR" }), /Frame/);
  assert.match(L.friendlyError({ code: "SOMETHING_NEW" }), /Coba lagi/);
});

test("warnings: known codes mapped, overridden kind silent, unknown falls back to message", () => {
  assert.match(L.friendlyWarning({ code: "APPROXIMATE_CURVE", message: "x" }), /D-Log/);
  assert.equal(L.friendlyWarning({ code: "KIND_OVERRIDDEN", message: "x" }), null);
  assert.equal(L.friendlyWarning({ code: "NEW_ONE", message: "hello" }), "hello");
});

test("setupModel: required missing is bad, optional is warn, command only when setup.sh can fix it", () => {
  const rep = {
    ready: false,
    checks: [
      { id: "venv", label: "Project virtualenv (.venv)", required: true, status: "missing", detail: "/x", fix: "./setup.sh" },
      { id: "csxs_debug_11", label: "x", required: false, status: "missing", detail: "unset", fix: "defaults write com.adobe.CSXS.11 PlayerDebugMode 1" },
      { id: "after_effects", label: "Adobe After Effects 2025", required: true, status: "ok", detail: "/Applications", fix: null },
    ],
  };
  const m = L.setupModel(rep, "/Users/me/peniruwarna");
  assert.equal(m.missingRequired, 1);
  assert.deepEqual(m.items.map((i) => i.status), ["bad", "warn", "ok"]);
  assert.equal(m.command, 'cd "/Users/me/peniruwarna" && ./setup.sh --link');
  const only = L.setupModel({ ready: false, checks: [{ id: "ae_script_files", label: "x", required: true, status: "warn", detail: "", fix: "AE > Settings" }] }, "/r");
  assert.equal(only.command, null);
});

test("contextModel covers empty states and live grade", () => {
  assert.equal(L.contextModel(null).state, "no_project");
  assert.equal(L.contextModel({ projectPath: null, comp: null, layer: null, grade: null }).state, "no_comp");
  assert.equal(L.contextModel({ projectPath: "/p.aep", comp: { id: 1 }, layer: null, grade: null }).state, "no_layer");
  const ok = L.contextModel({ projectPath: null, comp: { id: 1 }, layer: { ref: {} }, grade: { strength: 0.7, textureEnabled: true, grouped: false } });
  assert.deepEqual([ok.state, ok.canCreate, ok.hasGrade, ok.strength, ok.texture, ok.unsaved], ["ok", true, true, 70, true, true]);
  assert.equal(L.contextModel({ projectPath: "/p.aep", comp: { id: 1 }, layer: { ref: {} }, grade: null }).hasGrade, false);
});

test("createBlocker gives one reason in priority order", () => {
  const ok = L.contextModel({ projectPath: "/p", comp: { id: 1 }, layer: { ref: {} }, grade: null });
  const none = L.contextModel({ projectPath: "/p", comp: null, layer: null, grade: null });
  assert.equal(L.createBlocker({ ready: true, reference: {}, analyzing: false, context: ok }), null);
  assert.match(L.createBlocker({ ready: true, reference: null, analyzing: false, context: ok }), /referensi/);
  assert.match(L.createBlocker({ ready: true, reference: {}, analyzing: false, context: none }), /composition/);
  assert.match(L.createBlocker({ ready: true, reference: null, analyzing: true, context: ok }), /Membaca/);
  assert.match(L.createBlocker({ ready: false, reference: {}, analyzing: false, context: ok }), /setup/);
});

test("groupLogs keeps vendor order and engine order inside a vendor", () => {
  const g = L.groupLogs([{ vendor: "Generic", id: "a" }, { vendor: "Sony", id: "b" }, { vendor: "Fujifilm", id: "c" }, { vendor: "Sony", id: "d" }]);
  assert.deepEqual(g.map((x) => x.vendor), ["Generic", "Sony", "Fujifilm"]);
  assert.deepEqual(g[1].items.map((i) => i.id), ["b", "d"]);
});

test("STEPS match the bridge's onStep ids", () => {
  assert.deepEqual(L.STEPS.map((s) => s.id), ["context", "frame", "match", "grade"]);
});

// node --test cep/test/  (runs against the real Python engine; AE is faked)
"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("fs");
const os = require("os");
const path = require("path");
const bridge = require("../js/bridge.js");

const ROOT = path.resolve(__dirname, "..", "..");
const PALETTE = path.join(ROOT, "Film Color Palette");

test("repoRootFrom resolves the symlinked panel folder", () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "pw-link-"));
  const link = path.join(tmp, "peniruwarna");
  fs.symlinkSync(path.join(ROOT, "cep"), link);
  assert.equal(bridge.repoRootFrom(link), fs.realpathSync(ROOT));
});

test("safeName matches the engine output.name pattern", () => {
  const n = bridge.safeName("My Clip (final) v2.mp4", new Date(2026, 11, 6, 9, 5, 7));
  assert.equal(n, "My_Clip_final_v2_20261206_090507");
  assert.match(bridge.safeName("../../etc/passwd"), /^[A-Za-z0-9_-]{1,64}$/);
  assert.match(bridge.safeName("ÜÑÏ 日本"), /^[A-Za-z0-9_-]{1,64}$/);
});

test("engine: color-spaces envelope", async () => {
  const env = await bridge.engine(ROOT, "color-spaces", {});
  assert.equal(env.ok, true);
  assert.ok(env.data.logs.find((l) => l.id === "slog3"));
});

test("engine: errors stay inside the envelope", async () => {
  const env = await bridge.engine(ROOT, "analyze-reference", { path: "/nope.png" });
  assert.equal(env.ok, false);
  assert.equal(env.error.code, "FILE_NOT_FOUND");
});

test("engine: missing venv gives DEPENDENCY_MISSING", async () => {
  const env = await bridge.engine("/definitely/not/here", "color-spaces", {});
  assert.equal(env.error.code, "DEPENDENCY_MISSING");
});

test("preflight returns a report", async () => {
  const rep = await bridge.preflight(ROOT);
  assert.equal(rep.contract, "peniruwarna.preflight/1");
  assert.ok(rep.checks.some((c) => c.id === "engine_deps"));
});

test("jsx: garbage from host becomes AE_ERROR", async () => {
  const res = await bridge.jsx((s, cb) => cb("EvalScript error."), "ping");
  assert.equal(res.ok, false);
  assert.equal(res.error.code, "AE_ERROR");
});

test("jsx: request is double-encoded for evalScript", async () => {
  let seen = "";
  await bridge.jsx((s, cb) => { seen = s; cb('{"contract":"peniruwarna.jsx/1","ok":true,"command":"ping","data":{},"error":null}'); },
    "ping", { a: "x\"y" });
  assert.equal(seen, 'peniruwarna_dispatch("{\\"command\\":\\"ping\\",\\"args\\":{\\"a\\":\\"x\\\\\\"y\\"}}")');
});

test("createGradeFlow orchestrates context -> frame -> match -> grade", async () => {
  const lutDir = fs.mkdtempSync(path.join(os.tmpdir(), "pw-luts-"));
  const calls = [];
  const fakeAE = (script, cb) => {
    const req = JSON.parse(JSON.parse(script.slice("peniruwarna_dispatch(".length, -1)));
    calls.push(req.command);
    const ok = (data) => cb(JSON.stringify({ contract: "peniruwarna.jsx/1", ok: true, command: req.command, data, error: null }));
    if (req.command === "getContext") {
      ok({ projectPath: null, lutDir, comp: { id: 1 }, pwLayers: [],
        layer: { ref: { compId: 1, layerIndex: 1, layerName: "shot.mp4" }, sourcePath: null, isPW: false } });
    } else if (req.command === "exportFrame") {
      setTimeout(() => fs.copyFileSync(path.join(PALETTE, "images (6).jpeg"), req.args.outPath), 300); // async like AE
      ok({ path: req.args.outPath, async: true });
    } else if (req.command === "createGrade") {
      assert.ok(fs.existsSync(req.args.recipe.layers.filmMatch.presetPath));
      ok({ created: ["[PW] 01 - CST In"], lutAttach: { filmMatch: "preset" } });
    }
  };
  const steps = [];
  const out = await bridge.createGradeFlow({
    root: ROOT, evalScript: fakeAE, onStep: (s) => steps.push(s),
    reference: { path: path.join(PALETTE, "images (2).jpeg") },
    colorSpace: { log: "rec709", gamut: "rec709" },
    options: { strength: 0.7, separateSkin: true, protectSkin: true },
  });
  assert.deepEqual(calls, ["getContext", "exportFrame", "createGrade"]);
  assert.deepEqual(steps, ["context", "frame", "match", "grade"]);
  assert.equal(out.lutAttach.filmMatch, "preset");
  assert.ok(out.recipe.layers.filmMatch.lutPath.startsWith(lutDir));
});

test("createGradeFlow fails cleanly without a selected layer", async () => {
  const fakeAE = (s, cb) => cb(JSON.stringify({ contract: "peniruwarna.jsx/1", ok: true, command: "getContext",
    data: { projectPath: null, lutDir: "/tmp", comp: null, layer: null, pwLayers: [] }, error: null }));
  await assert.rejects(bridge.createGradeFlow({ root: ROOT, evalScript: fakeAE, reference: { path: "x" },
    colorSpace: { log: "rec709", gamut: "rec709" }, options: {} }), (e) => e.code === "NO_LAYER" && e.step === "context");
});

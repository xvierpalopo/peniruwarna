/*
 * Node bridge (CEP mixed-context, CommonJS). UI code talks ONLY to this module.
 *   engine(cmd, req)      -> Python CLI Envelope (contracts/engine.schema.json)
 *   preflight()           -> Pre-flight Report    (contracts/preflight.schema.json)
 *   jsx(cmd, args)        -> JSX Response         (contracts/jsx.schema.json)
 *   createGradeFlow(opts) -> getContext -> exportFrame -> engine match -> createGrade
 */
"use strict";

const { spawn } = require("child_process");
const fs = require("fs");
const os = require("os");
const path = require("path");

const ENGINE_CONTRACT = "peniruwarna.engine/1";
const JSX_CONTRACT = "peniruwarna.jsx/1";
const DEFAULT_TIMEOUT_MS = 120000;

function repoRootFrom(extensionPath) {
  // The panel folder is a symlink to <repo>/cep, so the repo is one level up from its real path.
  return path.dirname(fs.realpathSync(extensionPath));
}

function venvPython(root) {
  return path.join(root, ".venv", "bin", "python");
}

function run(cmd, args, { cwd, input, timeoutMs = DEFAULT_TIMEOUT_MS } = {}) {
  return new Promise((resolve) => {
    let child;
    try {
      child = spawn(cmd, args, { cwd, stdio: ["pipe", "pipe", "pipe"] });
    } catch (e) {
      resolve({ code: 127, stdout: "", stderr: String(e) });
      return;
    }
    let stdout = "";
    let stderr = "";
    const timer = setTimeout(() => child.kill("SIGKILL"), timeoutMs);
    child.stdout.on("data", (d) => (stdout += d));
    child.stderr.on("data", (d) => (stderr += d));
    child.on("error", (e) => {
      clearTimeout(timer);
      resolve({ code: 127, stdout, stderr: String(e) });
    });
    child.on("close", (code, signal) => {
      clearTimeout(timer);
      resolve({ code: signal ? 124 : code, stdout, stderr });
    });
    child.stdin.end(input || "");
  });
}

function failEnvelope(command, code, message, hint = null) {
  return { contract: ENGINE_CONTRACT, ok: false, command, data: null, warnings: [],
    error: { code, message, hint }, timingMs: 0 };
}

async function engine(root, command, request, opts = {}) {
  const py = venvPython(root);
  if (!fs.existsSync(py)) {
    return failEnvelope(command, "DEPENDENCY_MISSING", "Python environment not installed", "Run ./setup.sh");
  }
  const r = await run(py, ["-m", "peniruwarna_engine", command], {
    cwd: path.join(root, "engine"), input: JSON.stringify(request || {}), timeoutMs: opts.timeoutMs,
  });
  if (r.code === 124) return failEnvelope(command, "ENGINE_FAILURE", "Engine timed out");
  try {
    const env = JSON.parse(r.stdout);
    if (env.contract !== ENGINE_CONTRACT) throw new Error("wrong contract " + env.contract);
    return env;
  } catch (e) {
    return failEnvelope(command, "ENGINE_FAILURE", "Unreadable engine output: " + e.message,
      (r.stderr || "").split("\n").filter(Boolean).slice(-1)[0] || null);
  }
}

async function preflight(root) {
  const script = path.join(root, "engine", "peniruwarna_engine", "preflight.py");
  for (const py of [venvPython(root), "/usr/bin/python3", "python3"]) {
    if (py.startsWith("/") && !fs.existsSync(py)) continue;
    const r = await run(py, [script, "--repo", root], { timeoutMs: 30000 });
    if (r.code === 0) {
      try { return JSON.parse(r.stdout); } catch (e) { /* try next interpreter */ }
    }
  }
  return {
    contract: "peniruwarna.preflight/1", ready: false, repo: root,
    checks: [{ id: "python_runtime", label: "Python runtime", required: true, status: "missing",
      detail: "no python3 could run the pre-flight check", fix: "Install Python 3.14 from python.org, then run ./setup.sh" }],
    summary: { ok: 0, missing: 1, warn: 0, error: 0 },
  };
}

/* evalScript: (script, callback) => void, i.e. window.__adobe_cep__.evalScript */
function jsx(evalScript, command, args) {
  const req = JSON.stringify({ command, args: args || {} });
  return new Promise((resolve) => {
    evalScript("peniruwarna_dispatch(" + JSON.stringify(req) + ")", (raw) => {
      try {
        const res = JSON.parse(raw);
        if (res.contract !== JSX_CONTRACT) throw new Error("wrong contract");
        resolve(res);
      } catch (e) {
        resolve({ contract: JSX_CONTRACT, ok: false, command, data: null,
          error: { code: "AE_ERROR", message: "Host script did not answer (" + String(raw).slice(0, 120) + ")" } });
      }
    });
  });
}

function safeName(layerName, now = new Date()) {
  const base = String(layerName || "layer").replace(/\.[A-Za-z0-9]{2,4}$/, "")
    .replace(/[^A-Za-z0-9_-]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 40) || "layer";
  const p = (n) => String(n).padStart(2, "0");
  const stamp = `${now.getFullYear()}${p(now.getMonth() + 1)}${p(now.getDate())}_${p(now.getHours())}${p(now.getMinutes())}${p(now.getSeconds())}`;
  return `${base}_${stamp}`;
}

/* saveFrameToPng writes asynchronously: wait until the file exists and its size is stable. */
async function waitForFile(file, { timeoutMs = 30000, intervalMs = 200 } = {}) {
  const end = Date.now() + timeoutMs;
  let last = -1;
  while (Date.now() < end) {
    try {
      const size = fs.statSync(file).size;
      if (size > 0 && size === last) return true;
      last = size;
    } catch (e) { /* not there yet */ }
    await new Promise((r) => setTimeout(r, intervalMs));
  }
  return false;
}

class FlowError extends Error {
  constructor(step, error) {
    super(`${step}: ${error.message}`);
    this.step = step;
    this.code = error.code;
    this.hint = error.hint || null;
  }
}

/*
 * opts: { root, evalScript, reference: {path, kind}, colorSpace: {log, gamut},
 *         options: {strength, separateSkin, protectSkin}, lutPromptFallback, onStep }
 */
async function createGradeFlow(opts) {
  const step = opts.onStep || (() => {});
  step("context");
  const ctx = await jsx(opts.evalScript, "getContext");
  if (!ctx.ok) throw new FlowError("context", ctx.error);
  if (!ctx.data.layer) throw new FlowError("context", { code: "NO_LAYER", message: "Select the footage layer in a composition" });
  const layer = ctx.data.layer.ref;
  const name = safeName(layer.layerName);

  step("frame");
  const frameDir = path.join(os.tmpdir(), "peniruwarna", "frames");
  fs.mkdirSync(frameDir, { recursive: true });
  const framePath = path.join(frameDir, name + ".png");
  const exp = await jsx(opts.evalScript, "exportFrame", { layer, outPath: framePath });
  if (!exp.ok) throw new FlowError("frame", exp.error);
  if (!(await waitForFile(framePath))) throw new FlowError("frame", { code: "AE_ERROR", message: "AE did not write the frame" });

  step("match");
  const env = await engine(opts.root, "match", {
    source: { framePath, colorSpace: opts.colorSpace },
    reference: { path: opts.reference.path, kind: opts.reference.kind || "auto" },
    options: opts.options,
    output: { dir: ctx.data.lutDir, name },
  });
  if (!env.ok) throw new FlowError("match", env.error);

  step("grade");
  const g = await jsx(opts.evalScript, "createGrade", {
    layer, recipe: env.data, lutPromptFallback: opts.lutPromptFallback === true,
  });
  if (!g.ok) throw new FlowError("grade", g.error);
  return { recipe: env.data, warnings: env.warnings, created: g.data.created, lutAttach: g.data.lutAttach, layer };
}

module.exports = {
  repoRootFrom, venvPython, engine, preflight, jsx, safeName, waitForFile, createGradeFlow, FlowError,
};

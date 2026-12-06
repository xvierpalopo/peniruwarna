/*
 * Pure panel logic (no DOM, no CEP): copy, error mapping and state derivation.
 * main.js renders it; cep/test/panel-logic.test.js covers it with node:test.
 * Control names stay in English (Pocket Grade vocabulary); guidance is Indonesian.
 */
"use strict";

const IMAGE_EXT = /\.(jpe?g|png|webp)$/i;

const KIND_LABELS = { film_still: "Film Still", palette_card: "Palette Card", swatch_only: "Swatch Only" };

/* createGradeFlow reports these step ids in this order. */
const STEPS = [
  { id: "context", label: "Membaca composition" },
  { id: "frame", label: "Mengambil frame dari After Effects" },
  { id: "match", label: "Menghitung warna" },
  { id: "grade", label: "Membuat layer grade" },
];

const SETUP_LABELS = {
  python_runtime: "Python terpasang",
  venv: "Lingkungan Python (.venv)",
  engine_deps: "Paket warna (numpy, OpenCV)",
  face_model: "Model deteksi wajah",
  after_effects: "After Effects 2025 ditemukan",
  csxs_debug_11: "Panel boleh dimuat (CSXS 11)",
  csxs_debug_12: "Panel boleh dimuat (CSXS 12)",
  cep_link: "Panel terpasang di After Effects",
  ae_script_files: "Skrip boleh menulis file",
};

/* Checks that ./setup.sh --link repairs by itself. */
const SETUP_SCRIPT_FIXES = new Set(["venv", "engine_deps", "python_runtime", "cep_link", "csxs_debug_11", "csxs_debug_12"]);

const ERROR_TEXT = {
  NO_PROJECT: "Belum ada project terbuka di After Effects.",
  NO_COMP: "Belum ada composition aktif. Buka composition, lalu pilih layer footage.",
  NO_LAYER: "Pilih satu layer footage di timeline dulu.",
  LAYER_NOT_FOUND: "Layer tidak ketemu. Pilih ulang layer footage.",
  NO_GRADE: "Belum ada grade di composition ini. Klik Create Grade dulu.",
  WRITE_DENIED: "After Effects tidak boleh menulis file. Aktifkan Settings › Scripting & Expressions › Allow Scripts to Write Files.",
  AE_ERROR: "After Effects tidak menjawab. Coba lagi.",
  BAD_REQUEST: "Permintaan tidak valid. Coba lagi, atau pilih ulang referensi.",
  FILE_NOT_FOUND: "File gambar tidak ditemukan. Pilih referensi lagi.",
  UNSUPPORTED_IMAGE: "Gambar tidak bisa dibaca. Pakai JPEG, PNG, atau WEBP.",
  UNSUPPORTED_COLOR_SPACE: "Kombinasi kamera dan gamut ini belum didukung.",
  DEPENDENCY_MISSING: "Engine warna belum terpasang. Jalankan setup, lalu Cek Ulang.",
  ENGINE_FAILURE: "Engine gagal menghitung warna. Coba lagi atau pilih gambar lain.",
};

const WARNING_TEXT = {
  NO_FACE_DETECTED: "Tidak ada wajah di footage. Warna kulit hanya mengikuti kurva tone.",
  NO_REFERENCE_FACE: "Referensi tanpa wajah. Warna kulit tetap seperti aslinya.",
  APPROXIMATE_CURVE: "D-Log M memakai kurva & matriks hasil ukur (Osmo Action 6), bukan rumus resmi DJI. Kamera DJI lain bisa sedikit meleset.",
  LOW_CONFIDENCE: "Tipe referensi kurang pasti. Ganti manual bila badge-nya salah.",
  KIND_OVERRIDDEN: null, /* the user did this on purpose */
};

function fileUrl(p) {
  return "file://" + String(p).split("/").map(encodeURIComponent).join("/");
}

function isImagePath(p) {
  return IMAGE_EXT.test(String(p || ""));
}

function clampPercent(v, fallback) {
  if (v === "" || v === null || v === undefined) return fallback;
  const n = Math.round(Number(v));
  if (!Number.isFinite(n)) return fallback;
  return Math.min(100, Math.max(0, n));
}

function kindLabel(kind) {
  return KIND_LABELS[kind] || "Auto";
}

/* err: engine/JSX error {code, message} or a bridge FlowError {step, code}. */
function friendlyError(err) {
  const code = err && err.code;
  if (err && err.step === "frame" && (code === "AE_ERROR" || !code)) {
    return "Frame dari After Effects tidak terbaca. Cek posisi playhead, lalu coba lagi.";
  }
  return ERROR_TEXT[code] || "Ada yang tidak beres. Coba lagi.";
}

function friendlyWarning(w) {
  if (w && Object.prototype.hasOwnProperty.call(WARNING_TEXT, w.code)) return WARNING_TEXT[w.code];
  return w && w.message ? String(w.message) : null;
}

/* Preflight report -> checklist for the setup view. */
function setupModel(report, repo) {
  const items = (report.checks || []).map((c) => ({
    id: c.id,
    label: SETUP_LABELS[c.id] || c.label,
    status: c.status === "ok" ? "ok" : (c.required ? "bad" : "warn"),
    required: !!c.required,
    detail: c.detail || "",
    fix: c.fix || null,
  }));
  const open = items.filter((i) => i.status !== "ok");
  const needsScript = open.some((i) => SETUP_SCRIPT_FIXES.has(i.id));
  return {
    ready: !!report.ready,
    items,
    missingRequired: open.filter((i) => i.status === "bad").length,
    command: needsScript ? `cd "${repo}" && ./setup.sh --link` : null,
  };
}

/*
 * Active AE context -> what the panel can do now.
 * Returns {state: 'ok'|'no_project'|'no_comp'|'no_layer', text, canCreate, hasGrade, grouped, strength, texture}.
 */
function contextModel(ctx) {
  const base = { state: "ok", text: "", canCreate: false, hasGrade: false, grouped: false, strength: null, texture: false, unsaved: false };
  if (!ctx) return Object.assign(base, { state: "no_project", text: ERROR_TEXT.NO_PROJECT });
  const m = Object.assign(base, { unsaved: !ctx.projectPath });
  if (ctx.grade) Object.assign(m, { hasGrade: true, grouped: !!ctx.grade.grouped, strength: Math.round(ctx.grade.strength * 100), texture: !!ctx.grade.textureEnabled });
  if (!ctx.comp) return Object.assign(m, { state: "no_comp", text: ERROR_TEXT.NO_COMP });
  if (!ctx.layer) return Object.assign(m, { state: "no_layer", text: ERROR_TEXT.NO_LAYER });
  m.canCreate = true;
  return m;
}

function unsavedNote(ctx) {
  return ctx && !ctx.projectPath
    ? "Project belum disimpan. LUT sementara ada di ~/Library/Application Support/peniruwarna/luts."
    : null;
}

/* Cameras grouped by vendor for <optgroup>, keeping engine order inside each group. */
function groupLogs(logs) {
  const groups = [];
  logs.forEach((l) => {
    let g = groups.find((x) => x.vendor === l.vendor);
    if (!g) { g = { vendor: l.vendor, items: [] }; groups.push(g); }
    g.items.push(l);
  });
  return groups;
}

/* Why Create Grade is disabled, in one short line; null when it can run. */
function createBlocker({ ready, reference, analyzing, context }) {
  if (!ready) return "Selesaikan setup dulu.";
  if (analyzing) return "Membaca referensi…";
  if (!reference) return "Pilih gambar referensi dulu.";
  if (context.state !== "ok") return context.text;
  return null;
}

module.exports = {
  STEPS, KIND_LABELS, fileUrl, isImagePath, clampPercent, kindLabel, friendlyError, friendlyWarning,
  setupModel, contextModel, unsavedNote, groupLogs, createBlocker,
};

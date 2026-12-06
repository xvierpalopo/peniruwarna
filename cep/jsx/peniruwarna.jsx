/*
 * peniruwarna.jsx - After Effects 2025 host core (ExtendScript, ES3-safe).
 * Contract: contracts/jsx.schema.json (peniruwarna.jsx/1).
 * Entry point: peniruwarna_dispatch(requestJsonString) -> responseJsonString
 *
 * ES3 rules: no let/const/arrow, no Array#forEach/map/indexOf, no JSON object,
 * no String#trim, no trailing commas. Checked by scripts/check-jsx-es3.mjs.
 */

var PW_JSX_VERSION = "0.1.0";
var PW_CONTRACT = "peniruwarna.jsx/1";
var PW_PREFIX = "[PW] ";
var PW_LABEL = 14;
var PW_NAMES = {
    cstIn: "[PW] 01 - CST In",
    preBalance: "[PW] 02 - Pre-Balance",
    filmMatch: "[PW] 03 - Film Match",
    skinTweak: "[PW] 04 - Skin & Color Tweak",
    filmTexture: "[PW] 05 - Film Texture"
};
var PW_GROUP_PREFIX = PW_PREFIX + "Graded - ";
var PW_ORDER = ["cstIn", "preBalance", "filmMatch", "skinTweak", "filmTexture"];

/* ------------------------------------------------------------------ JSON (ES3) */

function pw_quote(s) {
    var out = "\"", i, c, code, hex;
    for (i = 0; i < s.length; i++) {
        c = s.charAt(i);
        code = s.charCodeAt(i);
        if (c === "\"" || c === "\\") { out += "\\" + c; }
        else if (c === "\n") { out += "\\n"; }
        else if (c === "\r") { out += "\\r"; }
        else if (c === "\t") { out += "\\t"; }
        else if (code < 32 || code > 126) {
            hex = code.toString(16);
            while (hex.length < 4) { hex = "0" + hex; }
            out += "\\u" + hex;
        } else { out += c; }
    }
    return out + "\"";
}

function pw_stringify(v) {
    var parts, k, i;
    if (v === null || v === undefined) { return "null"; }
    if (typeof v === "string") { return pw_quote(v); }
    if (typeof v === "number") { return isFinite(v) ? String(v) : "null"; }
    if (typeof v === "boolean") { return v ? "true" : "false"; }
    if (v instanceof Array) {
        parts = [];
        for (i = 0; i < v.length; i++) { parts.push(pw_stringify(v[i])); }
        return "[" + parts.join(",") + "]";
    }
    parts = [];
    for (k in v) {
        if (v.hasOwnProperty(k) && typeof v[k] !== "function") {
            parts.push(pw_quote(k) + ":" + pw_stringify(v[k]));
        }
    }
    return "{" + parts.join(",") + "}";
}

/* Strict recursive-descent JSON parser: never eval()s panel input. */
function pw_parse(text) {
    var at = 0;
    function fail(msg) { throw new Error("JSON " + msg + " at " + at); }
    function ws() { while (at < text.length && " \t\r\n".indexOf(text.charAt(at)) >= 0) { at++; } }
    function str() {
        var out = "", c, h;
        at++;
        while (at < text.length) {
            c = text.charAt(at++);
            if (c === "\"") { return out; }
            if (c === "\\") {
                c = text.charAt(at++);
                if (c === "u") {
                    h = text.substr(at, 4);
                    if (!/^[0-9a-fA-F]{4}$/.test(h)) { fail("bad \\u"); }
                    out += String.fromCharCode(parseInt(h, 16));
                    at += 4;
                } else if (c === "n") { out += "\n"; }
                else if (c === "r") { out += "\r"; }
                else if (c === "t") { out += "\t"; }
                else if (c === "b") { out += "\b"; }
                else if (c === "f") { out += "\f"; }
                else { out += c; }
            } else { out += c; }
        }
        fail("unterminated string");
    }
    function value() {
        var c, obj, arr, key, m;
        ws();
        c = text.charAt(at);
        if (c === "{") {
            obj = {};
            at++; ws();
            if (text.charAt(at) === "}") { at++; return obj; }
            while (true) {
                ws();
                if (text.charAt(at) !== "\"") { fail("expected key"); }
                key = str(); ws();
                if (text.charAt(at++) !== ":") { fail("expected :"); }
                obj[key] = value(); ws();
                c = text.charAt(at++);
                if (c === "}") { return obj; }
                if (c !== ",") { fail("expected , or }"); }
            }
        }
        if (c === "[") {
            arr = [];
            at++; ws();
            if (text.charAt(at) === "]") { at++; return arr; }
            while (true) {
                arr.push(value()); ws();
                c = text.charAt(at++);
                if (c === "]") { return arr; }
                if (c !== ",") { fail("expected , or ]"); }
            }
        }
        if (c === "\"") { return str(); }
        if (text.substr(at, 4) === "true") { at += 4; return true; }
        if (text.substr(at, 5) === "false") { at += 5; return false; }
        if (text.substr(at, 4) === "null") { at += 4; return null; }
        m = /^-?\d+(\.\d+)?([eE][+\-]?\d+)?/.exec(text.substr(at, 40));
        if (m) { at += m[0].length; return parseFloat(m[0]); }
        fail("unexpected '" + c + "'");
    }
    var result = value();
    ws();
    if (at !== text.length) { fail("trailing data"); }
    return result;
}

/* ------------------------------------------------------------------ helpers */

function PwError(code, message) { this.code = code; this.message = message; }

function pw_startsWith(s, prefix) { return String(s).substr(0, prefix.length) === prefix; }

function pw_isPW(layer) { return pw_startsWith(layer.name, PW_PREFIX); }

function pw_requireProject() {
    if (!app.project) { throw new PwError("NO_PROJECT", "No project is open"); }
}

function pw_compById(id) {
    var item;
    pw_requireProject();
    item = app.project.itemByID(id);
    if (!item || !(item instanceof CompItem)) { throw new PwError("NO_COMP", "Composition " + id + " not found"); }
    return item;
}

/* LayerRef -> {comp, layer}. Name is re-checked so a reordered timeline cannot hit the wrong layer. */
function pw_resolveLayer(ref) {
    var comp, layer, i;
    if (!ref || typeof ref.compId !== "number") { throw new PwError("BAD_REQUEST", "layer.compId is required"); }
    comp = pw_compById(ref.compId);
    if (ref.layerIndex >= 1 && ref.layerIndex <= comp.numLayers) {
        layer = comp.layer(ref.layerIndex);
        if (layer.name === ref.layerName) { return { comp: comp, layer: layer }; }
    }
    for (i = 1; i <= comp.numLayers; i++) {
        if (comp.layer(i).name === ref.layerName && !pw_isPW(comp.layer(i))) { return { comp: comp, layer: comp.layer(i) }; }
    }
    throw new PwError("LAYER_NOT_FOUND", "Layer '" + ref.layerName + "' not found in '" + comp.name + "'");
}

function pw_layerRef(comp, layer) {
    return { compId: comp.id, layerIndex: layer.index, layerName: layer.name };
}

function pw_sourcePath(layer) {
    try {
        if (layer.source && layer.source.file) { return layer.source.file.fsName; }
    } catch (e) { /* solids, text, shapes have no file */ }
    return null;
}

function pw_lutDir() {
    if (app.project && app.project.file) { return app.project.file.parent.fsName + "/peniruwarna_luts"; }
    return Folder.userData.fsName + "/peniruwarna/luts";
}

function pw_pwLayerNames(comp) {
    var names = [], i;
    for (i = 1; i <= comp.numLayers; i++) {
        if (pw_isPW(comp.layer(i))) { names.push(comp.layer(i).name); }
    }
    return names;
}

function pw_effects(layer) { return layer.property("ADBE Effect Parade"); }

function pw_set(effect, matchName, value) {
    var p = effect.property(matchName);
    if (!p) { throw new PwError("AE_ERROR", "Missing effect property " + matchName); }
    p.setValue(value);
    return p;
}

/* A [PW] Graded precomp holds the user's footage: it is never a grade layer and must not be deleted. */
function pw_isGroup(layer) {
    return pw_startsWith(layer.name, PW_GROUP_PREFIX) && layer.source instanceof CompItem;
}

function pw_removePWLayers(comp) {
    var removed = 0, i;
    for (i = comp.numLayers; i >= 1; i--) {
        if (pw_isPW(comp.layer(i)) && !pw_isGroup(comp.layer(i))) { comp.layer(i).remove(); removed++; }
    }
    return removed;
}

function pw_findByName(comp, name) {
    var i;
    for (i = 1; i <= comp.numLayers; i++) {
        if (comp.layer(i).name === name) { return comp.layer(i); }
    }
    return null;
}

/* Where the grade lives: the comp itself, or a [PW] Graded precomp inside it. */
function pw_gradeComp(comp) {
    var i, L;
    if (pw_findByName(comp, PW_NAMES.filmMatch)) { return { comp: comp, grouped: false }; }
    for (i = 1; i <= comp.numLayers; i++) {
        L = comp.layer(i);
        if (pw_isGroup(L) && pw_findByName(L.source, PW_NAMES.filmMatch)) { return { comp: L.source, grouped: true }; }
    }
    return null;
}

/* Solids created for [PW] adjustment layers that nothing uses any more. */
function pw_removeOrphanSolids() {
    var removed = 0, i, item;
    for (i = app.project.numItems; i >= 1; i--) {
        item = app.project.item(i);
        if (item instanceof FootageItem && pw_startsWith(item.name, PW_PREFIX) &&
                item.mainSource instanceof SolidSource && item.usedIn.length === 0) {
            item.remove();
            removed++;
        }
    }
    return removed;
}

function pw_addAdjustment(comp, target, name, above) {
    var L = comp.layers.addSolid([1, 1, 1], name, comp.width, comp.height, comp.pixelAspect, comp.duration);
    L.adjustmentLayer = true;
    L.label = PW_LABEL;
    L.moveBefore(above);
    L.inPoint = target.inPoint;
    L.outPoint = target.outPoint;
    L.comment = "peniruwarna " + PW_JSX_VERSION;
    return L;
}

function pw_selectOnly(L) {
    var comp = L.containingComp, i;
    for (i = 1; i <= comp.numLayers; i++) {
        if (comp.layer(i).selected) { comp.layer(i).selected = false; }
    }
    L.selected = true;
}

/* Attach a LUT: generated .ffx preset first (silent), AE file prompt as fallback. */
function pw_attachLut(L, presetPath, allowPrompt) {
    var before = pw_effects(L).numProperties, f;
    if (presetPath) {
        f = new File(presetPath);
        if (f.exists) {
            try {
                /* AE 25 applies presets to the SELECTED layers, not just to L. */
                pw_selectOnly(L);
                L.applyPreset(f);
                /* applyPreset invalidates earlier property references: fetch again. */
                if (pw_effects(L).numProperties > before) { return "preset"; }
            } catch (e) { /* fall through to prompt */ }
        }
    }
    if (allowPrompt) {
        pw_effects(L).addProperty("ADBE Apply Color LUT2"); /* AE opens its LUT file dialog */
        return "prompt";
    }
    return "skipped";
}

/* ------------------------------------------------------------------ commands */

function pw_cmd_ping() {
    return { aeVersion: app.version, jsxVersion: PW_JSX_VERSION };
}

function pw_cmd_getContext() {
    var comp, layer = null, sel, i, below;
    var data = { projectPath: null, lutDir: pw_lutDir(), comp: null, layer: null, pwLayers: [], grade: null };
    var g;
    if (!app.project) { return data; }
    data.projectPath = app.project.file ? app.project.file.fsName : null;
    comp = app.project.activeItem;
    if (!(comp instanceof CompItem)) { return data; }
    data.comp = { id: comp.id, name: comp.name, width: comp.width, height: comp.height,
        time: comp.time, frameRate: comp.frameRate };
    data.pwLayers = pw_pwLayerNames(comp);
    g = pw_gradeComp(comp);
    if (g) {
        data.grade = {
            strength: pw_findByName(g.comp, PW_NAMES.filmMatch).property("ADBE Transform Group").property("ADBE Opacity").value / 100,
            textureEnabled: pw_findByName(g.comp, PW_NAMES.filmTexture) ? pw_findByName(g.comp, PW_NAMES.filmTexture).enabled : false,
            grouped: g.grouped
        };
    }
    sel = comp.selectedLayers;
    for (i = 0; i < sel.length; i++) {
        if (!pw_isPW(sel[i])) { layer = sel[i]; break; }
    }
    if (!layer && sel.length && pw_isGroup(sel[0])) { return data; }
    if (!layer && sel.length) {
        /* A [PW] layer is selected: the graded footage is the first non-[PW] layer below it. */
        for (below = sel[0].index + 1; below <= comp.numLayers; below++) {
            if (!pw_isPW(comp.layer(below))) { layer = comp.layer(below); break; }
        }
    }
    if (layer) {
        data.layer = { ref: pw_layerRef(comp, layer), sourcePath: pw_sourcePath(layer), isPW: pw_isPW(layer) };
    }
    return data;
}

function pw_cmd_exportFrame(args) {
    var r = pw_resolveLayer(args.layer), comp = r.comp, target = r.layer;
    var states = [], i, L;
    if (!args.outPath) { throw new PwError("BAD_REQUEST", "outPath is required"); }
    for (i = 1; i <= comp.numLayers; i++) {
        L = comp.layer(i);
        states.push({ enabled: L.enabled, solo: L.solo });
    }
    try {
        for (i = 1; i <= comp.numLayers; i++) {
            L = comp.layer(i);
            if (L.solo) { L.solo = false; }
            L.enabled = (L === target);
        }
        target.enabled = true;
        try {
            /* AE 25: captures state now, writes the PNG asynchronously and throws a bogus
               "Object of type Object found..." error even on success. The bridge polls the file. */
            comp.saveFrameToPng(comp.time, new File(args.outPath));
        } catch (e) { /* see above */ }
    } finally {
        for (i = 1; i <= comp.numLayers; i++) {
            L = comp.layer(i);
            if (L.enabled !== states[i - 1].enabled) { L.enabled = states[i - 1].enabled; }
            if (states[i - 1].solo) { L.solo = true; }
        }
    }
    return { path: args.outPath, time: comp.time, async: true };
}

function pw_cmd_createGrade(args) {
    var r = pw_resolveLayer(args.layer), comp = r.comp, target = r.layer;
    var rec = args.recipe, layers, made = {}, created = [], attach = {}, above = target;
    var i, key, L, fx, stops, tex;
    if (!rec || !rec.layers) { throw new PwError("BAD_REQUEST", "recipe.layers is required"); }
    layers = rec.layers;
    pw_removePWLayers(comp);
    for (i = 0; i < PW_ORDER.length; i++) {
        key = PW_ORDER[i];
        L = pw_addAdjustment(comp, target, PW_NAMES[key], above);
        made[key] = L;
        created.push(L.name);
        above = L;
    }
    /* 01 CST In */
    if (layers.cstIn && !layers.cstIn.identity) {
        attach.cstIn = pw_attachLut(made.cstIn, layers.cstIn.presetPath, args.lutPromptFallback === true);
    } else {
        attach.cstIn = "identity";
        made.cstIn.comment = "peniruwarna: Rec.709 source, no transform needed";
    }
    /* 02 Pre-Balance: Exposure, individual channels, gain on encoded values */
    stops = layers.preBalance.channelStops;
    fx = pw_effects(made.preBalance).addProperty("ADBE Exposure2");
    pw_set(fx, "ADBE Exposure2-0001", 2);
    pw_set(fx, "ADBE Exposure2-0008", stops[0]);
    pw_set(fx, "ADBE Exposure2-0013", stops[1]);
    pw_set(fx, "ADBE Exposure2-0018", stops[2]);
    pw_set(fx, "ADBE Exposure2-0022", layers.preBalance.bypassLinear ? 1 : 0);
    /* 03 Film Match: LUT + live strength as layer opacity */
    attach.filmMatch = pw_attachLut(made.filmMatch, layers.filmMatch.presetPath, args.lutPromptFallback === true);
    made.filmMatch.property("ADBE Transform Group").property("ADBE Opacity").setValue(layers.filmMatch.opacity);
    /* 04 Skin & Color Tweak: neutral slot for selective fine-tuning */
    pw_effects(made.skinTweak).addProperty("ADBE HUE SATURATION");
    if (layers.skinTweak && layers.skinTweak.skinHueDeg !== null && layers.skinTweak.skinHueDeg !== undefined) {
        made.skinTweak.comment = "peniruwarna: skin hue " + layers.skinTweak.skinHueDeg + " deg (OKLab)";
    }
    /* 05 Film Texture: glow/halation + grain, created switched off */
    tex = layers.filmTexture;
    fx = pw_effects(made.filmTexture).addProperty("ADBE Glo2");
    pw_set(fx, "ADBE Glo2-0002", 204);
    pw_set(fx, "ADBE Glo2-0003", tex.glowRadius);
    pw_set(fx, "ADBE Glo2-0004", tex.glowIntensity);
    fx = pw_effects(made.filmTexture).addProperty("VISINF Grain Implant");
    pw_set(fx, "VISINF Grain Implant-0021", 3); /* Viewing Mode: Final Output (default shows a preview box) */
    pw_set(fx, "VISINF Grain Implant-0008", tex.grainIntensity);
    made.filmTexture.enabled = tex.enabled === true;
    pw_selectOnly(target);
    return { created: created, lutAttach: attach };
}

function pw_cmd_restoreOriginal(args) {
    var comp = pw_compById(args.compId), layers = 0, i, L, name;
    /* A grouped grade wraps the footage: strip the grade inside the precomp, never delete the precomp. */
    for (i = 1; i <= comp.numLayers; i++) {
        L = comp.layer(i);
        if (pw_isGroup(L)) {
            layers += pw_removePWLayers(L.source);
            name = L.name.substr(PW_GROUP_PREFIX.length) || "footage";
            L.source.name = name + " precomp";
            L.name = name;
        }
    }
    layers += pw_removePWLayers(comp);
    return { removedLayers: layers, removedSolids: pw_removeOrphanSolids() };
}

function pw_cmd_setStrength(args) {
    var g = pw_gradeComp(pw_compById(args.compId)), v = args.opacity;
    if (typeof v !== "number" || v < 0 || v > 100) { throw new PwError("BAD_REQUEST", "opacity must be a number from 0 to 100"); }
    if (!g) { throw new PwError("NO_GRADE", "No peniruwarna grade in this composition"); }
    pw_findByName(g.comp, PW_NAMES.filmMatch).property("ADBE Transform Group").property("ADBE Opacity").setValue(v);
    return { opacity: v };
}

function pw_cmd_setTexture(args) {
    var g = pw_gradeComp(pw_compById(args.compId)), L;
    if (typeof args.enabled !== "boolean") { throw new PwError("BAD_REQUEST", "enabled must be true or false"); }
    L = g ? pw_findByName(g.comp, PW_NAMES.filmTexture) : null;
    if (!L) { throw new PwError("NO_GRADE", "No peniruwarna grade in this composition"); }
    L.enabled = args.enabled;
    return { enabled: args.enabled };
}

function pw_cmd_groupGrade(args) {
    var r = pw_resolveLayer(args.layer), comp = r.comp, target = r.layer;
    var idx = [], i, name, newComp;
    for (i = 1; i <= comp.numLayers; i++) {
        if ((pw_isPW(comp.layer(i)) && !pw_isGroup(comp.layer(i))) || comp.layer(i) === target) { idx.push(i); }
    }
    if (idx.length < 2) { throw new PwError("BAD_REQUEST", "No [PW] grade above '" + target.name + "'"); }
    name = PW_PREFIX + "Graded - " + target.name;
    newComp = comp.layers.precompose(idx, name, true);
    return { compId: newComp.id, compName: newComp.name, layerCount: newComp.numLayers };
}

var PW_COMMANDS = {
    ping: { fn: pw_cmd_ping, undo: false },
    getContext: { fn: pw_cmd_getContext, undo: false },
    exportFrame: { fn: pw_cmd_exportFrame, undo: false },
    createGrade: { fn: pw_cmd_createGrade, undo: true },
    restoreOriginal: { fn: pw_cmd_restoreOriginal, undo: true },
    groupGrade: { fn: pw_cmd_groupGrade, undo: true },
    setStrength: { fn: pw_cmd_setStrength, undo: true },
    setTexture: { fn: pw_cmd_setTexture, undo: true }
};

/* ------------------------------------------------------------------ entry */

function peniruwarna_dispatch(requestJson) {
    var req = null, cmd, entry, data;
    var res = { contract: PW_CONTRACT, ok: false, command: "", data: null, error: null };
    try {
        req = pw_parse(String(requestJson));
        cmd = req.command;
        res.command = String(cmd);
        if (!PW_COMMANDS.hasOwnProperty(cmd)) { throw new PwError("BAD_REQUEST", "Unknown command: " + cmd); }
        entry = PW_COMMANDS[cmd];
        if (entry.undo) { pw_requireProject(); app.beginUndoGroup("peniruwarna: " + cmd); }
        try {
            data = entry.fn(req.args || {});
        } finally {
            if (entry.undo) { app.endUndoGroup(); }
        }
        res.ok = true;
        res.data = data;
    } catch (e) {
        res.error = (e instanceof PwError) ? { code: e.code, message: e.message }
            : { code: (req === null ? "BAD_REQUEST" : "AE_ERROR"), message: String(e) + (e.line ? " (line " + e.line + ")" : "") };
    }
    return pw_stringify(res);
}

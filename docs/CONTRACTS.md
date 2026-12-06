# Contracts

Machine-readable source of truth: `contracts/*.schema.json` (JSON Schema 2020-12 subset). This page is the human summary.

```
CEP UI ──require──▶ Node bridge ──spawn/stdin──▶ Python engine     (peniruwarna.engine/1)
                         │      ◀──stdout JSON──
                         ├──evalScript──▶ ExtendScript host        (peniruwarna.jsx/1)
                         └──spawn──▶ preflight.py (any python3)    (peniruwarna.preflight/1)
```

## 1. Engine — `peniruwarna.engine/1`
`.venv/bin/python -m peniruwarna_engine <command>` (cwd `engine/`). Request JSON on stdin (or `--request FILE`). Stdout = exactly one **Envelope**; exit 0 if `ok`, 1 otherwise.

```json
{"contract":"peniruwarna.engine/1","ok":true,"command":"match","data":{...},"warnings":[],"error":null,"timingMs":612.3}
```

| Command | Request | `data` |
|---|---|---|
| `preflight` | `{}` | pre-flight Report |
| `color-spaces` | `{}` | `{logs:[{id,label,vendor,defaultGamut,approximate}], gamuts:[{id,label}]}` |
| `analyze-reference` | `{path, kind?}` | ReferenceAnalysis `{path,kind,detectedKind,confidence,size,sceneRect,stripRect,swatches[],faces[]}` |
| `list-references` | `{dir}` | `{dir, items:[{path,name,detectedKind,confidence}]}` |
| `match` | `{source:{framePath,colorSpace:{log,gamut}}, reference:{path,kind?}, options:{strength,separateSkin,protectSkin}, output:{dir,name,previewPath?}}` | GradeRecipe |

GradeRecipe `layers`:
- `cstIn {identity, lutPath, presetPath, from, to:"rec709"}`
- `preBalance {exposureStops, wbGains[3], channelStops[3], bypassLinear:true}`
- `filmMatch {lutPath, presetPath, lutSize:33, strength, opacity}` (opacity = strength × 100)
- The CST LUT (`cstIn.lutPath` / `presetPath`) is 65³ since Tahap 3 (33³ erred up to 0.079 in log highlights); the match LUT stays 33³.
- `skinTweak {separateSkin, protectSkin, active, skinHueDeg, referenceSkinHueDeg}`
- `filmTexture {enabled:false, grainIntensity, glowRadius, glowIntensity}`

plus `lutStats {min ≥ 0, max ≤ 1, nanCount: 0, clippedFraction}`.

Error codes: `BAD_REQUEST` (schema violation, unknown command, bad JSON), `FILE_NOT_FOUND`, `UNSUPPORTED_IMAGE`, `UNSUPPORTED_COLOR_SPACE`, `DEPENDENCY_MISSING`, `ENGINE_FAILURE`.
Warning codes: `NO_FACE_DETECTED`, `NO_REFERENCE_FACE`, `APPROXIMATE_CURVE` (D-Log M), `KIND_OVERRIDDEN`, `LOW_CONFIDENCE`.

Security: every request is validated against the schema at the boundary; `additionalProperties:false`; `output.name` must match `^[A-Za-z0-9_-]{1,64}$` (no path traversal).

## 2. Host — `peniruwarna.jsx/1`
Panel calls `evalScript('peniruwarna_dispatch(' + JSON.stringify(JSON.stringify({command, args})) + ')')`; the host returns a JSON string:

```json
{"contract":"peniruwarna.jsx/1","ok":true,"command":"createGrade","data":{...},"error":null}
```

| Command | args | data |
|---|---|---|
| `ping` | — | `{aeVersion, jsxVersion}` |
| `getContext` | — | `{projectPath, lutDir, comp, layer:{ref:LayerRef, sourcePath, isPW}, pwLayers[], grade:{strength, textureEnabled, grouped}\|null}` |
| `exportFrame` | `{layer, outPath}` | `{path, time, async:true}` — bridge polls the file |
| `createGrade` | `{layer, recipe, lutPromptFallback?}` | `{created[], lutAttach:{cstIn, filmMatch}}` (`preset`, `prompt`, `skipped`, `identity`) |
| `restoreOriginal` | `{compId}` | `{removedLayers, removedSolids}` — a grouped grade is un-graded in place; the footage layer is never deleted |
| `setStrength` | `{compId, opacity 0..100}` | `{opacity}` — sets `[PW] 03` opacity, also inside a grouped grade |
| `setTexture` | `{compId, enabled}` | `{enabled}` — switches `[PW] 05` |
| `groupGrade` | `{layer}` | `{compId, compName, layerCount}` |

`LayerRef = {compId, layerIndex, layerName}`; the host re-checks the name. Mutating commands run inside one undo group. Error codes: `BAD_REQUEST`, `NO_PROJECT`, `NO_COMP`, `NO_LAYER`, `LAYER_NOT_FOUND`, `NO_GRADE`, `WRITE_DENIED`, `AE_ERROR`.

## 3. Pre-flight — `peniruwarna.preflight/1`
Printed by `./setup.sh` and `python3 engine/peniruwarna_engine/preflight.py [--repo PATH]` (stdlib only).

```json
{"contract":"peniruwarna.preflight/1","ready":true,"repo":"...","checks":[{"id":"engine_deps","label":"...","required":true,"status":"ok","detail":"...","fix":null}],"summary":{"ok":9,"missing":0,"warn":0,"error":0}}
```

Check ids: `python_runtime`, `venv`, `engine_deps`, `face_model`, `after_effects`, `csxs_debug_11`, `csxs_debug_12`, `cep_link`, `ae_script_files`. `ready` = every `required` check is `ok`. `fix` is a shell command or AE menu path the UI can show as-is.

## Bridge API (`cep/js/bridge.js`)
`engine(root, cmd, req)`, `preflight(root)`, `jsx(evalScript, cmd, args)`, `createGradeFlow({root, evalScript, reference, colorSpace, options, lutPromptFallback, onStep})` → `{recipe, warnings, created, lutAttach, layer}`; failures throw `FlowError {step, code, hint}` with step ∈ `context | frame | match | grade`.

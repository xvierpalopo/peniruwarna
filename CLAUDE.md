# peniruwarna

After Effects 2025 (macOS Apple Silicon) CEP panel that copies the colour look of a film reference onto footage, in the spirit of Resolve's Pocket Grade Copycat but native to AE.

## Architecture

```
CEP panel (cep/index.html + js/main.js)          UI only, talks to bridge.js
   │  require()
Node bridge (cep/js/bridge.js, CommonJS)         spawn Python, evalScript JSX, orchestration
   ├── spawn  .venv/bin/python -m peniruwarna_engine <cmd>   JSON stdin -> one Envelope on stdout
   │          engine/peniruwarna_engine/                     colour + skin engine (numpy, OpenCV YuNet)
   └── evalScript peniruwarna_dispatch("<json>")             cep/jsx/peniruwarna.jsx (ExtendScript ES3)
```

Create Grade = `getContext` → `exportFrame` (PNG of the selected layer only) → engine `match` (writes `.cube` + `.ffx` per LUT into `lutDir`) → `createGrade` (5 adjustment layers above the footage):

| Layer | Content |
|---|---|
| `[PW] 01 - CST In` | camera log → Rec.709 LUT (empty when source is Rec.709) |
| `[PW] 02 - Pre-Balance` | Exposure, Individual Channels, Bypass Linear Light Conversion ON |
| `[PW] 03 - Film Match` | match LUT; layer opacity = Match Strength (live) |
| `[PW] 04 - Skin & Color Tweak` | neutral Hue/Saturation slot |
| `[PW] 05 - Film Texture` | Glow + Add Grain, created switched OFF (user decision) |

`lutDir` = `<aep folder>/peniruwarna_luts`, or `~/Library/Application Support/peniruwarna/luts` while the project is unsaved (user decision).

## Contracts (single source of truth)
`contracts/engine.schema.json`, `contracts/jsx.schema.json`, `contracts/preflight.schema.json`. Summary in `docs/CONTRACTS.md`.
Change a contract first, then its tests, then code. The engine validates every request against the schema (`peniruwarna_engine/contract.py`); tests validate every response.

## Commands
```bash
./setup.sh [--link] [--test]          # venv + pinned wheels, prints pre-flight JSON on stdout
npm test                              # ES3 gate + Node bridge tests + Python tests
npm run check:jsx                     # acorn ecmaVersion 3 + ES5+ built-in scan
python3 scripts/ae_run.py getContext  # run one JSX command in the running AE (dev)
.venv/bin/python scripts/ae_smoke.py  # live end-to-end check, needs a comp with the footage layer selected
./scripts/link-extension.sh [--force|--unlink]
```
Panel debugging: Chrome DevTools at http://localhost:8088 (`cep/.debug`).

## Hard rules
- **READ-ONLY:** never modify, move, rename or delete anything in `Film Color Palette/`, `Clip Film/` or `REAL SLOG/`. Tests enforce this (`conftest._readonly_guard`). `Clip Film/` and `REAL SLOG/` are gitignored (large footage).
- **ExtendScript is ES3:** no `let/const`, arrow functions, template literals, trailing commas, getters, `JSON`, `Array#forEach/map/filter/indexOf`, `String#trim`, `Object.keys`, reserved words as property names. `npm run check:jsx` must pass before any JSX change is done.
- Every mutating JSX command runs inside one undo group (`peniruwarna: <command>`). Never touch the footage layer itself; only `[PW] ` layers are created or removed.
- Engine stdout carries exactly one JSON Envelope; logs go to stderr. No PyTorch/CUDA; dependencies must have cp3xx macOS arm64 wheels (`setup.sh` installs `--only-binary=:all:`).
- `preflight.py` stays stdlib-only so it runs on a bare system `python3`.

## Verified AE 25.3 API boundaries (do not rediscover)
- `addProperty("ADBE Apply Color LUT2")` always opens a file dialog; the LUT path is not scriptable. We attach LUTs with generated `.ffx` presets (`engine/peniruwarna_engine/aepreset.py`, template `engine/templates/apply_color_lut_33.ffx`): the LUT lives as an ICC v4 DeviceLink (33³ uint16 CLUT) in the `sdat` chunk.
- `layer.applyPreset(File)` applies to the **selected** layers: select only the target first (`pw_selectOnly`). It also invalidates earlier property references: fetch them again.
- `comp.saveFrameToPng(t, File)` captures render state immediately, writes the file asynchronously and always throws a bogus "Object of type Object…" error: wrap in try/catch, poll the file.
- ExtendScript has no `JSON`; `app.project.itemByID` exists; AppleScript `DoScript` returns only "0" (use `DoScriptFile` + output file, see `scripts/ae_run.py`).
- Known match names are listed in `docs/HANDOFF.md`.

## Tahap 2 UI rules (Sonnet)
- Visual style: **Adobe Spectrum Dark Mode, compact** panel density (AE panel, not a web page). No landing-page layouts, hero sections, marketing copy or decorative animation.
- Keep `cep/js/bridge.js` as the only way the UI reaches Python or JSX; extend contracts before adding commands.
- Panel = `cep/index.html` + `cep/css/panel.css` + `cep/js/main.js` (DOM) + `cep/js/panel-logic.js` (pure copy/state, covered by `cep/test/panel-logic.test.js`). A `[PW] Graded - …` precomp holds the user's footage: `createGrade`/`restoreOriginal` must never delete it.

## Docs
`docs/GLOSSARY.md` (one term = one meaning), `docs/PLAN.md` (milestones), `docs/CONTRACTS.md`, `docs/HANDOFF.md` (status + next steps).

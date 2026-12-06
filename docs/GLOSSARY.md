# Glossary

One term, one meaning. Code, files, contracts and chat use these names.

| Term | Meaning | In code |
|---|---|---|
| **Reference** | Image whose look we copy (JPEG/PNG/WEBP). | `reference.analyze()` |
| **Reference kind** | `film_still`, `palette_card` or `swatch_only`; `auto` = detect. | `kind`, `detectedKind` |
| **Film Still** | Full film frame, no palette strip. Whole image is the scene. | `film_still` |
| **Palette Card** | Film frame on top, white separator, strip of colour blocks below. | `palette_card` |
| **Swatch Only** | Image made only of colour blocks (strip or grid). | `swatch_only` |
| **Scene rect** | Part of a reference that is film picture, with white borders/separators trimmed. | `sceneRect` |
| **Strip rect** | Bottom area of a Palette Card holding the swatches. | `stripRect` |
| **Swatch** | One colour block: median colour + area weight. | `Swatch` |
| **Target distribution** | Colour samples describing the look: scene pixels (+25 % swatches for cards, 100 % for Swatch Only). | `ReferenceAnalysis.target()` |
| **Source frame** | PNG of the selected footage layer at the current time, camera values, no other layers. | `framePath`, `exportFrame` |
| **Log curve** | Camera transfer function (S-Log3, V-Log…); left CST dropdown. | `colorSpace.log`, `LOG_CURVES` |
| **Gamut** | Camera primaries (S-Gamut3.Cine…); right CST dropdown. | `colorSpace.gamut`, `GAMUTS` |
| **CST** | Colour Space Transform: log + gamut → Rec.709 display, with highlight roll-off. | `cst_to_rec709`, `[PW] 01` |
| **Display 709** | Rec.709 OETF-encoded 0..1 values; working domain of every LUT. | `display709_to_oklab` |
| **OKLab** | Perceptual space where matching and skin modelling happen (L, a, b). | `linear_to_oklab` |
| **Pre-Balance** | Exposure + white-balance gains applied before the match. | `PreBalance`, `[PW] 02` |
| **Channel stops** | Pre-Balance as AE Exposure values: gain on encoded values (Bypass Linear ON). | `channelStops` |
| **Transfer** | Fitted colour mapping: L quantile curve + per-band a/b shift + 2×2 covariance map. | `Transfer`, `fit_transfer` |
| **Film Match** | The Transfer baked into a 33³ LUT. | `filmMatch`, `[PW] 03` |
| **Match Strength** | 0–1 (UI 0–100 %, default 70 %). In AE it is the opacity of `[PW] 03`. | `strength`, `opacity` |
| **Face** | YuNet detection box (normalized in contracts). | `Face`, `faces` |
| **Skin model** | Mean/covariance of skin in OKLab learned only from the inner face area. | `SkinModel` |
| **Skin membership** | 0..1 likelihood that a colour is this person's skin. | `membership()` |
| **Person region** | Face boxes grown to forehead/neck/arms; skin outside it counts as surroundings. | `person_region()` |
| **Skin mask** | membership > 0.5 AND inside the person region. | `skin_mask()` |
| **Separate skin** | Fit one Transfer for skin→reference skin and one for surroundings, blend by membership. | `separateSkin` |
| **Protect skin** | Keep the input hue of skin colours, limit chroma change, keep matched lightness. | `protectSkin` |
| **Highlight neutrality** | Bright near-neutral colours keep their own a/b inside the Film Match (no pink skies). | `highlight_weight` |
| **Highlight veto** | Scene's near-white pixels limit how far the WB correction may move them. | `_highlight_veto` |
| **Grade Recipe** | Engine output: layer-by-layer settings + LUT/preset paths + stats. | `GradeRecipe` |
| **[PW] layer** | Adjustment layer created by peniruwarna; name starts with `[PW] `. | `PW_PREFIX` |
| **LUT** | 33³ `.cube` file (Adobe format, 0..1, red fastest). | `lut.write_cube` |
| **LUT preset** | Generated `.ffx` carrying an Apply Color LUT; how JSX attaches LUTs silently. | `aepreset`, `presetPath` |
| **lutDir** | Where LUTs/presets are written: next to the `.aep`, else Application Support. | `lutDir` |
| **Envelope** | Engine response wrapper `{contract, ok, command, data, warnings, error, timingMs}`. | `Envelope` |
| **Pre-flight** | Dependency status report used to guide first-time setup. | `preflight.py`, `Report` |
| **LayerRef** | `{compId, layerIndex, layerName}`; name is re-checked before use. | `LayerRef` |

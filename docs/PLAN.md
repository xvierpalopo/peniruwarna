# Plan

Milestones are vertical slices: each one runs end to end (engine → bridge → JSX → AE) and can be demoed alone.

## M1 — Engine + host core + scaffold (Tahap 1, Opus) — DONE 2026-12-06
- [x] Repo hygiene: `.gitignore` (Clip Film, .venv, node_modules, build, temp LUTs), `CLAUDE.md`.
- [x] Contracts: `contracts/engine|jsx|preflight.schema.json`, `docs/CONTRACTS.md`.
- [x] `setup.sh` (Python 3.14 → fallback 3.13/3.12/3.11, wheels only) + stdlib pre-flight JSON.
- [x] Smart Reference Parser (Film Still / Palette Card / Swatch Only, white border removal, manual override).
- [x] CST for 11 log curves / 9 gamuts → Rec.709; `.cube` 33³ writer.
- [x] OKLab matching, Pre-Balance, face-anchored skin model, Separate / Protect skin.
- [x] Generated `.ffx` LUT presets (silent LUT attach in AE).
- [x] ExtendScript core: getContext, exportFrame, createGrade, restoreOriginal, groupGrade; ES3 gate.
- [x] CEP manifest (CSXS 11/12), symlink script, Node bridge, placeholder panel.
- [x] Highlight protection (neutral highlights, WB veto/headroom) after review on real S-Log3.
- [x] Verified live in AE 25.3: panel loads, Create Grade from the panel, AE render = engine prediction (mean abs diff 0.0017).

## M2 — Production panel UI (Tahap 2, Sonnet) — DONE 2026-12-06 (commit 230fe29)
Slice: user opens panel → guided setup → picks reference → Create Grade → tweaks strength live.
- Spectrum Dark compact UI (see `CLAUDE.md`), onboarding driven by the pre-flight `checks[].fix`.
- Reference picker with thumbnails, detected kind + override, swatch preview, face count.
- CST dropdowns from `color-spaces` (camera list on the left, gamut on the right, auto default gamut).
- Live Match Strength: add JSX command `setStrength {compId, opacity}` (contract first) instead of re-running the engine.
- Progress/steps from `createGradeFlow.onStep`, warnings shown inline, error codes mapped to friendly text.
- Optional (belum): show `previewPath` before/after inside the panel.
- Done: Spectrum Dark panel, Setup checklist, drag & drop, Quick Library, `setStrength` / `setTexture`, friendly errors, README. Hardening: Restore/Create never delete a `[PW] Graded` precomp (footage lives inside).

## M2.5 — Engine accuracy (Tahap 3, Opus) — DONE 2026-12-06 (branch tahap-3-engine-v2)
- Audit CST vs ACES/vendor (`.audit/v1_baseline/CST_AUDIT.md`); Canon fix; ARRI LogC3/4, BMD Gen5, D-Log; D-Log M hasil ukur.
- Filmic shoulder + gamut compression; CST LUT 65³ lewat `.ffx`.
- Hue-specific transfer (sliced OT), split-toning, highlight tint tanpa pink, WB aman untuk kulit.
- Jangkar swatch, gamut mapping lunak, LUT anti-banding. Detail + angka: `docs/HANDOFF.md`.

## M3 — Grading quality
- [x] Selective neutral correction for strongly tinted rooms (`clip4`) + Healthy Skin Corridor + v3 multi-criteria calibration & Holdout validation (checkpoint committed on branch `tahap-4-kalibrasi-v3`).
- [x] Deep Color Engine v4 (`tahap-5-deep-color-v4`, merged & pushed to `origin/main` @ `a27518e`): H1 3-zone covariance + multi-scale 13³/25³ sliced OT at 1280px, H2 reference-intent adaptation + monochrome skin chroma relaxation + smooth `swatch_only`, H3 multi-cluster per-face skin model + `t_skin` tone harmonization, H4 cusp-aware gamut + skin-protected LUT regularizer with zero ramp reversals; verified on 39-case Locked Holdout + 5 real clips live in AE 25.3 (incl. Sony A7 III waterfall S-Log3 8-bit & ARRI Alexa LogC3 ProRes 4444 12-bit TV-range parity).
- [x] Deep Color Engine v4.1 Polish & Deep Calibration (`tahap-5-1-v4-polish`, merged & pushed to `origin/main` @ `2e0aa26`): unbiased global frame tone curve + `SKIN_TONE_BLEND` (cures `clip4` bright/pink regression on dark refs), cast-damaged skin recovery compression (`clip4` pink `15.58% -> 0.49%`, forehead chroma `0.93` zero silver), desaturation-aware `neutral_tints` & non-skin chroma obedience (`arri_4s__images_5` pal `2.7 -> 2.1`), 220m 888-eval two-stage calibration + 6-group ablation, 6/6 Locked Holdout (`0.74296 -> 0.61787`, `ramp_rev = 0`), 156/156 Python + 20/20 Node tests, live AE 25.3 5/5. Note: monochrome at 70% default strength still retains slight original non-skin color from the 30% ungraded blend (optional minor refinement later).
- [ ] Multi-frame analysis (3–5 frames across the layer) for stable stats (next priority).
- [ ] Spatial skin isolation in AE: mask or track matte on `[PW] 04` so skin-coloured objects are not protected by the colour-only LUT.
- [ ] Real log footage tests beyond S-Log3 (V-Log, Apple Log ProRes, Canon, ARRI, BMD) incl. TV-range level check; verify D-Log M against DJI's official LUT / more DJI bodies.
- [ ] Optional OCIO path via `ADBE OCIO Color Space Transform` for CST.

## M4 — Distribution
- Signed ZXP, installer that runs `setup.sh`, versioned LUT template check per AE release.

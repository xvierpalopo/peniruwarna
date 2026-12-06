# Handoff — Tahap 3 (Opus): audit + upgrade color engine

Status 2026-12-06: **Opsi 1 + 2 + 3 selesai**, gambar disetujui user, di-commit di branch `tahap-3-engine-v2`.
Audit lengkap: `.audit/v1_baseline/CST_AUDIT.md`. Perbandingan: `.audit/v2_comparison/COMPARISON.md` + gambar
`[Referensi | v1 Lama | v2 Baru]`. `.audit/` lokal saja (gitignored). Benchmark ulang:
`.venv/bin/python engine/tools/benchmark.py --tag v2_upgraded --compare v1_baseline` (`--engine <dir>` untuk engine lain).

## Tahap 3: yang berubah (hanya `engine/`, kontrak aditif, 1 teks panel)
| Opsi | File | Isi |
|---|---|---|
| 1 CST | `colorspace.py`, `data/dlogm_osmo_action6.txt` (+ LICENSE MIT) | Canon Log 2/3 bug double legal-range diperbaiki (ACES v1.2). Baru: ARRI LogC3/AWG3, LogC4/AWG4, BMD Film Gen5/WG Gen5, DJI D-Log (exact). D-Log M = kurva + matriks hasil ukur chart (Osmo Action 6), tetap `approximate`. Bahu filmic (rasional, p-norm 4, path-to-white, soft clip 0.97) ganti clip +3 stop. ACES Reference Gamut Compression. |
| 1 LUT | `match.py`, `aepreset.py` | CST LUT 65³ (`CST_LUT_SIZE`); `.ffx` menerima n³ apa pun (CLUT diperbesar, offset/ukuran ICC + header sdat diperbaiki). Film Match tetap 33³. Engine menganalisis frame lewat LUT CST yang sama (paritas AE). |
| 2 Match | `match.py`, `grade.py` | Residual sliced-OT (IDT) di grid OKLab 17³ di atas transfer v1 (hue per keluarga warna), tint sumbu netral per band (split-toning), tint highlight dengan gating hue (tanpa pink/hijau), veto WB Pre-Balance untuk kulit saat Protect aktif (≤ 4°). |
| 3 Palet/banding | `match.py` | Swatch Palette Card = jangkar warna lunak (`ANCHOR_*`); pemetaan gamut lunak (soft chroma, ganti bisection keras); bobot kulit/lingkungan di-blur di grid LUT (`SKIN_GRID_SIGMA`); slope kurva tone dibatasi di code value (`CODE_SLOPE`); t_all tidak di-fit saat Separate (hemat ~0.3 s). |
| Kontrak | `contracts/engine.schema.json`, `docs/CONTRACTS.md` | Enum log + `dlog, arri_logc3, arri_logc4, bmdfilm_gen5`; gamut + `dlogm_native, awg3, awg4, bmdwg_gen5` (aditif). |
| Panel | `cep/js/panel-logic.js` | Hanya teks `APPROXIMATE_CURVE` (D-Log M hasil ukur), diizinkan user. |
| Tes | `engine/tests/test_cst_v2.py`, `test_match_v2.py`, `test_palette_v3.py` | Regresi: Canon tidak double-scaled, S-Log3 +3 stop tidak clip, split-toning tanpa langit pink, kulit aman dari WB, swatch menarik warna kunci, LUT tanpa lonjakan curam, engine < 2 s. |
| Alat | `engine/tools/benchmark.py` | Benchmark + contact sheet + metrik. |

## Bukti (2026-12-06)
| Cek | Hasil |
|---|---|
| `npm test` | ES3 gate lolos; Node 20/20; Python 133/133 |
| Benchmark 21 kasus (v1 → v2) | tone 4.87→4.17, palet 4.89→4.84, SWD 2.71→2.47, swatch 5.35→5.39 (setara), kulit clip4 15.0°→4.5°, sel LUT curam maks 49.6 %→4.3 %, slope node maks 16.4→8.9, langit S-Log3 pink 14.6 %→11.3 %, waktu maks 655→1270 ms |
| CST S-Log3 LUT vs rumus | 33³ max 0.079 → 65³ max 0.0105 |
| Live AE 25.3 (comp sementara, `createGrade` asli, lalu dihapus) | clip1 Rec.709: Film Match via `.ffx`, AE vs engine mean 0.0018 (max 0.018); REAL SLOG S-Log3: CST 65³ + Film Match via `.ffx`, mean 0.0024 (max 0.021). Max = pembulatan 8 bpc per layer. Project user tidak diubah. |
| Folder read-only | tidak disentuh (guard tes aktif) |

## Catatan jujur / sisa
- clip4 (ruangan bercahaya magenta): netral terang 95 % pink sudah dari sumber. v1 menutupinya lewat WB (kulit ikut bergeser 14°); v2 menahan WB demi kulit, jadi cast sumber tetap. Grade sendiri tidak menambah pink.
- Swatch metric end-to-end setara v1; jangkar menurunkan jarak ke swatch terdekat (tes), tapi efek rata-ratanya kecil.
- Waktu engine naik (~0.5 → ~1.1 s), masih < 2 s.
- D-Log M tetap aproksimasi (data satu kamera). Level video TV-range per kamera belum diverifikasi (tidak ada sampel).

---

# Arsip — Tahap 2 (Sonnet)

Status 2026-12-06: M2 done, di-commit `230fe29`.

## Tahap 2: yang berubah
| Area | File | Isi |
|---|---|---|
| UI | `cep/index.html`, `cep/css/panel.css`, `cep/js/main.js` | Header + badge Ready / Perlu Setup, Setup checklist (salin perintah + Cek Ulang), Reference (Choose, drag & drop, Quick Library, preview, badge tipe + override, strip swatch), CST dua dropdown (gamut otomatis, catatan D-Log M), Match Strength (slider + angka), skin options, sakelar Film Texture, dock Create Grade / Group / Restore dengan progres 4 langkah + detik berjalan |
| Logika murni | `cep/js/panel-logic.js` + `cep/test/panel-logic.test.js` | Teks error/warning ramah, model setup, empty state, alasan Create Grade nonaktif |
| Kontrak | `contracts/jsx.schema.json`, `docs/CONTRACTS.md` | JSX baru: `setStrength {compId, opacity}`, `setTexture {compId, enabled}`; `getContext.grade {strength, textureEnabled, grouped}`; error `NO_GRADE` |
| Host | `cep/jsx/peniruwarna.jsx` | Perintah di atas + perbaikan keamanan footage (lihat bawah) |
| Dokumen | `README.md` | Panduan pasang + pakai (Indonesia) |
Engine (`engine/`), `bridge.js`, dan `contracts/engine|preflight.schema.json` tidak diubah.

## Perbaikan keamanan footage (ditemukan saat verifikasi)
`groupGrade` memasukkan footage ke precomp `[PW] Graded - X`. Di Tahap 1 `restoreOriginal` (dan `createGrade`) menghapus semua layer berawalan `[PW] `, jadi setelah Group, Restore akan menghapus precomp **beserta footage di dalamnya**. Sekarang:
- `pw_isGroup` (nama berawalan `[PW] Graded - ` dan sumbernya comp) tidak pernah dihapus oleh `createGrade`/`restoreOriginal`, dan tidak ikut di-group lagi.
- `restoreOriginal` pada grade yang sudah di-group menghapus layer grade di dalam precomp, lalu mengganti nama layer menjadi nama footage dan comp menjadi `<nama> precomp`. Footage tetap terbungkus precomp (tidak di-unwrap: ExtendScript tidak punya API un-precompose).

## Bukti verifikasi (AE 25.3, 2026-12-06)
| Cek | Hasil |
|---|---|
| `npm test` | ES3 gate lolos; Node 20 (10 bridge + 10 panel-logic); Python 86 |
| Panel di AE | Ready; Library 7 thumbnail; pilih referensi → badge Palette Card 98 %, strip 10 warna |
| Create Grade dari panel (4.mp4, 1440x2560) | 5 layer `[PW]`, progres `3/4 · Menghitung warna…`, banner sukses; Film Texture mati |
| Strength live | slider 40 → opacity `[PW] 03` = 40; 55 setelah Group juga mengubah layer di dalam precomp |
| Film Texture | sakelar menyalakan `[PW] 05` |
| Group → Restore | footage `4.mp4` tetap ada; layer `[PW]` hilang |
| Create → Restore tanpa Group | footage utuh, 5 layer hilang |
| Empty/error | tanpa comp: "Belum ada composition aktif…"; tanpa layer: "Pilih satu layer footage…"; drop `.gif`: "Format tidak didukung…"; `.jpg` rusak: engine `UNSUPPORTED_IMAGE`; setup checklist dengan `.venv` disembunyikan sementara → Perlu Setup, 2 baris merah + perintah; dipulihkan → Ready |
| Layout | lebar 320 dan 260 (kelas `narrow` bila < 280 px: kolom ditumpuk), tanpa overflow horizontal; dock lengket di bawah, konten bergulir |
| Folder read-only | mtime + ukuran `Film Color Palette/`, `Clip Film/`, `REAL SLOG/` identik sebelum dan sesudah |
Project AE uji dikembalikan ke kosong dan preferensi panel (localStorage) direset.

## Belum diverifikasi / catatan
- Tinggi panel < 420 px: dock (±130 px) memakan separuh layar; konten tetap bisa digulir.
- Drag & drop asli dari Finder tidak diuji (hanya event sintetis untuk format salah); jalur `file.path` bergantung CEP `--enable-nodejs`.
- Setiap `setStrength` = satu langkah Undo (aturan undo group); slider memakai antrean latest-wins agar AE tidak menumpuk.
- Tampilan di tema AE terang tidak dirancang (panel tetap gelap).
- Teks UI: kontrol berbahasa Inggris (kosakata Pocket Grade), panduan dan pesan berbahasa Indonesia, semua di `panel-logic.js` / `index.html`.

## Saran lanjut (M3)
Lihat `docs/PLAN.md`. Tambahan dari Tahap 2: un-precompose sungguhan untuk Restore (butuh copy layer ke comp induk), uji drag & drop Finder, pratinjau sebelum/sesudah (`previewPath`) di panel.

---

## Tahap 1 (Opus) → Tahap 2 (Sonnet), arsip

Status 2026-12-06: **M1 done.** Engine, contracts, JSX core, CEP scaffold built and verified live in After Effects 25.3 on Apple Silicon. Committed as the first commit on `main`.

## Run it
```bash
./setup.sh --link --test        # .venv (Python 3.14.6), pinned wheels, symlink panel, tests, pre-flight JSON
npm install && npm test         # ES3 gate + Node bridge (10) + Python engine (86)
```
Then restart AE → Window > Extensions > peniruwarna. Select the footage layer in a comp, pick a reference, Create Grade.

## Evidence (latest runs)
| Check | Result |
|---|---|
| `setup.sh` on Python 3.14.6 | ok; pre-flight `ready: true`, 9/9 checks ok |
| Python tests | 86 passed (incl. real S-Log3 frame when `REAL SLOG/` exists, 5 highlight regressions) |
| Node bridge tests | 10 passed (real engine, fake AE) |
| ES3 gate | `cep/jsx/peniruwarna.jsx: ES3-safe`; negative tests reject let, =>, trailing comma, JSON, trim, getters, `o.class` |
| Parser | `images.jpeg`, `images (1–3).jpeg` → palette_card (conf 0.97–0.98, 9–10 swatches, edges of scene crop not white); `images (4–6).jpeg` → film_still |
| Skin, extreme teal reference | skin hue shift 136° unprotected → **4.1°** Protect, **1.4°** Separate; background still shifts 53–63° |
| Skin-coloured wood table (Clip 1) | colour looks like skin (88–95 %) but skin mask covers < 12 % of it |
| Live AE: panel | loads via symlink, pre-flight Ready, 11 log curves / 9 gamuts, library auto-detected |
| Live AE: Create Grade from panel | 5 `[PW]` layers in order, LUT attached silently via `.ffx`, ~1 s |
| Live AE: render vs engine prediction | mean abs diff **0.0017** (Rec.709), 0.004 (S-Log3 CST path) |
| Real S-Log3 (Sony A7S III PP8, 4K HEVC 4:2:2 10-bit full range) | CST + match LUT via presets in AE; render vs engine 0.0056; AE and ffmpeg decode match (p50 0.279 vs 0.282); 4K exportFrame 3.1 s |
| Highlight neutrality (warm ref on S-Log3 forest) | sky chroma 0.061 (pink, hue 9°) → **0.015** (neutral); foliage still warms (a −0.030 → +0.031); AE render vs engine 0.0045 after the change |
| Live AE: Restore / Group | removes 5 layers + 5 orphan solids; precompose into `[PW] Graded - <layer>` |

## AE API boundaries (verified, AE 25.3)
- Apply Color LUT path is not scriptable (adding it opens a file dialog). Solved with generated presets: `engine/peniruwarna_engine/aepreset.py` patches the ICC DeviceLink CLUT inside `engine/templates/apply_color_lut_33.ffx` (saved by AE from a probe LUT) and `layer.applyPreset()`s it. The `sdat` header bytes 8–15 / 20–27 are not checked by AE. Re-verify the template on each new AE major version; fallback is `lutPromptFallback: true` (AE asks for the `.cube`).
- `applyPreset` targets the selected layers → `pw_selectOnly(L)` first; refetch property references afterwards.
- `saveFrameToPng`: render state captured at call time, PNG written async, always throws a bogus error → try/catch + poll (`bridge.waitForFile`).
- Match names: Exposure `ADBE Exposure2` (`-0001` Channels 2=Individual, `-0008/-0013/-0018` R/G/B Exposure, `-0022` Bypass Linear), Glow `ADBE Glo2` (`-0002` threshold 0–255, `-0003` radius, `-0004` intensity), Add Grain `VISINF Grain Implant` (`-0021` Viewing Mode 3 = Final Output, `-0008` Intensity), Hue/Sat `ADBE HUE SATURATION`, Selective Color `ADBE SelectiveColor`, OCIO CST `ADBE OCIO Color Space Transform`, Apply Color LUT `ADBE Apply Color LUT2`.
- Pre-Balance uses Exposure with Bypass Linear Light Conversion ON, so it is an exact gain on encoded values; the engine models it the same way (that is why the render matches).
- AE installed is 25.3; a stale 25.6 prefs folder exists. Pre-flight reads prefs of the installed version.

## Known limitations
- A LUT is colour-only: skin-coloured objects get the skin treatment inside the LUT. Statistics are spatially clean (person region), the LUT is not. M3: mask/track matte on `[PW] 04`.
- Adjustment layers affect everything below them in the comp, not just the footage. Use Group / Pre-compose to isolate.
- D-Log M has no published formula: the D-Log white-paper curve is used and flagged `approximate` (warning `APPROXIMATE_CURVE`).
- Single-frame analysis (current comp time).
- `exportFrame` renders at comp resolution; very large comps take longer.

## Highlight protection (fixed after first review)
Cause found on the S-Log3 forest clip: the Transfer's highlight band pulled near-white sky toward the warm reference highlights (pink), and the WB estimate (fooled by yellow-green bark) hit its 1.33 clamp. Fixes in `match.py`:
- **Highlight neutrality** (`highlight_weight`): bright (L > 0.72→0.90), near-neutral (chroma < 0.03→0.08) inputs keep 90 % of their own a/b; lightness still follows the match.
- **WB clamp scales, not clips**: an out-of-range estimate shrinks the whole correction, keeping its direction.
- **WB highlight veto** (`_highlight_veto`): if unclipped near-white pixels exist, the correction is scaled back until they stay within chroma 0.012.
- **Headroom**: Pre-Balance exposure may not push the 99.5th percentile above max(0.98, source) — no new clipping.
Regression tests: `engine/tests/test_highlights.py`.

## Next for Tahap 2 (Sonnet)
1. Read `CLAUDE.md` (Spectrum Dark compact rules), `docs/CONTRACTS.md`, `docs/GLOSSARY.md`.
2. Replace `cep/index.html` + `cep/js/main.js`; keep `bridge.js` as the only gateway.
3. Contract-first additions planned in `docs/PLAN.md` M2: `setStrength` JSX command for a live slider, inline warnings, onboarding from pre-flight `fix` strings.
4. Dev loop: `python3 scripts/ae_run.py <command>` drives the running AE; CDP at http://localhost:8088 for the panel; `scripts/ae_smoke.py` for the live end-to-end check.

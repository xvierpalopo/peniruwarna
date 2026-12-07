# Handoff — Tahap 5.1: Deep Color Engine v4.1 Polish & Deep Calibration (merged & pushed ke `origin/main` @ `2e0aa26`)

Status 2026-12-07: **Deep Color Engine v4.1 sudah di-ACC visual, di-merge dari `tahap-5-1-v4-polish` ke `main`, dan di-push ke `origin/main`**.
Laporan perbandingan lengkap: `.audit/v4_1_comparison/COMPARISON_V4_V41.md` + 42 gambar lokal + 4 gambar stress-test (monokrom, `swatch_only`, moody/pastel) JPEG 90 % maks lebar 1920 px `[Referensi] | [v4 Sebelumnya] | [v4.1 Baru]`.
Catatan tindak lanjut kecil: pada referensi monokrom murni di kekuatan panel default 70 %, 30 % campuran footage asli non-kulit masih menyisakan sedikit warna asli; dapat dipertimbangkan untuk perbaikan kecil di sesi mendatang bila diperlukan.

## Tahap 5.1: yang berubah (hanya `engine/`, tes, alat benchmark/kalibrasi; kontrak & UI tidak berubah)
| Area | File | Isi |
|---|---|---|
| Global Tone & Skin Harmonization | `engine/peniruwarna_engine/match.py` | Kurva tone `t_env` dan `t_skin` ditambatkan ke kurva tone global satu frame yang tidak bias (`global_tc`), lalu `t_skin` dipadukan melalui `SKIN_TONE_BLEND = 0.25026` — menyembuhkan regresi terang pada `clip4` di referensi gelap (`images_4`/`images_5`) tanpa merusak kemenangan v4 di `arri_4s`, `arri_7s`, dan `clip1`. |
| Cast-Damaged Skin Recovery | `engine/peniruwarna_engine/match.py` | `SKIN_CORRIDOR_CENTER = 51.5`, `SKIN_REC_COMPRESS = 0.65`, `PROTECT_AMOUNT = 0.96`: kompresi sebaran hue lembut khusus kulit rusak cast menuju koridor sehat sehingga pink highlight dahi `clip4` turun drastis (`15.58 % -> 0.49 %`) sambil menjaga rasio chroma highlight dahi `0.93` (nol efek dahi perak) dan tidak menyentuh kulit sehat. |
| Desaturated/Cool Obedience | `engine/peniruwarna_engine/match.py` | `neutral_tints` meredam retensi chroma input mentah proporsional terhadap `desat_score` (`DESAT_NEUTRAL_DAMP = 0.50`), ditambah kompresi halus chroma non-kulit menuju tint band referensi (`DESAT_ENV_PULL = 0.98`, `DESAT_CEIL_MULT = 1.31763`) serta pelunakan ringan `DESAT_SKIN_RELAX = 0.13493`. |
| Deep Calibration & Benchmark | `engine/tools/calibrate_v41.py`, `benchmark.py`, `engine/tests/test_v4_deep_color.py` | Optimasi dua tahap 220,4 menit (`caffeinate -i`, 888 evaluasi, 8 worker: LHS + DE + penyaringan sensitivitas + Hooke-Jeeves/Nelder-Mead pada 4 basin + ablasi 6 grup); 3 tes TDD baru v4.1; dukungan label header & tabel Holdout v4.1 di `benchmark.py`. |

## Bukti verifikasi Tahap 5.1 (2026-12-07)
| Cek | Hasil |
|---|---|
| `npm test` | ES3 gate lolos; Node 20/20; Python 156/156 (153 lama + 3 baru v4.1) |
| Locked Holdout Expanded (39 kasus, v4 -> v4.1) | Composite v4.1 `0.74296 -> 0.61787` (orig v4 metric `1.53440 -> 1.41547`, orig30 `1.06864 -> 0.94133`, 6/6 gate lolos, `winner = v4_1_calibrated`); tone `4.69 -> 3.58`, palet `4.84 -> 4.35`, SWD `3.22 -> 2.63`, cast_tone `4.23 -> 3.08`, cast_pink `7.6 % -> 0.04 %`, desat_over `1.34 -> 0.94`, skin `2.96° -> 2.44°`, ramp_rev `0 -> 0`, waktu `2018 / 3278 ms` |
| Benchmark 42 kasus lokal (v4 -> v4.1) | Tone `4.27 -> 3.54`, palet `5.48 -> 5.02`, swatch `5.48 -> 5.30`, SWD `2.68 -> 2.36`, `clip4` pink `15.58 % -> 0.49 %`, `clip4__images_4` tone `4.6 -> 2.3` / pink `21.0 % -> 1.3 %`, `clip4__images_5` tone `3.2 -> 1.5` / pink `23.4 % -> 0.0 %`, `arri_4s__images_5` tone `1.6 -> 0.8` / palet `2.7 -> 2.1`, dahi `clip4` `0.93` (nol perak), waktu `2895 / 4127 ms` |
| Live AE 25.3 (`scripts/ae_verify_v4.py`, 5 klip) | `clip4` diff `0.00173` (kulit `21.75° -> 46.9°`, dahi `1.298`); `clip1` diff `0.00143` (+kontrol & restore); `slog3` hutan diff `0.00381`; `waterfall` S-Log3 8-bit diff `0.00195`; `arri_logc3` diff `0.00245` (7 wajah); `allPassed: true`, `leftoverNewIds: []`, project items `0 -> 0` |
| Disk & Read-Only | Artefak baru v4.1 `6.6 MB` (SSD 90 %, 45 GiB bebas); folder fixture `REAL SLOG/`, `Clip Film/`, `Film Color Palette/` 100 % utuh |

---

# Arsip — Tahap 5: Deep Color Engine v4 (merged & pushed ke `origin/main` @ `a27518e`)

Status 2026-12-07: **Save-point pertama v4 sudah di-merge ke `main` dan di-push ke `https://github.com/xvierpalopo/peniruwarna.git` (`origin/main`)**.
Catatan tindak lanjut sesi berikutnya (setelah restart MacBook): perbaiki regresi kecil `clip4` yang sedikit lebih terang pada referensi gelap (`images_4`/`images_5`/`images_6`) di sesi terpisah.
Laporan perbandingan lengkap: `.audit/v4_comparison/COMPARISON_V3_V4.md` + 42 gambar JPEG 90 % (maks lebar 1920 px) `[Referensi] | [v3 Lama] | [v4 Baru]` (6 klip nyata × 7 referensi).
Laporan live AE 25.3 + TV-range parity: `.audit/v4_ae_verify.json`. Total artefak eksperimen v4 baru hanya **~31 MB** (`.calibration_data/v4_*` 24,6 MB + `.audit/v4_*` 6,6 MB; SSD 92–93 % < 94 %).

## Tahap 5: yang berubah (hanya `engine/`, tes, alat kalibrasi/benchmark, skrip AE; kontrak & UI tidak berubah)
| Area | File | Isi |
|---|---|---|
| H1 Base & OT | `engine/peniruwarna_engine/match.py`, `grade.py`, `colorspace.py` | `ANALYSIS_MAX_SIDE` 960 → 1280 px; 3-zone luminance-stratified 2×2 covariance (Shadow/Mid/High); multi-scale sliced OT (coarse 13³ + fine 25³, 52 iterasi, 36k sampel, `OT_SCALE [1.35, 2, 2]`); perbaikan 2D matmul reshape di `colorspace.py` agar aman dari segfault Accelerate 3D pada 1280 px. |
| H2 Intent & Monochrome | `engine/peniruwarna_engine/match.py` | `ReferenceIntent` + `analyze_intent`: batas bawah eigenvalue kovariansi adaptif hingga `0.064` untuk monokrom/desaturated; pelunakan chroma kulit proporsional (`MONO_RELAX_HI=0.021`, `LO=0.007`) di `_protect` & `_hue_keep_transfer` agar wajah menyatu di look B&W/monokrom; kurva tone halus 3-titik untuk `swatch_only`. |
| H3 Multi-Race Skin | `engine/peniruwarna_engine/skin.py`, `match.py` | Mixture-of-Gaussians per wajah (`USE_MULTI_SKIN`, `cov_scale=1.15`, pisah klaster bila `|dL| >= 0.14`) untuk adegan multi-ras seperti ARRI Alexa; harmonisasi kurva tone `t_skin` (75 % `t_env` / 25 % `t_skin`) mencegah lubang luminance di LUT 3D. |
| H4 Gamut & Anti-Banding | `engine/peniruwarna_engine/match.py` | Cusp-aware soft gamut (`GAMUT_SOFT_MID=0.837`, `POLE=0.60`); `_regularize_lut` dengan proteksi kulit + monotonisitas luma tabung netral (`ramp_rev = 0` di seluruh Holdout). |
| Dataset, Kalibrasi, Benchmark & AE | `engine/tools/calibrate_v4.py`, `benchmark.py`, `scripts/ae_verify_v4.py`, `engine/tests/test_v4_deep_color.py` | 95 kasus (41 Train / 15 Val / 39 Locked Holdout termasuk 30 Holdout lama + air terjun S-Log3 8-bit + ARRI LogC3 crop bersih + monokrom + `swatch_only` + dual-race + gradasi S-Log3 8-bit); bake-off H1–H4 + optimasi CPU 152,5 menit (`caffeinate -i`, 581 evaluasi, 8 worker); uji live AE 25.3 pada 5 klip nyata + audit TV-range AE vs ffmpeg. |

## Bukti verifikasi Tahap 5 (2026-12-07)
| Cek | Hasil |
|---|---|
| `npm test` | ES3 gate lolos; Node 20/20; Python 153/153 (146 lama + 7 baru v4) |
| Locked Holdout Expanded (39 kasus, v3 → v4) | Composite `1.64259 → 1.51973` (`winner = v4_calibrated`, 6/6 gate lolos); tone `4.80 → 4.71`, palet `5.01 → 4.82`, SWD `3.31 → 3.23`, swatch `6.42 → 6.05`, cast `2.05 → 1.95`, pink `1.8 % → 1.4 %`, skin `2.95° → 2.89°`, skin_c_dev `0.099 → 0.062`, steep `3.75 % → 0.17 %` (-95 %), ramp_rev `10 → 0`, waktu `2200 / 3946 ms` |
| Locked Holdout Orig 30 (v3 → v4) | Composite `1.18135 → 1.04996`; palet `4.97 → 4.81`, swatch `6.08 → 5.64`, pink `2.4 % → 1.8 %`, skin `1.91° → 1.77°`, steep `4.87 % → 0.23 %`, ramp_rev `10 → 0` |
| Benchmark 42 kasus lokal (6 klip × 7 ref, v3 → v4) | Tone `5.07 → 4.24`, palet `5.52 → 5.42`, swatch `5.65 → 5.30`, SWD `3.04 → 2.66`, slope p99 maks `5.50 → 4.11`, banding >4x maks `4.33 % → 1.57 %`, slope node maks `10.03 → 4.82`, dahi `clip4` `0.91` (nol perak), waktu rata-rata/maks `2881 / 4343 ms` |
| Live AE 25.3 (`scripts/ae_verify_v4.py`, 5 klip) | `clip4` diff `0.00183` (kulit `21.75° → 43.9°`, dahi `1.32`); `clip1` diff `0.00146` (+kontrol & restore); `slog3` hutan diff `0.00377`; `waterfall` S-Log3 8-bit diff `0.00204` (TV-range AE vs ffmpeg: `p0.1=0.0`, `p50=0.0`, `p99.9=0.0039`, mean `0.00114`); `arri_logc3` utuh `t=4.4s` diff `0.00243`, 7 wajah (TV-range AE vs ffmpeg: `p0.1=0.0039`, `p50=0.0`, `p99.9=0.0`, mean `0.00197`, max `0.0039`); project items `9 → 9`, `leftoverNewIds: []` |

---

# Arsip — Tahap 4: koreksi netral selektif + Healthy Skin Corridor + kalibrasi v3

Status 2026-12-06: **Fase 1–4 + perbaikan Healthy Skin Corridor selesai**, di-commit sebagai checkpoint lokal di branch `tahap-4-kalibrasi-v3` (berangkat dari `main` @ `bbffbf3`, belum di-merge ke `main` / belum di-push).
Laporan perbandingan lengkap: `.audit/v3_comparison/COMPARISON_V2_V3.md` + 21 gambar JPEG 90 % (maks lebar 1920 px) `[Referensi] | [v2 Lama] | [v3 Kalibrasi]`.
Laporan live AE: `.audit/v3_ae_verify.json`. Dataset kalibrasi & sumber berlisensi: `.calibration_data/SOURCES.md` (gitignored). Total seluruh berkas eksperimen baru hanya **15,3 MB** (`.calibration_data` 12 MB, `.audit/v3_calibrated` 52 KB, `.audit/v3_comparison` 3,2 MB; disk 90 %).

## Tahap 4: yang berubah (hanya `engine/`, `.gitignore`, alat kalibrasi & verifikasi; kontrak tidak berubah)
| Area | File | Isi |
|---|---|---|
| Koreksi netral selektif & Healthy Skin Corridor | `engine/peniruwarna_engine/match.py` | `estimate_neutral_cast` + `_remove_neutral_cast` pada piksel non-kulit mendekati netral dengan penjaga putih bersih (`bright` guard agar hutan S-Log3 tidak ikut terkoreksi); perbaikan `_gate_highlight_hue` + `highlight_tint` agar memfilter target (bukan delta koreksi magenta→hijau); `HL_SPEC_ROLLOFF` dibatasi khusus non-kulit (`1 - full_skin_guard`) sehingga sorotan dahi kulit tidak pernah didesaturasi abu-abu/perak; **Healthy Skin Corridor** (`SKIN_CORRIDOR = (38, 60)` deg): kulit sehat (`clip1`, Fitzpatrick I–VI) tetap terkunci ketat (≤ 5°), sedangkan kulit rusak cast di luar koridor (`clip4` di 13,9° magenta) diputar mulus dengan Gaussian falloff OKLab (`_skin_recovery_weight`, sigma 28°) merata dari shadow ke highlight dahi menuju koridor sehat (~43–54° selaras mood referensi). |
| Kalibrasi v3 (Fase 2–3) | `engine/peniruwarna_engine/match.py`, `engine/tools/calibrate.py` | 70 kasus bersih penuh warna (40 Train / 30 Holdout terkunci = 42,9 %): 21 kasus lokal, 23 sintetis ground-truth (ColorChecker 24, gradien anti-banding, Fitzpatrick I–VI × 5 cast cahaya, 5 kurva Log S-Log3/V-Log/C-Log3/Apple Log/ARRI LogC4), 26 kasus Wikimedia Commons (CC0/PD/CC-BY, 5 scan sepia tua disaring via eigenvalue minor OKLab). Optimasi 3 tahap (280 LHS + 22 gen DE + Coordinate Polish = 1.045 evaluasi, 73,6 menit via `caffeinate -i`, 8 worker CPU) + uji ablasi 5 kelompok parameter (semua lolos KEEP). |
| Benchmark & AE | `engine/tools/benchmark.py`, `scripts/ae_verify_v3.py` | Flag `--compact` + `--holdout` di `benchmark.py` (JPEG 90 % maks 1920 px, hapus LUT/PNG sementara, tulis `COMPARISON_V2_V3.md`). Skrip uji live AE 3 skenario (`clip4`, `clip1`, `REAL SLOG`) pakai comp sementara yang dibersihkan otomatis berdasarkan snapshot ID item project. |
| Tes & hygiene | `engine/tests/test_selective_neutral.py`, `.gitignore` | 12 tes regresi baru (4 ruangan bercast sintetis + ruangan bercast ke referensi warna + `clip4` + `clip1` + `REAL SLOG`). `.calibration_data/` ditambahkan ke `.gitignore`. |

## Bukti verifikasi (2026-12-06, pasca perbaikan Healthy Skin Corridor)
| Cek | Hasil |
|---|---|
| `npm test` | ES3 gate lolos; Node 20/20; Python 146/146 (133 lama + 13 baru termasuk uji koridor sehat & anti-dahi perak) |
| Holdout Validation Set (30 kasus terkunci, v2 → Fase 1 → v3) | Composite score `4.47770 → 1.20128 → 1.15370` (`winner = v3_calibrated`, seluruh 6 gerbang Holdout lolos); swatch `6.14 → 6.08`; gt_de `2.19 → 2.03`; hi_pink `12.25 % → 2.37 %`; skin corridor/drift rata-rata `7.20° → 2.31°`; grey ramp reversal `21 → 10`; waktu `647/1153 ms` |
| Benchmark 21 kasus lokal (v2 → v3) | Palet `4.84 → 4.76`, Swatch `5.39 → 5.30`, SWD `2.47 → 2.48`, Tone `4.17 → 4.21`, geser hue kulit `clip1` `1.77° → 1.73°`, hue kulit `clip4` `in→out` `13.9°→18.4°` (v2) menjadi **`13.9°→37.4°`** (v3, masuk koridor sehat), rasio chroma highlight dahi `clip4` **`0.96`** (anti-dahi perak), langit S-Log3 pink `11.26 % → 2.29 %`, netral terang `clip4` pink `88.64 % → 14.40 %`, slope node maks `8.90 → 8.34`, waktu rata-rata/maks `1067/1270 ms → 900/1022 ms` |
| Live AE 25.3 (`scripts/ae_verify_v3.py`, 3 skenario) | `clip4`: 5 layer, `.ffx` preset, AE vs engine mean `0.00184`, hue kulit `21.65° → 43.79°`, rasio chroma highlight dahi `1.30`, pink 100 % `7.1 %`; `clip1`: 5 layer, AE vs engine `0.00150`, `setStrength(40)` + `setTexture(True)` + `restoreOriginal` lulus; `REAL SLOG`: CST 65³ + Film Match v3 via `.ffx` tanpa dialog, AE vs engine `0.00423`; project items sebelum=sesudah (`9 → 9`, `leftoverNewIds: []`) |
| Folder read-only & disk | `Film Color Palette/`, `Clip Film/`, `REAL SLOG/` tidak disentuh (guard tes aktif); eksperimen baru 15,3 MB; disk 91 % |

## Catatan jujur untuk review visual
- Pada `clip4__images.jpg`, `clip4__images_2.jpg`, dan `clip4__images_6.jpg`, bercak dahi abu-abu/perak sudah hilang total (rasio chroma highlight dahi 0,96) dan warna kulit pulih seragam dari shadow rahang hingga sorotan dahi ke koridor kulit natural (~37°–44° di 70 % strength) tanpa menyentuh dinding studio.
- `clip1` (kulit sehat 44,8°, geser rata-rata 1,73°) dan `slog3` (langit pink 2,29 %) tetap bersih tanpa regresi.
- Siap untuk review ulang gambar `clip4__*.jpg` oleh user → bila disetujui, commit di `tahap-4-kalibrasi-v3` dan lanjut M3 Opsi 1 (analisis multi-frame 3–5 frame di AE).

---

# Arsip — Tahap 3 (Opus): audit + upgrade color engine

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

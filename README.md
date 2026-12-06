# peniruwarna

Panel After Effects 2025 untuk macOS Apple Silicon. Kamu pilih satu gambar referensi film, panel menghitung warnanya, lalu memasang look itu ke footage lewat lima adjustment layer yang bisa kamu atur sendiri.

## Yang perlu ada di Mac

- Mac dengan chip Apple Silicon (M1 atau lebih baru)
- After Effects 2025 (versi 25.x)
- Python 3.11 atau lebih baru. Python bawaan macOS (3.9) tidak cukup. Pasang Python 3.14 dari python.org kalau belum punya.
- Internet saat setup pertama, untuk mengunduh paket Python

## Pasang (sekali saja)

1. Unduh folder proyek ini dan taruh di tempat yang tetap, misalnya `Documents/peniruwarna`. Panel membaca langsung dari folder itu, jadi jangan dipindah sesudah dipasang.
2. Buka Terminal, masuk ke folder tadi, lalu jalankan:

   ```bash
   cd ~/Documents/peniruwarna
   ./setup.sh --link
   ```

   Perintah ini membuat lingkungan Python, memasang paket yang dibutuhkan, dan menautkan panel ke After Effects. Butuh beberapa menit. Kalau muncul "permission denied", jalankan `chmod +x setup.sh` lalu ulangi.
3. Izinkan panel yang belum bertanda tangan Adobe:

   ```bash
   defaults write com.adobe.CSXS.12 PlayerDebugMode 1
   defaults write com.adobe.CSXS.11 PlayerDebugMode 1
   ```
4. Di After Effects buka Settings › Scripting & Expressions, lalu centang Allow Scripts to Write Files and Access Network. Panel memakai izin ini untuk menyimpan frame footage dan LUT.
5. Tutup After Effects sepenuhnya, buka lagi, lalu pilih Window › Extensions › peniruwarna.

Kalau badge di pojok kanan atas panel bertuliskan Ready, semuanya sudah beres. Kalau tertulis Perlu Setup, panel menampilkan daftar centang. Tiap baris merah punya petunjuk perbaikannya. Tombol Salin perintah menyalin perintah setup lengkap dengan lokasi foldernya. Tempel di Terminal, tunggu selesai, lalu klik Cek Ulang.

## Cara pakai

1. Buka composition, lalu klik satu layer footage di timeline. Geser playhead ke frame yang mewakili adegan, karena panel menganalisis frame itu.
2. Di bagian Reference, pilih gambar. Ada tiga cara: klik Choose Reference, klik salah satu thumbnail di Library (isinya folder `Film Color Palette/`), atau seret file JPEG, PNG, atau WEBP ke panel.
3. Cek badge di bawah preview. Panel menebak jenis gambarnya: Palette Card (frame film dengan deretan warna di bawahnya), Film Still (frame film saja), atau Swatch Only (hanya kotak warna). Kalau tebakannya salah, ganti lewat dropdown di sebelahnya. Strip warna di bawahnya menunjukkan warna yang berhasil diambil.
4. Di Color Space Transform, pilih kamera atau kurva log footage di kiri. Gamut di kanan terisi otomatis, dan bisa kamu ubah. Footage Rec.709 biasa cukup memakai Rec.709 (no log).
5. Atur Match Strength. Default 70%.
   - Separate facial skin and surroundings memperlakukan kulit wajah dan sekitarnya secara terpisah.
   - Protect skin tones menjaga rona kulit supaya tidak bergeser jauh.
6. Klik Create Grade. Di footage 4K, ekspor frame memakan sekitar 3 detik. Bar progres di bawah menunjukkan tahapnya.

Sesudah grade jadi, geser Match Strength kapan saja dan hasilnya langsung berubah di composition. Angka di panel ikut berubah kalau kamu mengubah opacity layer `[PW] 03` langsung di After Effects.

## Layer yang dibuat

Lima adjustment layer muncul tepat di atas footage:

| Layer | Isinya |
|---|---|
| `[PW] 01 - CST In` | Mengubah log kamera ke Rec.709. Kosong kalau footage sudah Rec.709. |
| `[PW] 02 - Pre-Balance` | Penyesuaian exposure dan white balance sebelum pencocokan. |
| `[PW] 03 - Film Match` | LUT hasil pencocokan. Opacity layer ini adalah Match Strength. |
| `[PW] 04 - Skin & Color Tweak` | Hue/Saturation kosong untuk penyesuaian manual. |
| `[PW] 05 - Film Texture` | Glow dan grain. Dibuat dalam keadaan mati. Nyalakan lewat sakelar Film Texture di panel. |

## Merapikan dan membatalkan

- Group / Pre-compose Grade membungkus footage dan kelima layer jadi satu precomp bernama `[PW] Graded - <nama layer>`. Adjustment layer memengaruhi semua layer di bawahnya, jadi langkah ini menjaga grade hanya berlaku untuk footage tersebut. Match Strength dan Film Texture tetap bisa diatur dari panel.
- Restore Original menghapus kelima layer `[PW]`. Footage aslinya tidak disentuh. Kalau grade sudah di-group, footage tetap berada di dalam precomp. Hanya layer grade di dalamnya yang dihapus.
- Tiap aksi tercatat sebagai satu langkah Undo, jadi ⌘Z membatalkannya. Menggeser slider Match Strength mencatat beberapa langkah Undo.

## Di mana LUT disimpan

Panel menulis file `.cube` dan preset di folder `peniruwarna_luts` di samping file `.aep`. Selama project belum disimpan, file itu ada di `~/Library/Application Support/peniruwarna/luts`. Panel memberi tahu kalau project kamu belum disimpan. Simpan project dulu, lalu klik Create Grade lagi kalau mau LUT-nya ikut ke folder project.

## Batasan yang perlu kamu tahu

- Analisis memakai satu frame, yaitu posisi playhead saat Create Grade.
- LUT hanya mengubah warna. Benda yang warnanya mirip kulit, seperti meja kayu, ikut mendapat perlakuan kulit di dalam LUT.
- D-Log M memakai kurva D-Log karena DJI belum merilis rumus resminya. Hasilnya bisa sedikit meleset, dan panel menampilkan catatan itu saat kamu memilihnya.
- Create Grade pada composition yang sudah punya grade akan menggantinya.

## Kalau ada masalah

| Gejala | Yang dicoba |
|---|---|
| Panel tidak ada di Window › Extensions | Jalankan `./setup.sh --link` dan perintah `defaults write` di atas, lalu buka ulang After Effects sepenuhnya. |
| Badge Perlu Setup | Ikuti baris merah di daftar centang, lalu klik Cek Ulang. |
| "Frame dari After Effects tidak terbaca" | Pastikan izin menulis file aktif (langkah 4) dan playhead berada di dalam durasi layer. |
| After Effects membuka dialog meminta file LUT | Pilih file `.cube` yang disebut panel di folder `peniruwarna_luts`. |
| Create Grade nonaktif | Teks kecil di atas tombol menyebut alasannya, misalnya belum ada referensi atau belum ada layer terpilih. |

## Untuk pengembang

```bash
npm install
npm test        # ES3 gate untuk ExtendScript, tes bridge Node, tes engine Python
```

Arsitektur dan kontrak JSON ada di `CLAUDE.md` dan `docs/CONTRACTS.md`. Status terakhir dan langkah berikutnya ada di `docs/HANDOFF.md`. Debug panel lewat Chrome DevTools di `http://localhost:8088`.

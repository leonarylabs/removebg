# RemoveBG Studio

> **Penting:** 5 berkas model (`birefnet-lite-512.part00` sampai `part04`) dikirim terpisah dari zip ini karena batas ukuran unggahan. Letakkan kelimanya di folder `model/` (di sebelah `manifest.json`) sebelum diunggah ke GitHub.

Penghapus background foto yang berjalan 100% di browser (foto tidak pernah diunggah).
Model: **BiRefNet_lite** (MIT), dijalankan dengan **ONNX Runtime Web** (MIT). Semua berkas dihosting sendiri, tanpa CDN dan tanpa API berbayar.

## Isi folder

| Berkas | Fungsi |
|---|---|
| `index.html`, `app.js`, `core.js` | Aplikasi (UI, pemuatan model, pasca-proses tepi) |
| `vendor/` | ONNX Runtime Web (WASM) |
| `model/` | Model dipotong 5 bagian (maks 20 MiB) + `manifest.json` (SHA-256) |
| `_headers` | Header Cloudflare Pages (COOP/COEP agar multi-thread aktif, cache panjang) |
| `THIRD_PARTY_LICENSES.txt` | Teks lisensi pihak ketiga. **Jangan dihapus.** |
| `tools/` | Skrip untuk membuat ulang model dari bobot resmi (opsional) |

## Deploy gratis: GitHub + Cloudflare Pages

1. Buat repository baru di GitHub, lalu unggah **seluruh isi folder ini** (termasuk `_headers`, `model/`, `vendor/`).
   Tiap berkas di bawah 25 MiB, jadi bisa lewat tombol *Add file > Upload files* di web GitHub, atau lewat `git push`.
2. Di Cloudflare: *Workers & Pages* > *Create* > *Pages* > *Connect to Git* > pilih repository tadi.
3. Pengaturan build: *Framework preset* = None, *Build command* = kosongkan, *Build output directory* = `/` (atau kosong). Klik *Save and Deploy*.
4. Buka alamat `*.pages.dev` yang diberikan. Pemakaian pertama mengunduh model ±90 MB sekali saja, lalu tersimpan di browser.

Catatan: situs harus dibuka lewat HTTPS/HTTP (bukan klik dua kali `index.html` dari folder), karena memakai ES module dan WebAssembly.

## Lisensi dan asal model

- Kode dan bobot BiRefNet: MIT, © 2024 ZhengPeng (https://github.com/ZhengPeng7/BiRefNet).
- Bobot sumber: `BiRefNet-general-bb_swin_v1_tiny-epoch_232.pth` dari rilis resmi GitHub (SHA-256 `6a1e050c6ec2697e5ed268455df544782b023acf8643ab771250979094875ab1`).
- Model di `model/` adalah ekspor ONNX dari bobot tersebut pada input 512x512 (deformable conv diganti GridSample, bobot disimpan fp16, komputasi fp32). Skrip ada di `tools/`.
- Model ini dilatih dari dataset akademik. Lisensi MIT yang tercantum adalah lisensi bobot dari penulisnya; jika Anda butuh kepastian hukum untuk produk komersial skala besar, konsultasikan ke penasihat hukum.

## Batas yang perlu diketahui

- Gambar diperkecil otomatis bila sisi terpanjang > 4096 px.
- Model memilih objek utama yang paling dominan; objek kecil di pinggir foto bisa ikut terhapus.
- Butuh RAM sekitar 1,2 GB saat memproses; HP dengan RAM kecil bisa gagal (aplikasi menampilkan pesan).

# WebUI: penjelajah hasil RELLIS-3D

Aplikasi Streamlit untuk menjelajahi hasil eksperimen S0–S7 dan melihat scan uji dalam 3D.

Folder ini terpisah dari eksperimen:
- punya lingkungan Python sendiri (`webui/pyproject.toml`);
- hanya **membaca** `output/`;
- tidak melatih model dan tidak menulis apa pun ke folder eksperimen.

## Menjalankan

```bash
cd webui
uv sync                     # sekali saja: memasang streamlit, plotly, numpy, pandas, pillow
uv run streamlit run app.py
```

Buka http://localhost:8501. Untuk membaca salinan `output/` di tempat lain, set `RELLIS_OUTPUT=/path/ke/output` sebelum menjalankan aplikasi.

## Halaman

| Halaman | Isi |
|---|---|
| Ringkasan | Hasil utama: mIoU uji semua skenario (360° dan dalam FOV kamera) dan enam temuan utama, dengan angka yang dibaca langsung dari hasil |
| Satu skenario | Spesifikasi model, IoU per kelas (dalam FOV, 360°, luar FOV), kurva validasi, mIoU terhadap jarak, kebingungan terbesar, XAI, dan semua gambar notebook |
| Perbandingan | Selisih terhadap S3 dengan selang kepercayaan dan koreksi Holm, heatmap IoU per kelas, akurasi vs latensi, kesepakatan antarmodel (κ), dan seberapa jauh model saling melengkapi |
| Frame uji | mIoU tiap skenario pada 375 frame uji, frame tersulit, dan komposisi kelas per frame |
| Label dan sensor | Kesepakatan label LiDAR dan kamera menurut jarak dan kelas, label mana yang diikuti model saat keduanya berbeda, dan galat di batas kelas |
| Penampil scan 3D | Awan titik satu frame uji (3D atau tampak atas), diwarnai menurut label, prediksi, benar/salah, atau kesepakatan label, dengan titik yang diproyeksikan ke citra kamera |

## Data untuk penampil 3D

Lima halaman pertama hanya butuh `output/`. Penampil 3D juga butuh koordinat titik uji, yang hanya ada di *cache* eksperimen (`data/interim/scn_v1`) di molab.

1. Di molab, dari root repositori, jalankan:
   ```bash
   python webui/export/export_points.py
   ```
   Tambahkan `--no-images` untuk melewati citra kamera.
2. Salin folder `webui/data/points/` ke mesin yang menjalankan aplikasi. Ukurannya sekitar 70 MB dan tidak masuk git.

Skrip ini hanya membaca *cache* dan `data/raw/images.zip`, lalu menulis ke `webui/data/points/`. Prediksi tiap skenario tidak perlu diekspor karena sudah ada di `output/*/preds/test_pred_s0.npy`.

## Struktur

```
webui/
├── app.py                 navigasi halaman
├── views/                 satu file per halaman
├── lib/data.py            pembaca hasil (hanya-baca) dan perhitungan IoU dari confusion matrix
├── lib/ui.py              palet, template Plotly, komponen kecil
├── export/export_points.py  ekspor titik uji untuk penampil 3D (dijalankan di molab)
├── data/points/           hasil ekspor (tidak masuk git)
└── .streamlit/config.toml tema
```

## Catatan desain

Warna di setiap grafik punya satu arti, yaitu keluarga sensor skenario:

| Keluarga | Skenario | Warna |
|---|---|---|
| Per titik, tanpa konteks | S0–S2 | abu-abu kerikil |
| LiDAR dengan konteks spasial | S3, S7 | hijau lumut |
| Kamera saja | S4 | biru genangan |
| Fusi LiDAR + kamera | S5, S6 | coklat lumpur |

Warna kelas (rumput, lumpur, …) memakai peta warna RELLIS-3D yang sama dengan gambar di notebook, dan hanya dipakai saat titik digambar.

Angka desimal memakai koma.

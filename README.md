<h1 align="center">Segmentasi Semantik <i>Point Cloud</i> LiDAR Velodyne Berbasis Fusi Multimodal Warna RGB Kamera Basler pada RELLIS-3D</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.14-EE4C2C" alt="PyTorch 2.14">
  <img src="https://img.shields.io/badge/CUDA-13-76B900" alt="CUDA 13">
  <img src="https://img.shields.io/badge/Dataset-RELLIS--3D-F28C28" alt="Dataset RELLIS-3D">
  <img src="https://img.shields.io/badge/Lisensi_Data-CC_BY--NC--SA_3.0-lightgrey" alt="Lisensi data CC BY-NC-SA 3.0">
</p>

<br>

Proyek ini melakukan segmentasi semantik per titik pada *scan* LiDAR Velodyne VLP-32C di lingkungan *off-road* [RELLIS-3D](https://github.com/unmannedlab/RELLIS-3D): setiap titik diberi salah satu dari 14 kelas (rumput, pohon, lumpur, genangan, orang, dan lain-lain). Pertanyaan utamanya adalah apakah menambahkan kamera Basler ke LiDAR membantu. Pertanyaan ini dijawab dengan delapan skenario (S0–S7) yang memakai *pipeline* data, *split*, anggaran pelatihan, dan protokol evaluasi yang sama, dan hanya berbeda pada model dan metode pelatihannya.

Final Project mata kuliah Data Mining, semester 3 tahun ajaran 2025/2026, Departemen Teknik Informatika, Institut Teknologi Sepuluh Nopember.

Notebook utama tersedia pada [`notebook/08_s3_pointunet_lidar.ipynb`](notebook/08_s3_pointunet_lidar.ipynb) (model terbaik) dan [`notebook/13_comparison.ipynb`](notebook/13_comparison.ipynb) (perbandingan semua skenario).

---

## Daftar Isi

- [Daftar Isi](#daftar-isi)
- [Ringkasan Hasil](#ringkasan-hasil)
- [Tujuan Penelitian](#tujuan-penelitian)
- [Dataset dan Tugas](#dataset-dan-tugas)
- [Metodologi](#metodologi)
  - [Satu lingkungan untuk semua skenario](#satu-lingkungan-untuk-semua-skenario)
  - [Skenario](#skenario)
  - [Isi setiap notebook skenario (05–12)](#isi-setiap-notebook-skenario-0512)
  - [Evaluasi dan statistik](#evaluasi-dan-statistik)
- [Hasil Eksperimen](#hasil-eksperimen)
  - [Temuan](#temuan)
- [Struktur Repositori](#struktur-repositori)
- [Artefak yang Dihasilkan](#artefak-yang-dihasilkan)
- [Reproduksibilitas](#reproduksibilitas)
  - [Lingkungan](#lingkungan)
  - [Data](#data)
  - [Urutan menjalankan](#urutan-menjalankan)
  - [Skrip](#skrip)
- [Keterbatasan dan Rencana Penelitian Lanjutan](#keterbatasan-dan-rencana-penelitian-lanjutan)
  - [Keterbatasan](#keterbatasan)
  - [Rencana lanjutan](#rencana-lanjutan)
- [Kesimpulan](#kesimpulan)
- [Laporan](#laporan)
- [Tim Penyusun](#tim-penyusun)
- [Sumber Dataset](#sumber-dataset)

---

## Ringkasan Hasil

- **Model terbaik:** S3, kNN Point U-Net yang hanya memakai LiDAR, dengan mIoU uji **0,366 ± 0,007** (rerata ± SD dari 3 *seed*).
- **Konteks spasial paling menentukan.** Membiarkan model melihat titik-titik tetangganya menaikkan mIoU uji dari 0,18 menjadi 0,37.
- **Fusi kamera tidak memberi kenaikan yang terukur pada data uji.** Fusi bergerbang S5 unggul pada data validasi, tetapi pada data uji berada di bawah S3 untuk 360° dan setara dengan S3 di dalam FOV kamera.
- **Kamera membantu pada permukaan basah** (lumpur dan genangan), tetapi kedua kelas ini tetap menjadi titik terlemah semua model.
- **Label ikut menjadi masalah.** Label LiDAR hanya sama dengan label piksel kamera pada 80,6% titik uji di dalam FOV, dan jauh lebih rendah untuk lumpur dan batang kayu.

Rincian angka dan grafik ada di bagian [Hasil Eksperimen](#hasil-eksperimen). Log semua eksperimen, termasuk yang gagal, ada di [`documents/EXPERIMENTS.md`](documents/EXPERIMENTS.md).

---

## Tujuan Penelitian

1. Mengukur seberapa jauh fitur per titik buatan tangan dapat membawa performa (S0–S2).
2. Mengukur nilai konteks spasial yang dipelajari model, dibanding fitur per titik (S3, S7).
3. Mengukur informasi yang dibawa kamera sendirian (S4) dan nilai tambah fusi LiDAR + kamera pada tingkat fitur (S5).
4. Menguji apakah *loss* multimodal khusus (L_FCM) membuat fusi lebih berguna (S6).
5. Memahami **mengapa** model gagal: kualitas label, galat di batas kelas, ketidakpastian, ruang laten, dan kesepakatan antarskenario.

Semua perbandingan dilaporkan dengan jujur: rerata ± SD antar-*seed*, selang kepercayaan *bootstrap*, dan hasil negatif tetap dilaporkan.

---

## Dataset dan Tugas

| Butir | Nilai |
|---|---|
| Dataset | RELLIS-3D: *scan* Velodyne VLP-32C + citra kamera Basler, sekuens 00000–00004 |
| Unit prediksi | satu titik LiDAR |
| Kelas | 14 kelas aktif: *grass, tree, pole, water, vehicle, log, person, fence, bush, concrete, barrier, puddle, mud, rubble*. Kelas *void* dibuang. |
| *Split* | *split* frame resmi RELLIS-3D. Diambil subset terstratifikasi 1.500 frame: latih 900 / validasi 225 / uji 375 (40% kuota kelas langka, 60% proporsional per sekuens) |
| Jumlah titik setelah praproses | latih 17,8 juta, validasi 4,8 juta, uji 6,8 juta (15,9% titik uji berada di dalam FOV kamera) |
| Metrik | mIoU atas 14 kelas, ditambah OA, F1 makro/terbobot, dan IoU per kelas. Dilaporkan untuk 360° dan di dalam FOV kamera. |

**Praproses** (`E002_features`, [`src/features.py`](src/features.py)):

1. Label dipetakan dari 20 ID mentah ke 0..13, dan *void* dibuang.
2. Titik dibatasi pada jarak 1–50 m lalu divoxelisasi 0,08 m.
3. Konteks lokal (grid XY 0,5 m) dihitung pada awan titik penuh hasil voxelisasi, sebelum *subsampling* apa pun.
4. Titik LiDAR diproyeksikan ke citra dengan `T_cam←vel = inv(T_transforms) · T_vel2os1` dan distorsi Brown-Conrady.
5. Eksposur RGB dinormalisasi per frame (p2–p98).
6. *Scaler z-score* di-*fit* hanya pada data latih. Statistik RGB hanya memakai titik di dalam FOV, dan RGB di luar FOV di-nol-kan setelah standardisasi.

Hasilnya 15 fitur per titik: 11 dari LiDAR dan 4 dari kamera (3 kanal RGB + penanda di dalam FOV).

Label Velodyne pada RELLIS-3D ditransfer dari label Ouster, bukan dilabeli manual. Ini menjelaskan sebagian *noise* label yang dibahas di bawah.

---

## Metodologi

### Satu lingkungan untuk semua skenario

Semua skenario memakai lingkungan yang sama, [`src/harness/`](src/harness/):

- *cache* titik yang sama (`data/interim/scn_v1`) dan *scaler* yang sama (di-*fit* pada data latih saja);
- *seed* 0, 1, dan 2, dengan *checkpoint* dipilih berdasarkan mIoU validasi terbaik;
- pascaproses (penghalusan kNN dan/atau *test-time augmentation*) dipilih pada data validasi;
- data uji dievaluasi satu kali, setelah *checkpoint* ditetapkan.

Notebook skenario hanya mengubah `CFG["model"]` dan `CFG["method"]`.

### Skenario

| ID | Notebook | Model | Metode pelatihan | Pertanyaan yang dijawab |
|---|---|---|---|---|
| S0 | `05_s0_gbdt` | XGBoost, 15 fitur | *log-loss* + *data mining* global (informasi unik per grup fitur, *confident learning*, validasi adversarial) | Sejauh mana fitur buatan tangan? |
| S1 | `06_s1_mlp_lidar` | PointMLPNet, 11 fitur | *cross-entropy* | Acuan LiDAR per titik |
| S2 | `07_s2_mlp_fusion` | PointMLPNet, 15 fitur | *cross-entropy* | Apa nilai tambah RGB per titik? |
| S3 | `08_s3_pointunet_lidar` | kNN Point U-Net multiskala (PyTorch murni) | CE + Lovász | Apa nilai tambah konteks spasial yang dipelajari? |
| S4 | `09_s4_camera` | ResNet-34 beku (layer2+3) + MLP, hanya di dalam FOV | *cross-entropy* | Apa yang diketahui kamera sendirian? |
| S5 | `10_s5_gated_fusion` | Point U-Net + ResNet, fusi bergerbang per titik | CE + Lovász | Apa nilai tambah fusi tingkat fitur? |
| S6 | `11_s6_gated_fcm` | sama dengan S5 | L_FCM: *head* bantu LiDAR/kamera, distilasi, InfoNCE, pembobotan ketidakpastian, *modality dropout* | Apa nilai tambah *loss* multimodal? |
| S7 | `12_s7_salsanext` | SalsaNext pada citra *range* 64×1024 | CE + Lovász | Seberapa dekat dengan arsitektur SOTA terpublikasi? |
| – | `13_comparison` | – | *bootstrap* berpasangan + Holm, CKA, Pareto, konteks SOTA, analisis lintas skenario | Perbedaan mana yang nyata? |

### Isi setiap notebook skenario (05–12)

1. **Tampilan praproses.** Apa yang diterima model ini.
2. **Pelatihan.** 3 *seed*, dengan kurva belajar.
3. **Evaluasi.** 360° dan di dalam FOV, IoU per kelas, *confusion matrix*, akurasi terhadap jarak.
4. **Pascaproses.** Dipilih pada data validasi.
5. **Analisis lanjutan.** Galat per kelas, jarak, dan sekuens, serta kalibrasi (*temperature scaling*, ECE).
6. **XAI.** *Permutation importance*, *Integrated Gradients*, uji *deletion/insertion*, dan nilai Shapley per modalitas untuk model fusi.
7. **Ruang laten.** UMAP, kemurnian kNN, *linear probe*, dimensi intrinsik.
8. **Visualisasi lanjutan**, memakai bobot *seed* 0 yang tersimpan:
   - citra kamera vs proyeksi LiDAR dan seberapa sepakat label keduanya;
   - apa yang dilihat model (tampilan citra dan tampilan dari atas / BEV);
   - entropi prediksi;
   - PCA laten yang ditampilkan sebagai warna pada adegan;
   - untuk model fusi, peta apakah tiap titik condong ke LiDAR atau kamera;
   - *k-means* pada ruang laten;
   - analisis batas kelas dan analisis *noise* label;
   - interpretasi singkat ("Bacaan").

Notebook `01`–`04` berisi audit data (E000), EDA lengkap pada 5.950 frame (E001), praproses (E002), serta *baseline* PointMLPNet pertama, ablasi, dan XAI awal (E003–E005).

### Evaluasi dan statistik

- **mIoU** dihitung dari *confusion matrix* yang dijumlahkan atas semua frame uji, dirata-ratakan atas kelas yang muncul pada label.
- ***Noise* antar-*seed*:** setiap angka adalah rerata ± SD dari 3 *seed*. Selisih yang lebih kecil dari sekitar 2 SD tidak dianggap sebagai temuan.
- **Uji berpasangan terhadap S3:**
  - *bootstrap frame:* mengambil ulang frame uji (2.000 kali);
  - *bootstrap blok sekuens:* mengambil ulang sekuens utuh. Uji ini lebih konservatif karena data uji hanya berisi 3 sekuens;
  - nilai p dikoreksi dengan metode Holm.
- **Kalibrasi:** satu suhu (*temperature*) di-*fit* pada data validasi, ECE dilaporkan sebelum dan sesudahnya.
- **Kesetiaan XAI** diuji dengan kurva *deletion/insertion* terhadap *baseline* acak. *Grad-CAM pointing* dan pangsa grup IG gagal uji ini dan ditandai tidak setia di notebook.
- **Bagian 8 dan notebook 13 bagian 7:**
  - selang kepercayaan memakai *bootstrap* atas frame, bukan atas titik, karena titik dalam satu frame tidak saling bebas;
  - kesepakatan antarskenario memakai Cohen's κ;
  - angka *oracle* dan *majority vote* hanya menggambarkan data, bukan hasil model.

---

## Hasil Eksperimen

mIoU uji atas 14 kelas (*void* diabaikan), rerata ± SD dari 3 *seed*. *Checkpoint* dan pascaproses dipilih pada data validasi saja, dan data uji dievaluasi satu kali. "Dalam FOV" hanya memakai titik yang terlihat kamera (sekitar 16% dari semua titik).

| ID | Model | Masukan | mIoU validasi | mIoU uji (360°) | mIoU uji (dalam FOV) | Parameter | ms/*scan* |
|---|---|---|---|---|---|---|---|
| S0 | XGBoost | 15 fitur titik | 0,222 ± 0,001 | 0,186 ± 0,002 | 0,175 ± 0,002 | – | 7 |
| S1 | PointMLPNet | 11 fitur LiDAR | 0,232 ± 0,001 | 0,181 ± 0,002 | 0,168 ± 0,001 | 0,10 M | 6 |
| S2 | PointMLPNet | LiDAR + RGB (fusi awal) | 0,235 ± 0,001 | 0,184 ± 0,001 | 0,175 ± 0,002 | 0,10 M | 5 |
| **S3** | **kNN Point U-Net** | **LiDAR saja** | 0,469 ± 0,001 | **0,366 ± 0,007** | 0,328 ± 0,002 | 0,74 M | 68 |
| S4 | ResNet-34 beku + MLP | Kamera saja | 0,307 ± 0,002 (dalam FOV) | tidak bermakna¹ | 0,252 ± 0,001 | 0,15 M | 3 |
| S5 | Point U-Net + ResNet, fusi bergerbang | LiDAR + kamera | **0,485 ± 0,001** | 0,328 ± 0,010 | **0,331 ± 0,004** | 0,87 M | 88 |
| S6 | S5 + *loss* multimodal L_FCM | LiDAR + kamera | 0,466 ± 0,007 | 0,316 ± 0,027 | 0,317 ± 0,023 | 0,87 M | 79 |
| S7 | SalsaNext (citra *range* 64×1024) | LiDAR saja | 0,365 ± 0,013 | 0,281 ± 0,004 | 0,283 ± 0,005 | 6,71 M | 15 |

¹ S4 hanya memprediksi titik di dalam FOV kamera, sehingga skor 360°-nya (0,066) menghitung semua titik di luar FOV sebagai salah.

![Ringkasan hasil uji](output/13_comparison/figures/c1_overview.png)

### Temuan

- **Konteks spasial paling menentukan.** S3 menaikkan mIoU uji dari 0,18 menjadi 0,37, sekitar 25 kali SD antar-*seed*. S3 juga stabil terhadap jarak (0,33 pada 3 m, 0,31 pada 40 m), sedangkan MLP per titik turun dari 0,26 menjadi 0,10.
- **Fusi kamera tidak memberi kenaikan yang terukur pada data uji.**
  - S5 terbaik pada data validasi, tetapi pada data uji berada di bawah S3 untuk 360° (Δ −0,039, CI *bootstrap* frame [−0,050; −0,031]) dan setara dengan S3 di dalam FOV (Δ +0,003, CI [−0,004; +0,011], tidak signifikan).
  - *Loss* tambahan pada S6 juga tidak menambah apa-apa.
  - Model fusi condong ke LiDAR: rerata bobot gerbangnya 0,64, dan nilai Shapley modalitasnya φ_L 0,246 vs φ_C 0,070.
- **Kamera membantu pada permukaan basah.** Lumpur, genangan, dan rumput sama-sama datar, sehingga geometri saja hampir tidak bisa membedakannya. Di dalam FOV, S5 menaikkan IoU lumpur lebih dari dua kali lipat dibanding S3 (0,17 vs 0,07), dan pada genangan, S4 yang hanya memakai kamera (0,35) dan SalsaNext S7 (0,28) mengungguli S3 (0,07). Meski begitu, tidak ada model yang melewati 0,17 pada lumpur atau 0,35 pada genangan, sehingga permukaan basah tetap menjadi titik terlemah.
- **Label ikut menjadi masalah.** Pada titik uji di dalam FOV, label LiDAR sama dengan label piksel kamera hanya pada 80,6% titik: 87% di bawah 5 m, turun menjadi 68% di atas 30 m. Untuk lumpur kesepakatannya 34%, untuk batang kayu (*log*) 2%. Saat kedua label berbeda, model sering memprediksi label kamera (32–39% secara umum, 57–94% pada lumpur).
- **Galat terkonsentrasi di batas kelas.** Titik yang berjarak kurang dari 0,4 m dari kelas lain adalah 20% dari semua titik, tetapi menyumbang 36–40% galat model berkonteks. mIoU di batas kira-kira setengah dari mIoU di bagian dalam objek.
- **Skenario saling melengkapi, tetapi *voting* sederhana tidak memanfaatkannya.** Di dalam FOV, 95% titik benar pada setidaknya satu skenario, tetapi *majority vote* biasa (0,288) lebih rendah dari model tunggal terbaik (0,332). Angka ini hanya menggambarkan data, bukan hasil model.
- **Area dalam FOV lebih sulit bagi semua model**, termasuk model yang hanya memakai LiDAR. Jalur di depan robot memuat hampir semua titik lumpur, genangan, puing (*rubble*), dan batang kayu, sedangkan mIoU memberi bobot sama pada setiap kelas.

![Ringkasan visualisasi lanjutan: kesepakatan label, galat di batas kelas, kesepakatan antarskenario](output/13_comparison/figures/c11_viz_summary.png)

---

## Struktur Repositori

```
.
├── notebook/                  notebook Jupyter yang sudah dieksekusi, lengkap dengan output dan gambar
│   ├── 01_data.ipynb … 04_modeling.ipynb      audit data, EDA, praproses, baseline pertama
│   ├── 05_s0_gbdt.ipynb … 12_s7_salsanext.ipynb  skenario S0–S7
│   ├── 10_s5_gated_fusion_rerun.ipynb          replikasi S5 yang tidak direncanakan (lihat EXPERIMENTS E011b)
│   ├── 13_comparison.ipynb                     perbandingan lintas skenario
│   └── scenarios.json                          ID skenario → notebook / folder output
├── src/
│   ├── rellis.py              helper RELLIS-3D: peta kelas, warna, membaca arsip langsung dari zip
│   ├── eda_pass.py            satu pass EDA per frame (dipakai proses worker)
│   ├── features.py            praproses E002 (fitur, voxelisasi, scaler dari data latih)
│   ├── model.py               PointMLPNet, loop pelatihan GPU, metrik (notebook 04)
│   └── harness/               lingkungan bersama untuk semua skenario
│       ├── data.py            cache titik, xyz mentah, dan piksel (u, v)
│       ├── models.py          PointMLPNet, kNN Point U-Net, MLP kamera, fusi bergerbang, SalsaNext
│       ├── losses.py          CE, Lovász-Softmax, L_FCM
│       ├── train.py           runner 3 seed, checkpoint berdasarkan mIoU validasi, prediksi dengan TTA
│       ├── evaluate.py        metrik, pascaproses, kalibrasi
│       ├── mining.py          data mining global S0
│       ├── xai.py             tahap XAI
│       ├── latent.py          analisis ruang laten
│       ├── viz.py             bagian 8 (visualisasi lanjutan)
│       ├── compare.py         statistik notebook 13
│       ├── compare_viz.py     notebook 13 bagian 7 (analisis lintas skenario)
│       └── stages.py          tahap-tahap yang dipanggil setiap notebook, berurutan
├── scripts/                   generator notebook dan alat pemeliharaan (lihat Reproduksibilitas)
├── webui/                     aplikasi Streamlit untuk menjelajahi hasil (terpisah, hanya membaca output/)
├── output/<NN_nama>/          semua yang ditulis notebook (gambar, metrik, prediksi)
├── report/
│   ├── main.tex               proposal awal (LaTeX IEEE)
│   └── proposal/              laporan hasil (Typst): proposal_fp.typ, proposal_fp.pdf, figures/
├── documents/
│   ├── COMPETITION.md         fakta proyek: kelas, peta label, split, metrik, ID unduhan
│   └── EXPERIMENTS.md         log eksperimen, satu baris per run
├── contoh/contoh.ipynb        template notebook dari mata kuliah (hanya-baca)
├── data/                      arsip mentah dan cache (tidak masuk git)
├── pyproject.toml, uv.lock    lingkungan Python
└── AGENTS.md                  konvensi untuk agen pemrograman
```

Semua notebook disimpan **lengkap dengan output**, sehingga bisa dibaca langsung di GitHub tanpa menjalankan apa pun.

---

## Artefak yang Dihasilkan

Setiap skenario menulis ke `output/<NN_nama>/`:

| Path | Isi |
|---|---|
| `metrics.json` | semua angka di notebook: kurva latih, metrik validasi/uji per *seed*, pascaproses, kalibrasi, XAI, laten |
| `config.json`, `log.txt` | CFG yang dipakai dan log run |
| `figures/*.png` | semua gambar, dinomori sesuai bagian notebook (`8_1` … `8_8` untuk bagian 8) |
| `preds/test_cm_{all,fov}[_post]_s{0,1,2}.npy` | *confusion matrix* uji per frame, sebelum dan sesudah pascaproses, 360° dan dalam FOV |
| `preds/test_{pred,conf,entropy}_s0.npy` | kelas, *confidence*, dan entropi *seed* 0 untuk setiap titik uji |
| `latent/` | vektor laten pada sampel uji dalam FOV yang sama untuk semua skenario (untuk CKA) |
| `viz.json` | angka-angka bagian 8 |
| `models/` | bobot model (diabaikan oleh git) |

`output/13_comparison/` berisi gambar lintas skenario (`c1`–`c11`), `metrics.json`, dan `viz_compare.json`.

---

## Reproduksibilitas

### Lingkungan

Python ≥ 3.10 dan GPU CUDA untuk skenario berbasis jaringan saraf. Dengan [uv](https://docs.astral.sh/uv/):

```bash
uv sync                                   # memasang pyproject.toml / uv.lock
uv pip install xgboost umap-learn torchvision nbformat
```

*Harness* juga membutuhkan `xgboost` (S0), `torchvision` (ResNet-34 untuk S4–S6), dan `umap-learn` (plot laten), yang belum tercantum di `pyproject.toml`. Run kami memakai GPU RTX PRO 6000 (96 GB) di molab. Tidak perlu pustaka *sparse convolution*: model titik ditulis dengan PyTorch murni.

### Data

Unduh arsip RELLIS-3D ke `data/raw/` dan biarkan tetap dalam bentuk zip (kode membacanya langsung). *Harness* mengharapkan nama-nama berikut:

| File di `data/raw/` | Isi |
|---|---|
| `vel_bin.zip` | *scan* Velodyne (format SemanticKITTI `.bin`, 5,6 GB) |
| `vel_label.zip` | label Velodyne (`.label`) |
| `images.zip` | citra Basler (11 GB) |
| `image_label_id.zip` | label citra (hanya untuk memeriksa kalibrasi dan *noise* label) |
| `vel2os1.zip`, `transforms.zip`, `camera_info.zip` | Velodyne→Ouster, kamera→Ouster, dan intrinsik kamera |

ID Google Drive untuk setiap arsip ada di [`documents/COMPETITION.md`](documents/COMPETITION.md#downloads-google-drive-ids-from-the-readme) dan bisa diunduh dengan `gdown`. Google Drive kadang membatasi unduhan file besar; README RELLIS-3D menyediakan *mirror* Baidu.

### Urutan menjalankan

```bash
jupyter nbconvert --to notebook --execute --inplace notebook/01_data.ipynb
jupyter nbconvert --to notebook --execute --inplace notebook/02_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace notebook/03_preprocessing.ipynb
# skenario: urutan bebas, masing-masing berdiri sendiri
jupyter nbconvert --to notebook --execute --inplace notebook/08_s3_pointunet_lidar.ipynb
# … 05–12, lalu:
jupyter nbconvert --to notebook --execute --inplace notebook/13_comparison.ipynb
```

- Run skenario pertama membangun *cache* bersama `data/interim/scn_v1`, dan run berikutnya memakainya ulang.
- Satu skenario butuh 7–120 menit di GPU kami (S3, S5, dan S6 paling lama).
- Langkah yang artefaknya sudah ada di `output/` akan memakai ulang artefak tersebut.
- ***Smoke test*:** set `SCN_DEBUG=1` untuk menjalankan skenario pada subset kecil (setiap frame ke-60, 1 *seed*, 2 *epoch*) dalam sekitar satu menit. Run *debug* menulis ke `output/<NN_nama>_smoke/`.

**Peringatan:** menjalankan ulang notebook skenario akan menimpa folder `output/<NN_nama>/`-nya. Aturan proyek: run ulang mendapat ID eksperimen dan folder baru, jadi salin notebook ke nama baru terlebih dahulu.

### Skrip

| Skrip | Kegunaan |
|---|---|
| `scripts/build_scenarios.py` | Membangkitkan notebook 05–13 dari satu template. **Skrip ini menimpa notebook yang sudah dieksekusi**, jadi hanya dipakai untuk mulai dari awal. |
| `scripts/comparison_nb.py`, `scripts/viz_section.py` | Definisi sel untuk notebook 13 dan bagian 8 (diimpor oleh *builder*) |
| `scripts/splice_viz.py` | Menambahkan bagian 8 ke notebook skenario yang sudah dieksekusi tanpa melatih ulang (`build`, lalu `splice`) |
| `scripts/compare_viz_section.py` | Hal yang sama untuk notebook 13 bagian 7 |
| `scripts/viz_reading.py` | Menulis sel interpretasi "Bacaan" dari `viz.json` / `viz_compare.json` |
| `scripts/embed_figures.py` | Menyisipkan PNG tersimpan ke notebook yang sel gambarnya hanya berisi teks `<Figure size …>` (tersedia `--dry-run`) |
| `scripts/recalibrate.py` | Menghitung ulang *temperature scaling* dan ECE dengan *fit* yang sudah diperbaiki |
| `report/proposal/figures/make_results_figures.py` | Membangun ulang gambar laporan dari `output/` |

### WebUI

Folder [`webui/`](webui/) berisi aplikasi Streamlit untuk menjelajahi hasil: ringkasan, satu skenario, perbandingan, frame uji, label dan sensor, serta penampil scan 3D. Aplikasi ini punya lingkungan Python sendiri dan hanya membaca `output/`.

```bash
cd webui
uv sync
uv run streamlit run app.py
```

Penampil 3D membutuhkan ekspor titik uji dari molab; caranya ada di [`webui/README.md`](webui/README.md).

---

## Keterbatasan dan Rencana Penelitian Lanjutan

### Keterbatasan

- **Subset dan jadwal pelatihan.** Kami melatih pada 1.500 frame selama maksimal 30 *epoch* (MLP) atau 15 *epoch* (U-Net, SalsaNext). Angka RELLIS-3D terpublikasi (SalsaNext 0,431 mIoU) memakai data penuh, *scan* Ouster-64, *split* berbeda, dan pelatihan lebih lama, sehingga hanya menjadi konteks, bukan pembanding setara.
- **Sedikit sekuens uji.** Data uji hanya mencakup 3 sekuens, sehingga CI *bootstrap* blok sekuens lebar. S3 vs S5 untuk 360° signifikan menurut *bootstrap* frame, tetapi tidak menurut *bootstrap* blok (p_Holm 0,068).
- ***Noise* label.** Label Velodyne ditransfer, bukan dilabeli manual. Ketidaksepakatan dengan label kamera paling besar justru pada kelas yang seharusnya terbantu kamera (lumpur, genangan, batang kayu).
- **Kelas yang hilang.** Data validasi tidak memiliki titik *water, pole, vehicle,* dan *fence*, sehingga pemilihan *checkpoint* hanya memantau 10 kelas. Data uji hanya memiliki 4 titik *water*.
- **Bobot S5.** Bobot S5 di repositori berasal dari run replikasi (E011b). Hasilnya sama dengan run asli dalam selisih 0,001 mIoU, tetapi run ini menimpa bobot asli di molab.
- **Nondeterminisme GPU.** Menjalankan ulang bobot tersimpan mereproduksi mIoU dalam selisih 0,0003, tetapi tidak identik bit demi bit.

### Rencana lanjutan

- ***Ensemble* yang bobotnya dipilih pada data validasi**, karena skenario terbukti saling melengkapi tetapi *voting* sederhana tidak memanfaatkannya.
- **Analisis dalam FOV vs luar FOV per kelas dan per jarak**, untuk memastikan apakah kelas seperti *person* lebih sulit di depan robot karena jaraknya lebih jauh.
- **Pembersihan atau pembobotan ulang label** pada kelas dengan kesepakatan LiDAR–kamera rendah (lumpur, genangan, batang kayu).
- **Data penuh dan jadwal lebih panjang** untuk S3 dan S7, agar lebih dekat dengan pengaturan SOTA terpublikasi.

---

## Kesimpulan

Pada subset RELLIS-3D ini, konteks spasial yang dipelajari model jauh lebih penting daripada menambahkan kamera. Point U-Net yang hanya memakai LiDAR (S3, 0,366 mIoU uji) adalah model terbaik, sedangkan fusi kamera (S5, S6) unggul di validasi tetapi tidak memberi kenaikan yang terukur pada data uji. Kamera tetap berguna untuk permukaan basah yang datar, tetapi kelas-kelas tersebut juga merupakan kelas dengan label paling tidak konsisten. Karena itu, perbaikan berikutnya kemungkinan besar datang dari kualitas label dan pemanfaatan kelebihan tiap skenario, bukan dari arsitektur fusi yang lebih rumit.

---

## Laporan

Laporan lengkap (bahasa Indonesia) tersedia di [`report/proposal/proposal_fp.pdf`](report/proposal/proposal_fp.pdf), dibangun dari `proposal_fp.typ`:

```bash
cd report/proposal
python figures/make_results_figures.py          # opsional: bangun ulang gambar dari output/
uvx --from typst python -c "import typst; typst.compile('proposal_fp.typ', output='proposal_fp.pdf')"
```

---

## Tim Penyusun

| Nama |
|---|
| Rasya Arya Ramadhan |
| Benedictus Ryu Gunawan |
| Hilal Tsabituls Azmi |
| Firdaus Mangkona |
| Irzam Hafis Febiansyah |

---

## Sumber Dataset

RELLIS-3D dirilis dengan lisensi **CC BY-NC-SA 3.0** (non-komersial). Data mentah tidak disimpan di repositori ini. Jika memakai karya ini, kutip dataset-nya:

```bibtex
@inproceedings{jiang2021rellis,
  title     = {RELLIS-3D Dataset: Data, Benchmarks and Analysis},
  author    = {Jiang, Peng and Osteen, Philip and Wigness, Maggie and Saripalli, Srikanth},
  booktitle = {IEEE International Conference on Robotics and Automation (ICRA)},
  year      = {2021}
}
```

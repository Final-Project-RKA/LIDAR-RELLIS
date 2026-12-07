// ============================================================================
// KONFIGURASI IDENTITAS PENULIS (Sesuaikan NRP dan email sebelum pengumpulan final)
// ============================================================================
#let paper_title = "Segmentasi Semantik Point Cloud LiDAR Velodyne Berbasis Fusi Multimodal Fitur Warna RGB Kamera Basler pada Lingkungan Off-Road (RELLIS-3D)"
#let paper_subtitle = "Proposal Final Project Mata Kuliah Data Mining"
#let authors = (
  (name: "Rasya Arya Ramadhan", nrp: "NRP [Isi NRP]"),
  (name: "Benedictus Ryu Gunawan", nrp: "NRP [Isi NRP]"),
  (name: "Hilal Tsabituls Azmi", nrp: "NRP [Isi NRP]"),
  (name: "Firdaus Mangkona", nrp: "NRP [Isi NRP]"),
  (name: "Irzam Hafis Febiansyah", nrp: "NRP [Isi NRP]"),
)
#let affiliation = "Departemen Teknik Informatika, Fakultas Teknologi Elektro dan Informatika Cerdas, Institut Teknologi Sepuluh Nopember"
#let contact_email = "[email_ketua@kampus.ac.id]"
#let course_info = "Mata Kuliah Data Mining, Semester 3, Tahun Akademik 2025/2026"

// ============================================================================
// PENGATURAN HALAMAN & TIPOGRAFI STANDAR IEEE (A4, 2 KOLOM, MONOKROM HITAM-PUTIH)
// ============================================================================
#set document(title: paper_title, author: authors.map(a => a.name))

#set page(
  paper: "a4",
  margin: (top: 19mm, bottom: 20mm, left: 16mm, right: 16mm),
  footer: context {
    align(center)[#text(size: 8.5pt, fill: black)[#counter(page).display()]]
  },
)

#set text(
  font: "Libertinus Serif",
  size: 9.5pt,
  fill: black,
  lang: "id",
  hyphenate: true,
)

#set par(
  justify: true,
  leading: 0.52em,
  spacing: 0.54em,
  first-line-indent: 1.2em,
)

#set math.equation(numbering: "(1)")

#set heading(numbering: (..nums) => {
  let arr = nums.pos()
  if arr.len() == 1 {
    numbering("I.", arr.at(0))
  } else if arr.len() == 2 {
    numbering("A.", arr.at(1))
  } else {
    numbering("1)", arr.at(2))
  }
})

#show heading.where(level: 1): it => {
  set align(center)
  set text(size: 10pt, weight: "bold", fill: black)
  v(0.8em, weak: true)
  smallcaps(it)
  v(0.35em, weak: true)
}

#show heading.where(level: 2): it => {
  set align(left)
  set text(size: 9.5pt, weight: "bold", style: "italic", fill: black)
  v(0.6em, weak: true)
  it
  v(0.25em, weak: true)
}

#show figure.where(kind: table): set figure.caption(position: top)
#show figure.caption: it => {
  set text(size: 8.5pt, fill: black)
  align(center, it)
}

#show table: set text(size: 8pt, fill: black)
#show table: set par(justify: false, leading: 0.46em)
#set table(
  stroke: (x, y) => (
    top: if y == 0 { 0.9pt + black } else if y == 1 { 0.6pt + black } else { 0pt },
    bottom: 0.6pt + black,
  ),
  inset: (x: 4pt, y: 3.2pt),
)

// ============================================================================
// BLOK JUDUL DAN IDENTITAS PENULIS (1 KOLOM PENUH)
// ============================================================================
#align(center)[
  #text(size: 8.5pt, weight: "bold", tracking: 0.06em)[#upper(paper_subtitle)]
  #v(0.3em)
  #text(size: 15.5pt, weight: "bold")[#paper_title]
  #v(0.7em)
  #grid(
    columns: (1fr, 1fr, 1fr),
    row-gutter: 7pt,
    column-gutter: 10pt,
    align: center,
    ..authors.slice(0, 3).map(a => [
      #text(size: 9.2pt, weight: "bold")[#a.name] \
      #text(size: 8pt)[#a.nrp]
    ])
  )
  #v(0.4em)
  #grid(
    columns: (1fr, 1fr),
    column-gutter: 16pt,
    align: center,
    ..authors.slice(3, 5).map(a => [
      #text(size: 9.2pt, weight: "bold")[#a.name] \
      #text(size: 8pt)[#a.nrp]
    ])
  )
  #v(0.45em)
  #text(size: 8.5pt)[#affiliation] \
  #text(size: 8pt, style: "italic")[#contact_email] \
  #text(size: 8pt)[#course_info]
]

#v(0.5em)
#line(length: 100%, stroke: 0.7pt + black)
#v(0.4em)

// ============================================================================
// ISI PROPOSAL DALAM LAYOUT 2 KOLOM GAYA IEEE
// ============================================================================
#show: rest => columns(2, gutter: 14pt, rest)

#block(width: 100%, inset: (y: 3pt))[
  #set par(first-line-indent: 0pt)
  #text(size: 9pt)[
    *Abstrak—*Segmentasi semantik tiga dimensi (3D) pada lingkungan _off-road_ menjadi persoalan sulit dalam penambangan data (_data mining_) spasial dan robotika otonom karena permukaan medan tidak terstruktur, batas antar-objek kabur, dan distribusi kelas sangat timpang. Model berbasis LiDAR tunggal kerap tertukar saat memisahkan kelas datar yang kemiripan geometrinya tinggi namun tampilan visualnya berbeda, seperti rumput (_grass_), lumpur (_mud_), genangan air (_puddle_), dan beton (_concrete_). Proposal ini merancang sistem klasifikasi _supervised_ per titik (_point-wise 3D semantic segmentation_) berbasis fusi multimodal yang memadukan _point cloud_ mentah LiDAR Velodyne 32-_channel_ (`.bin`) dengan fitur warna RGB kamera Basler pada dataset RELLIS-3D. Pemetaan 3D ke 2D dijalankan melalui komposisi kalibrasi terverifikasi $bold(T)_("os1" arrow.l "cam")^(-1) thin bold(T)_("os1" arrow.l "vel")$ disertai koreksi distorsi Brown-Conrady dan penjaga radius $r_n^2 < 1,0$ (kecocokan label piksel 71,78%). Dari 5.950 _frame_ berpasangan lengkap, dipilih 1.500 _frame_ terstratifikasi (900 latih, 225 validasi, 375 uji; _JS divergence_ $<= 0,0018$). Tahap _preprocessing_ (`E002_features`) menyaring jarak 1 hingga 50 m, memetakan 14 kelas aktif (`0..13`), membuang kelas `void` (32,25%), melakukan _voxel downsampling_ 0,08 m tanpa pemangkasan _cap_ (menghasilkan 17,78 juta titik latih, 4,78 juta validasi, dan 6,80 juta uji), menormalisasi pencahayaan RGB per _frame_ (`p2–p98`), serta mengekstrak 11 fitur LiDAR dan 4 fitur RGB/FOV dengan _masked z-score_ khusus `train`. Model _Residual Point-wise MLP_ (`PointMLPNet`) dirancang untuk membandingkan _baseline_ LiDAR-_only_ terhadap Multimodal LiDAR+RGB pada cakupan penuh 360° dan area _in-FOV_, lalu diekspor ke `.npz` (_pure-NumPy_) untuk visualisasi Streamlit lokal.

    #v(0.3em)
    *Kata Kunci—*_Data Mining_, Fusi Multimodal, LiDAR Velodyne, RELLIS-3D, Segmentasi Semantik 3D, _Supervised Learning_.
  ]
]

= Pendahuluan

Pemahaman adegan semantik 3D merupakan komponen inti sistem navigasi otonom, terutama pada medan _off-road_ seperti hutan, padang rumput, jalur berlumpur, dan area berbatu. Berbeda dengan jalan raya perkotaan yang memiliki struktur geometris jelas (marka jalan, trotoar, dan dinding tegak lurus), lingkungan _off-road_ dipenuhi objek tidak terstruktur (_unstructured_) dengan variasi topografi tinggi serta ketidakseimbangan kelas yang tajam @jiang2021rellis3d. Hasil audit EDA pada 5.950 _frame_ Velodyne RELLIS-3D menunjukkan tiga kelas dominan (_bush_ 42,55%, _grass_ 26,25%, dan _tree_ 19,24%) menyumbang 88,1% seluruh titik aktif, sedangkan kelas kritis seperti _pole_ dan _water_ muncul sangat jarang.

Sensor LiDAR menghasilkan representasi spasial 3D berupa _point cloud_ yang akurat terhadap jarak dan tahan terhadap perubahan pencahayaan. Namun pemakaian LiDAR tunggal memiliki keterbatasan: permukaan datar seperti _grass_, _mud_, _puddle_, dan _concrete_ memiliki profil geometri lokal serupa sehingga sulit dipisahkan hanya dari koordinat $(x, y, z)$ dan intensitas pantulan. Kamera RGB menyediakan warna dan tekstur visual yang memisahkan permukaan datar tersebut, tetapi tidak membawa informasi kedalaman 3D secara langsung @gu2024clft @wu2024joint.

Proyek ini mengusulkan pendekatan _multimodal data mining_ yang memproyeksikan fitur warna RGB kamera Basler ke titik 3D _point cloud_ LiDAR Velodyne 32-_channel_ menggunakan parameter kalibrasi resmi RELLIS-3D. Rancangan ini memenuhi kriteria proyek _Data Mining_ lanjutan karena mengolah data sensor mentah tidak terstruktur (`.bin` biner `float32` dan citra RGB mentah) sekaligus melakukan pemodelan _supervised_ per titik yang kontribusi multimodalnya diukur langsung terhadap _baseline_ LiDAR-_only_.

Rumusan masalah yang dijawab dalam proyek ini meliputi:
1. Bagaimana memetakan titik 3D LiDAR Velodyne ke piksel 2D kamera RGB Basler melalui komposisi kalibrasi ekstrinsik dan model distorsi lensa yang terverifikasi?
2. Bagaimana membersihkan data mentah serta mengatasi temuan ketidakseimbangan kelas ekstrem, pergeseran warna antar-sekuens, dan cakupan parsial bidang pandang kamera pada skala minimal 1.000 _frame_ berpasangan?
3. Seberapa besar peningkatan performa segmentasi semantik per titik (OA, _mIoU_, dan _F1-score_ per kelas) yang dihasilkan fusi warna RGB dibandingkan _baseline_ LiDAR-_only_, baik pada cakupan penuh 360° maupun area bidang pandang kamera (_in-FOV_)?

Luaran proyek terdiri atas _pipeline_ pemrosesan dan pelatihan yang dapat direproduksi di GitHub, bobot model terlatih LiDAR-_only_ dan Multimodal LiDAR+RGB, aplikasi visualisasi Streamlit ringan di mesin lokal, serta laporan akhir lima tahap _Data Mining_.

= Tinjauan Pustaka

Kajian segmentasi semantik 3D berbasis LiDAR dan fusi kamera dalam lima tahun terakhir (2022 hingga 2026) berkembang pada dua jalur utama, yaitu arsitektur fusi multimodal pada domain perkotaan dan pemodelan persepsi medan _off-road_. Sebagai fondasi dataset, Jiang dkk. @jiang2021rellis3d menerbitkan RELLIS-3D yang direkam menggunakan robot Clearpath Warthog dengan sensor LiDAR Ouster 64-_channel_, LiDAR Velodyne 32-_channel_, dan kamera RGB Basler. Evaluasi awal mereka menunjukkan bahwa model LiDAR-_only_ perkotaan seperti SalsaNext (43,07% _mIoU_; 40,20% pada revisi _benchmark_) dan KPConv (19,97% _mIoU_) merosot tajam pada kelas minoritas seperti _mud_, _puddle_, _rubble_, _log_, dan _water_.

Pada domain perkotaan, beberapa jurnal internasional membuktikan keunggulan fusi LiDAR dan kamera. Chang dkk. @chang2023multiphase merancang jaringan fusi multifase dengan _weakly supervised loss_, modul _Attention-based Feature Fusion_ (AFF), serta _self-confidence late fusion_ di tingkat piksel pada SemanticKITTI dan nuScenes. Gu dkk. @gu2024clft mengembangkan _Camera-LiDAR Fusion Transformer_ (CLFT) berbasis _Vision Transformer_ dan _decoder_ DPT pada Waymo Open Dataset yang mencapai 91,26% IoU kelas _Vehicle_ dan 65,46% IoU kelas _Human_ (meningkat hingga 10% pada kelas minoritas dibanding unimodal). Sun dkk. @sun2024u2mkd menangani titik LiDAR yang berada di luar bidang pandang kamera melalui fusi dua arah dan _Uni-to-Multi Modal Knowledge Distillation_ (U2MKD), menaikkan _mIoU_ sebesar +8,3 poin dibanding LiDAR-_only_ pada nuScenes. Pada jurnal _Information Fusion_, Wu dkk. @wu2024joint mengusulkan pembelajaran representasi bersama 3D dan 2D guna menekan hilangnya informasi saat proyeksi lintas-modal pada SemanticKITTI dan nuScenes.

Pada domain _off-road_, Guan dkk. @guan2022ganav mengusulkan GA-Nav dengan _group-wise attention_ pada RELLIS-3D dan meraih 74,44% _mIoU_ serta 91,69% _aAcc_, namun hanya memproses citra 2D RGB dan menggabungkan label menjadi enam grup navigasi kasar. Feng dkk. @feng2024mfsnnet memperkenalkan MF-SN Net yang menggabungkan titik 3D, proyeksi _range view_, citra RGB, dan _surface normal_ untuk pembobotan ulang fitur citra pada adegan tak terstruktur. Terbaru, Santo dkk. @santo2026tenext merancang arsitektur 3D _sparse CNN_ (TE-NeXt) pada RELLIS-3D (Ouster OS1-64) yang mencapai 82,0% _F1-score_ dan 77,0% _mIoU_, tetapi bersifat LiDAR-_only_ dan menyederhanakan tugas menjadi klasifikasi _traversability_ biner. Ringkasan perbandingan tujuh jurnal internasional (IEEE dan ScienceDirect, 2022 hingga 2026) beserta paper dataset RELLIS-3D disajikan pada @tab_literatur.

#figure(
  placement: top,
  scope: "parent",
  table(
    columns: (1.05fr, 0.45fr, 1.1fr, 1.35fr, 1.2fr, 1.55fr),
    align: (left, center, left, left, left, left),
    [*Peneliti*], [*Thn*], [*Jurnal / Sumber*], [*Metode & Modalitas*], [*Dataset & Hasil*], [*Keterbatasan / Celah*],
    [Jiang dkk. @jiang2021rellis3d], [2021], [IEEE ICRA _(Prosiding)_], [Benchmark SalsaNext & KPConv (unimodal)], [RELLIS-3D: 43,07% & 19,97% _mIoU_ LiDAR], [Tanpa fusi LiDAR+RGB; kolaps pada kelas minoritas _off-road_],
    [Guan dkk. @guan2022ganav], [2022], [IEEE RA-L], [GA-Nav: _multi-scale_ + _group-wise attention_ (RGB-_only_)], [RELLIS-3D, RUGD: 74,44% _mIoU_, 91,69% _aAcc_], [Hanya 2D RGB tanpa LiDAR 3D; kelas disederhanakan jadi 6 grup kasar],
    [Chang dkk. @chang2023multiphase], [2023], [IEEE TCSVT], [Multi-phase fusion + AFF + _self-confidence_ (LiDAR+RGB)], [SemanticKITTI, nuScenes: kompetitif SOTA], [Fokus domain urban; arsitektur dual-cabang berat, belum uji _off-road_],
    [Feng dkk. @feng2024mfsnnet], [2024], [IEEE Sensors J.], [MF-SN Net: Point + RV + RGB + _Surface Normal_], [Adegan tak terstruktur#super[†] (ungguli unimodal)], [Arsitektur multi-cabang kompleks (Point + RV + RGB + SN)#super[†]],
    [Gu dkk. @gu2024clft], [2024], [IEEE T-IV], [CLFT: _Vision Transformer_ + _decoder_ DPT (LiDAR+RGB)], [Waymo: 91,26% IoU _Vehicle_, 65,46% _Human_], [Domain urban (2 kelas); GPU A100 80 GB & hanya 2D _in-FOV_],
    [Sun dkk. @sun2024u2mkd], [2024], [IEEE TPAMI], [U2MKD: _bidirectional fusion_ + distilasi lintas-modal], [nuScenes (+8,3 _mIoU_), Waymo, SemanticKITTI], [Evaluasi terbatas pada urban; skema _teacher-student_ berat],
    [Wu dkk. @wu2024joint], [2024], [Info. Fusion _(ScienceDirect)_], [Representasi bersama 3D-2D & pembelajaran kontrastif], [SemanticKITTI, nuScenes: ungguli unimodal], [Fokus adegan urban; belum uji kelas datar _off-road_],
    [Santo dkk. @santo2026tenext], [2026], [Eng. Appl. AI _(ScienceDirect)_], [TE-NeXt: 3D _Sparse CNN_ (LiDAR-_only_)], [RELLIS-3D: 82,0% F1, 77,0% _mIoU_, 88,3% OA], [Tanpa kamera RGB; label disederhanakan menjadi _traversability_ biner],
    [*Usulan ini*], [*2026*], [*FP Data Mining*], [Fusi kalibrasi Velodyne 32-_ch_ + RGB Basler + _PointMLPNet_], [RELLIS-3D (1.500 _frame_, 14 kelas, 360° & _in-FOV_)], [Fokus _off-road_ 14 kelas, sensor 32-_ch_ ringan, & isolasi _in-FOV_],
  ),
  caption: [Perbandingan tujuh jurnal internasional IEEE dan ScienceDirect (2022–2026) serta referensi dataset RELLIS-3D terhadap metode usulan (#super[†]abstrak terbuka IEEE Sensors J. tidak merinci angka _mIoU_ & sensor spesifik).],
) <tab_literatur>

== Analisis Kesenjangan Penelitian (_Research Gap_)

Sintesis literatur pada @tab_literatur memunculkan tiga kesenjangan penelitian yang menjadi landasan proyek ini. Pertama, pada aspek domain dan kerincian kelas, penelitian fusi LiDAR dan kamera pada jurnal Q1 @chang2023multiphase @gu2024clft @sun2024u2mkd @wu2024joint hampir seluruhnya diuji pada lingkungan urban dengan struktur teratur. Sementara itu, studi terbaru pada RELLIS-3D masih dominan unimodal atau menyederhanakan label, seperti GA-Nav yang memakai RGB saja dengan enam grup kasar @guan2022ganav serta TE-NeXt yang memakai LiDAR saja untuk klasifikasi _traversability_ biner @santo2026tenext. Pemisahan 14 kelas semantik halus pada medan _off-road_ secara multimodal masih terbuka untuk dieksplorasi.

Kedua, pada aspek efisiensi model dan kerapatan sensor, arsitektur fusi mutakhir berbobot besar seperti CLFT (_Transformer_, dilatih pada GPU A100 80 GB) @gu2024clft, U2MKD (distilasi dua arah) @sun2024u2mkd, dan MF-SN Net (fusi multiskala dengan normal permukaan) @feng2024mfsnnet menuntut sumber daya komputasi tinggi. Sementara itu, _benchmark_ dan studi LiDAR pada RELLIS-3D @jiang2021rellis3d @santo2026tenext memakai Ouster OS1-64. Pemanfaatan LiDAR Velodyne VLP-32C (32-_channel_, dua kali lebih jarang) yang dipadukan secara geometris dengan kamera Basler pada arsitektur ringan agar dapat dijalankan di mesin lokal masih jarang dikaji.

Ketiga, pada aspek ketimpangan bidang pandang (_partial field-of-view_), Sun dkk. @sun2024u2mkd menyoroti bahwa perbedaan cakupan LiDAR 360° dan kamera tunggal menyebabkan sebagian besar titik 3D tidak memiliki padanan piksel RGB. Evaluasi terkontrol yang memisahkan metrik cakupan penuh 360° dan khusus area _in-FOV_ diperlukan untuk mengukur secara adil seberapa besar kontribusi warna RGB pada kelas datar _off-road_ seperti _grass_, _mud_, _puddle_, dan _concrete_.

= Dataset dan Evaluasi Skala Data

== Karakteristik Dataset RELLIS-3D

Dataset yang digunakan adalah RELLIS-3D (lisensi CC BY-NC-SA 3.0) yang mencakup lima sekuens lintasan _off-road_ (`00000` sampai `00004`) @jiang2021rellis3d. Data _point cloud_ berasal dari sensor LiDAR Velodyne VLP-32C berformat file biner mentah `.bin` dengan empat nilai `float32` per titik, yaitu $(x, y, z, "intensity")$, berukuran 16 _byte_ per titik dengan rentang 20.163 hingga 43.387 titik per _scan_ (rata-rata 36.402 titik). Anotasi semantik tersimpan dalam file `.label` berformat SemanticKITTI (`uint32`), dengan 16 bit terbawah (`label & 0xFFFF`) menyimpan ID kelas semantik dan 16 bit teratas (`label >> 16`) menyimpan ID _instance_. Mengacu pada `rellis.yaml`, 20 label mentah dipetakan menjadi kelas `void` (diabaikan) dan 14 kelas aktif LiDAR: _grass_, _tree_, _pole_, _water_, _vehicle_, _log_, _person_, _fence_, _bush_, _concrete_, _barrier_, _puddle_, _mud_, dan _rubble_.

Modalitas kedua berupa citra RGB kamera Basler beresolusi $1920 times 1200$ piksel pada direktori `pylon_camera_node/`. Hasil audit kelengkapan (`E000_data`) terhadap berkas _split_ resmi `image_split/` (5.957 terdaftar) menemukan tujuh _frame_ akhir sekuens `00001` dan `00002` tanpa berkas `.bin`, sehingga tersedia *5.950 _frame_ berpasangan lengkap* (3.302 _train_, 980 _val_, dan 1.668 _test_). Integrasi lintas-sensor memakai `camera_info.txt`, `transforms.yaml`, dan `vel2os1.yaml` per sekuens, sementara anotasi piksel citra (`image_label_id.zip`) digunakan khusus pada tahap EDA untuk memverifikasi kalibrasi dan mengaudit _noise_ label.

== Evaluasi Skala Data, Reduksi, dan Strategi Komputasi

Arsip terkompresi Velodyne `.bin` (5,58 GB), anotasi `.label` (143,6 MB), dan citra Basler (10,8 GB) mencapai sekitar 16,6 GB. Untuk menghemat ruang penyimpanan dan mempercepat I/O, seluruh arsip dibaca langsung dari berkas `.zip` tanpa diekstrak ke disk (`src/rellis.py`), sementara cache fitur terproses (`.npz`) disimpan terpisah dari repositori GitHub.

Agar pelatihan efisien sekaligus memenuhi batas minimal 1.000 data citra, diterapkan _stratified frame sampling_ terpisah pada masing-masing _split_ resmi tanpa mencampur data antar-_split_ (`selected_frames.txt`): *1.500 _frame_ berpasangan* (900 _train_, 225 _val_, dan 375 _test_). Sebanyak 40% kuota tiap _split_ diprioritaskan bagi _frame_ yang memuat kelas langka, sedangkan 60% sisanya dipilih proporsional per sekuens. Uji representativitas pada EDA memastikan subset 1.500 _frame_ sangat mendekati populasi penuh 5.950 _frame_ (_Jensen-Shannon divergence_ kelas $<= 0,0018$ dan statistik KS fitur $<= 0,0545$).

= Metodologi Penelitian

Alur penelitian mengikuti lima tahap _Data Mining_ yang diringkas pada @fig_pipeline.

#figure(
  block(
    width: 100%,
    inset: 6pt,
    stroke: 0.7pt + black,
    radius: 2pt,
    fill: white,
  )[
    #set text(size: 8pt, fill: black)
    #set align(center)
    #let boxstep(title, desc) = block(
      width: 100%,
      inset: (x: 5pt, y: 3.5pt),
      stroke: 0.55pt + black,
      fill: white,
      radius: 1.5pt,
    )[*#title* \ #text(size: 7.3pt)[#desc]]

    #boxstep("1. Akuisisi & Stratified Split (E000_data)", "5.950 frame valid -> 1.500 frame (900/225/375), JS <= 0,0018")
    $arrow.b$
    #boxstep("2. Exploratory Data Analysis (E001_eda)", "Audit 216,6 juta titik, kalibrasi 71,78%, MI & KS color shift")
    $arrow.b$
    #boxstep("3. Preprocessing & Fusi 3D -> 2D (E002_features)", "Range 1–50 m, voxel 0,08 m (tanpa cap), p2–p98 RGB, masked z-score")
    $arrow.b$
    #boxstep("4. Supervised Training (Ablasi)", "Baseline LiDAR-only (11 fitur) vs Multimodal LiDAR+RGB (15 fitur)")
    $arrow.b$
    #boxstep("5. Evaluasi, Analisis & Deploy Lokal", "OA, mIoU, Macro-F1 (360° & In-FOV), ekspor .npz -> Streamlit")
  ],
  caption: [Diagram alur _pipeline_ segmentasi semantik multimodal RELLIS-3D dari data mentah hingga aplikasi lokal.],
) <fig_pipeline>

== Tahap 1: Hasil Exploratory Data Analysis (`E001_eda`)

Audit penuh (`notebook/01_eda`) terhadap 5.950 _frame_ (216.592.270 titik mentah) menemukan data bersih secara format (0 titik `NaN`/`Inf`, 0 jarak nol, 0 ID tak dikenal, dan 488 titik duplikat atau 0,0002%), namun menyimpan lima karakteristik kritis. Pertama, kelas `void` mengambil 32,25% titik dan tiga kelas aktif teratas (_bush_ 42,55%, _grass_ 26,25%, _tree_ 19,24%) mendominasi 88,1% titik aktif, dengan rasio _bush_ sekitar 13.000 kali _pole_ (4.801 titik mentah). Kedua, pengujian delapan kombinasi arah kalibrasi memastikan $bold(T)_("os1" arrow.l "cam")^(-1) thin bold(T)_("os1" arrow.l "vel")$ bersama distorsi Brown-Conrady memberikan kecocokan label piksel tertinggi sebesar 71,78%, dengan median cakupan FOV kamera 15,3% titik/_frame_. Ketiga, kecocokan label titik terhadap piksel mengungkap dugaan artefak transfer pada _person_ (hanya 4,21% cocok piksel meski muncul di 99,7% _frame_) serta tumpang tindih _mud_ (52%) dan _puddle_ (39%) ke _grass_. Keempat, fitur konteks lokal `z_std_local` memiliki _Mutual Information_ tertinggi (0,630 nats), sedangkan warna RGB mengalami pergeseran pencahayaan kuat antar-sekuens (KS `train` vs `val` 0,37 hingga 0,38 karena sekuens `00001` tidak ada di `train`). Kelima, _split_ `val` resmi tidak memuat empat kelas (_water_, _pole_, _vehicle_, _fence_), sementara jarak temporal median _test_ ke _train_ adalah 837 _frame_ (kebocoran rendah).

== Tahap 2: Preprocessing dan Proyeksi Multimodal (`E002_features`)

Berdasarkan temuan EDA, modul `src/features.py` telah dieksekusi pada 1.500 _frame_ (selesai dalam 93,2 detik) melalui tujuh langkah berurutan:
1. Memasang penjagaan nilai `NaN`/`Inf` dan menyaring jarak radial $1,0 " m" <= r <= 50,0 " m"$ untuk menghapus pantulan bodi robot dan titik jauh yang jarang.
2. Memetakan 20 ID mentah ke 14 kelas aktif `0..13` (`y = learn_id - 1`) dan mengeluarkan titik `void`.
3. Menerapkan _voxel downsampling_ $0,08$ m (terbukti aman di EDA dengan _mixed voxel_ $<= 3\%$) *tanpa pemangkasan _cap_ 8.000 titik* agar kelas langka dan titik _in-FOV_ tidak terbuang. Hasil akhirnya adalah 17.776.296 titik `train` (15,51% _in-FOV_), 4.782.504 titik `val` (14,30% _in-FOV_), dan 6.800.445 titik `test` (15,93% _in-FOV_).
4. Memproyeksikan titik homogen Velodyne $bold(p)_v = [x, y, z, 1]^top$ ke koordinat kamera Basler melalui komposisi ekstrinsik terverifikasi:
   $ bold(p)_c = bold(T)_("os1" arrow.l "cam")^(-1) thin bold(T)_("os1" arrow.l "vel") thin bold(p)_v $ <eq_extrinsic>
   Untuk titik di depan kamera ($z_c > 0,1$ m) dengan penjaga lipat-balik $r_n^2 = x_n^2 + y_n^2 < 1,0$, koordinat ternormalisasi $x_n = x_c / z_c$ dan $y_n = y_c / z_c$ dikoreksi memakai model Brown-Conrady dengan $alpha = 1 + k_1 r_n^2 + k_2 r_n^4 + k_3 r_n^6$:
   $ x_d = alpha x_n + 2 p_1 x_n y_n + p_2 (r_n^2 + 2 x_n^2) $ <eq_distx>
   $ y_d = alpha y_n + p_1 (r_n^2 + 2 y_n^2) + 2 p_2 x_n y_n $ <eq_disty>
   menggunakan koefisien Basler $k_1 = -0,134313$, $k_2 = -0,025905$, $p_1 = 0,002181$, $p_2 = 0,00084$, dan $k_3 = 0$, lalu diproyeksikan ke piksel $(u, v)$ lewat matriks intrinsik $bold(K)$:
   $ u = f_x x_d + c_x, quad v = f_y y_d + c_y $ <eq_proj>
5. Menormalisasi pencahayaan tiap citra RGB memakai _percentile stretch_ 2%–98% per kanal (`p2–p98`) guna meredam _color shift_ antar-sekuens sebelum menarik warna piksel pada titik $0 <= u < W, 0 <= v < H$ (`in_fov = 1`).
6. Mengekstrak 15 fitur per titik sebagaimana dirinci pada @tab_fitur, termasuk tiga fitur konteks geometri lokal grid XY $0,5$ m yang dihitung penuh pada titik _voxel_.
7. Menerapkan standarisasi _z-score_ bebas kebocoran (`scaler.npz`): parameter 11 fitur LiDAR di-_fit_ pada seluruh titik `train`, sedangkan parameter 3 kanal RGB di-_fit_ *hanya pada titik `train` dengan `in_fov == 1`*, lalu titik luar FOV (`in_fov == 0`) diset menjadi `0.0` *setelah* standarisasi. Seluruh berkas fitur telah lulus uji 0 `NaN`/`Inf`, label `0..13`, dan _mask_ luar FOV.

#figure(
  image("local_calibration_check.png", width: 88%),
  caption: [Verifikasi kalibrasi 3D$->$2D Velodyne $->$ Ouster $->$ Basler pada _frame_ contoh `00000_000104` (diwarnai berdasarkan kedalaman).],
) <fig_calib>

#figure(
  table(
    columns: (0.9fr, 1.5fr, 1.8fr),
    align: (left, left, left),
    [*Kelompok*], [*Nama Fitur*], [*Keterangan & Peran*],
    [Geometri 3D (7)], [`x, y, z, range`, `sin_az, cos_az`, `elevation`], [Posisi spasial, jarak radial, sudut azimut siklis, sudut elevasi],
    [Reflektansi (1)], [`intensity`], [Kekuatan pantulan sinar LiDAR pada material permukaan],
    [Konteks Lokal (3)], [`z_rel_local`, `z_std_local`, `log_density_local`], [Tinggi relatif, simpangan baku ketinggian, dan log-kerapatan titik per sel XY 0,5 m],
    [Multimodal RGB (4)], [`r_norm, g_norm`, `b_norm, in_fov`], [Warna piksel Basler hasil normalisasi `p2–p98` & _masked z-score_ + penanda FOV],
  ),
  caption: [Daftar 15 fitur per titik: 11 fitur untuk _baseline_ LiDAR-_only_ dan seluruh 15 fitur untuk model Multimodal LiDAR+RGB.],
) <tab_fitur>

== Tahap 3: Arsitektur Supervised Learning

Klasifikasi _supervised_ per titik dibangun memakai arsitektur _Residual Point-wise MLP_ (`PointMLPNet`) di PyTorch. Lapisan masukan diproyeksikan ke dimensi tersembunyi $d = 128$, dilanjutkan `BatchNorm1d`, aktivasi `GELU`, tiga blok residual (`Linear(128,128) -> BN -> GELU -> Dropout(0.15) -> Linear(128,128) -> BN + skip connection -> GELU`), dan lapisan klasifikasi akhir `Linear(128, 14)`. Arsitektur ini dipilih karena cepat dilatih pada jutaan titik sekaligus ringan untuk inferensi lokal.

Ketidakseimbangan kelas ekstrem pada RELLIS-3D ditangani melalui fungsi rugi _Class-Weighted Cross-Entropy_ dengan bobot invers logaritmik standar ENet/SalsaNext yang dihitung hanya dari frekuensi kelas latih $f_c$:
$ w_c = 1 / (ln(1,02 + f_c)) $ <eq_weight>
Pelatihan menggunakan pengoptimal `AdamW` ($"lr" = 10^(-3)$, `weight_decay` $= 10^(-4)$) dengan penjadwal _Cosine Annealing_ selama 30 _epoch_, menyimpan _checkpoint_ dengan _validation mIoU_ tertinggi pada 10 kelas yang tersedia di `val`. Eksperimen ablasi membandingkan Model A (_Baseline_ LiDAR-_only_, 11 fitur) terhadap Model B (Multimodal LiDAR+RGB, 15 fitur) dengan konfigurasi identik. Bobot model diekspor ke `.npz` agar kelas `NumpyPointMLP` pada aplikasi Streamlit lokal menjalankan inferensi ekuivalen (`max_abs_diff < 1e-5`) tanpa PyTorch.

= Rencana Evaluasi dan Analisis Hasil

Pengujian akhir dijalankan pada _split_ `test` resmi (375 _frame_, 6,80 juta titik) yang dipisahkan penuh dari pelatihan dan normalisasi. Metrik evaluasi mencakup _Overall Accuracy_ (OA), _Precision_, _Recall_, _F1-score_, dan _IoU_ per kelas, serta _Macro F1_, _Weighted F1_, _mean IoU_ (_mIoU_), dan _normalized confusion matrix_. Seluruh metrik dilaporkan pada dua cakupan terpisah, yaitu seluruh titik 360° dan khusus titik dalam FOV kamera (`in_fov == 1`), serta disertai skenario evaluasi 14 kelas penuh maupun 13 kelas tanpa artefak `person` (kecocokan piksel 4,21%).

Analisis pasca-pelatihan difokuskan pada tiga aspek: membandingkan selisih $Delta "mIoU"$ dan $Delta "F1"$ per kelas antara Model A dan Model B pada permukaan datar (_grass_, _mud_, _puddle_, _concrete_), membedah penyebab kegagalan pada kelas sangat langka (_water_ hanya 4 titik di _test_, _pole_, _log_, _rubble_), serta inspeksi kualitatif lewat _overlay_ prediksi di atas citra Basler pada aplikasi Streamlit.

= Rencana Kerja dan Deliverables

Tahapan pengerjaan proyek dan status terkini setiap luaran dirangkum pada @tab_jadwal.

#figure(
  table(
    columns: (0.45fr, 2.05fr, 1.5fr),
    align: (center, left, left),
    [*Tahap*], [*Aktivitas Utama*], [*Status / Luaran*],
    [1], [Akuisisi data (`E000_data`) dan EDA penuh 5.950 _frame_ (`E001_eda`)], [Selesai (19 grafik & audit penuh)],
    [2], [Preprocessing & ekstraksi 15 fitur 1.500 _frame_ (`E002_features`)], [Selesai (`93,2` dtk, `.npz` terverifikasi)],
    [3], [Pelatihan _Baseline_ LiDAR-_only_ vs Multimodal LiDAR+RGB], [Siap dijalankan (`E003`)],
    [4], [Evaluasi metrik (360° & _in-FOV_, 14 & 13 kelas), dan analisis error], [Menunggu hasil pelatihan],
    [5], [Finalisasi aplikasi Streamlit lokal, laporan akhir, dan GitHub], [Menunggu bobot `.npz` terlatih],
  ),
  caption: [Rencana kerja bertahap dan status aktual komponen proyek.],
) <tab_jadwal>

Rancangan ini memenuhi seluruh ketentuan Final Project, mulai dari pengolahan data mentah multimodal minimal 1.000 _frame_, landasan tujuh jurnal internasional IEEE dan ScienceDirect (2022 hingga 2026) beserta paper dataset RELLIS-3D, eksperimen terkontrol lima tahap _Data Mining_, hingga _deployment_ visualisasi lokal berbasis Streamlit.

#show bibliography: set text(size: 8.0pt)
#show bibliography: set par(leading: 0.44em, spacing: 0.32em)
#bibliography("references.bib", style: "ieee", title: "Daftar Pustaka")

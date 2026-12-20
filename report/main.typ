#import "template.typ": *
#import "diagrams.typ" as dia
#import "arsitektur.typ" as ars
#let D = json("data/numbers.json")
#let M = D.main
#let S = ("S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7")
#let fig(n, w: 100%) = image("figures/" + n + ".pdf", width: w)
#let best(c, b) = if c { strong(b) } else { b }

#show: paper.with(
  title: [Konteks spasial dan fusi kamera pada segmentasi semantik _point cloud_ LiDAR di lingkungan _off-road_: studi delapan skenario pada RELLIS-3D],
  short: [Segmentasi semantik LiDAR _off-road_],
  short-authors: [B.R. Gunawan dkk.],
  authors: (
    (name: "Benedictus Ryu Gunawan", mark: "1"), (name: "Firdaus Mangkona", mark: "2"), (name: "Hilal Tsabitul Azmi Arba’i", mark: "3"),
    (name: "Rasya Arya Ramadhan", mark: "4"), (name: "Muhammad Irzam Hafis Fabiansyah", mark: "5")),
  affil: [Departemen Teknik Informatika, Institut Teknologi Sepuluh Nopember, Surabaya, Indonesia \ NRP: #super[1]5054251001, #super[2]5054251003, #super[3]5054251008, #super[4]5054251019, #super[5]5054251024],
  info: [
    _Mata kuliah:_ \ Data Mining, Kelompok 10
    #v(4pt)
    _Kata kunci:_ \ Segmentasi semantik \ _Point cloud_ LiDAR \ Fusi multimodal \ Navigasi _off-road_ \ RELLIS-3D \ Ketidakseimbangan kelas \ Kualitas label
  ],
  abstract: [
    Robot _off-road_ perlu mengenali jenis permukaan dan rintangan di sekitarnya. LiDAR memberi geometri yang akurat, tetapi lumpur, genangan, dan rumput sama-sama datar sehingga sulit dibedakan dari bentuknya saja. Penelitian ini menguji seberapa besar peran konteks spasial dan fusi kamera pada segmentasi semantik per titik dengan 14 kelas. Delapan skenario, dari XGBoost sampai fusi bergerbang LiDAR dan kamera, dilatih pada 1.500 _frame_ RELLIS-3D dengan data, _split_, dan protokol evaluasi yang sama, masing-masing dengan tiga _seed_. Model terbaik pada metrik utama adalah Point U-Net yang hanya memakai LiDAR, dengan mIoU uji 0,366 ± 0,007, dua kali lipat model per titik (0,181 ± 0,002). Fusi bergerbang unggul pada data validasi (0,485), tetapi turun ke 0,328 ± 0,010 pada data uji. Penguraian per kelas menunjukkan bahwa penurunan ini berasal dari empat kelas langka yang hanya mencakup 0,15% titik uji. Pada kelas dengan sedikitnya 5.000 titik uji, urutannya berbalik: fusi unggul 0,015 pada 360° dan 0,035 di dalam bidang pandang kamera, dan pola ini berulang pada pelatihan replikasi. Label LiDAR dan label kamera sepakat pada 80,6% titik, tetapi hanya 34% untuk lumpur. Simpulannya, konteks spasial adalah sumber kenaikan terbesar, fusi kamera membantu permukaan yang cukup sering muncul tetapi merusak kelas langka, dan kualitas label kemungkinan ikut membatasi semua model.
  ],
)

= Pendahuluan <pendahuluan>

Kendaraan otonom di jalan raya dapat mengandalkan marka, trotoar, dan permukaan yang seragam. Robot lapangan tidak memiliki kemudahan itu. Di lingkungan _off-road_, batas antara jalur yang aman dan yang berbahaya sering kali hanya berupa perubahan dari rumput ke lumpur atau dari tanah ke genangan. Robot karena itu memerlukan pemahaman semantik yang rapat: setiap titik di sekitarnya harus diberi kelas, bukan hanya objek yang menonjol.

LiDAR adalah sensor yang wajar untuk tugas ini karena mengukur jarak secara langsung ke segala arah dan tidak bergantung pada cahaya sekitar. Kelemahannya adalah informasi yang dibawanya hampir seluruhnya geometris. Rumput pendek, lumpur, dan genangan memiliki bentuk yang mirip, yaitu bidang datar di dekat tanah. Kamera membawa warna dan tekstur yang dapat membedakan ketiganya, tetapi hanya melihat sebagian adegan dan peka terhadap pencahayaan. Menggabungkan kedua sensor terdengar seperti solusi yang jelas, dan banyak penelitian di lingkungan perkotaan melaporkan kenaikan dari fusi semacam ini @cui2022fusionreview.

Bukti untuk lingkungan _off-road_ lebih tipis, dan ada tiga celah yang mendorong penelitian ini. Pertama, perbandingan antara model LiDAR dan model fusi dapat mengubah beberapa hal sekaligus, misalnya arsitektur, data, dan jadwal pelatihan, sehingga nilai tambah kamera sulit dipisahkan. Kedua, satu angka mIoU tanpa sebaran antar-_seed_ dan tanpa uji berpasangan mudah menyesatkan, karena pada data dengan kelas yang sangat timpang satu kelas kecil dapat menggeser angka tersebut. Ketiga, kualitas label perlu diperiksa, karena pada RELLIS-3D label Velodyne merupakan hasil transfer dari sensor lain.

Penelitian ini menjawab empat pertanyaan:

+ Seberapa jauh fitur buatan tangan per titik dapat membawa performa segmentasi?
+ Seberapa besar kenaikan dari konteks spasial yang dipelajari model?
+ Apakah kamera menambah informasi yang berguna, dan pada kelas apa?
+ Apa yang membatasi performa: model, label, atau cara mengukurnya?

Kontribusi penelitian ini adalah sebagai berikut.

- Lingkungan eksperimen terkendali yang membandingkan delapan skenario pada titik, _split_, _seed_, dan protokol evaluasi yang sama.
- Penguraian selisih mIoU per kelas yang menunjukkan bahwa kesimpulan tentang fusi kamera bergantung pada bobot yang diberikan kepada kelas langka. Temuan ini diperiksa ulang pada satu pelatihan replikasi penuh.
- Pengukuran kesepakatan antara label LiDAR dan label kamera pada 1,07 juta titik uji, beserta kaitannya dengan galat model.
- Kode, artefak, dan aplikasi interaktif yang memungkinkan hasil diperiksa per _frame_.

@tinjauan meninjau penelitian terkait. @metode menjelaskan data, model, dan protokol. @hasil menyajikan hasil, @pembahasan membahas maknanya, dan @kesimpulan menutup laporan.

= Tinjauan pustaka <tinjauan>

== Segmentasi semantik point cloud

Metode segmentasi _point cloud_ dapat dikelompokkan menurut representasi masukannya @guo2021survey. Metode berbasis titik bekerja langsung pada koordinat. PointNet memproses setiap titik dengan MLP bersama lalu meringkas seluruh awan titik dengan _max-pooling_ @qi2017pointnet, dan PointNet++ menambahkan agregasi bertingkat pada lingkungan lokal @qi2017pointnetpp. RandLA-Net membuat pendekatan ini layak untuk awan titik besar melalui _random sampling_ dan agregasi lokal @hu2020randla, sedangkan KPConv mendefinisikan konvolusi dengan titik kernel di ruang kontinu @thomas2019kpconv. Metode berbasis _voxel_ memakai konvolusi renggang, misalnya MinkowskiNet @choy2019minkowski, dan Point Transformer V3 menggantikan pencarian tetangga dengan urutan terserialisasi @wu2024ptv3.

Kelompok ketiga memproyeksikan _scan_ ke citra jarak (_range image_) sehingga konvolusi 2D biasa dapat dipakai. RangeNet++ memelopori jalur ini untuk inferensi cepat @milioto2019rangenet, dan SalsaNext memperbaikinya dengan blok konteks residual dan _pixel-shuffle_ @cortinhal2020salsanext. Sebagian besar metode tersebut dikembangkan pada data jalan raya seperti SemanticKITTI @behley2019semantickitti.

== Fusi LiDAR dan kamera

Fusi dapat dilakukan di beberapa tingkat. Pada fusi awal, nilai kamera ditempelkan ke titik sebelum masuk ke model. PointPainting menempelkan skor segmentasi citra, bukan warna mentah @vora2020pointpainting. Pada fusi tingkat fitur, setiap sensor memiliki _encoder_ sendiri. PMF menggabungkan kedua aliran dalam proyeksi kamera @zhuang2021pmf, dan CLFT memakai _transformer_ untuk menggabungkan token kamera dan LiDAR @gu2024clft. Wu dkk. mempelajari segmentasi bersama dari representasi kedua modalitas @wu2024joint, dan Chang dkk. menggabungkannya dalam beberapa fase dengan supervisi lemah @chang2023multiphase.

Jalur lain memakai kamera hanya sebagai guru. 2DPASS mendistilasi pengetahuan citra ke jaringan LiDAR sehingga kamera tidak diperlukan saat inferensi @yan2022twodpass, dan U2MKD memakai distilasi dari model satu modalitas ke model multimodal @sun2024u2mkd. Skenario S6 dalam penelitian ini mengambil gagasan dari jalur tersebut.

== Persepsi di lingkungan off-road

RELLIS-3D menyediakan citra dan _scan_ LiDAR beranotasi dari lingkungan _off-road_ dan menunjukkan bahwa model yang kuat di jalan raya turun jauh di sini: SalsaNext mencapai mIoU 0,431 dan KPConv 0,200 menurut tabel hasil pada makalah tersebut @jiang2021rellis. GA-Nav menyederhanakan masalah dengan mengelompokkan medan menurut tingkat keterlaluan pada citra @guan2022ganav. Feng dkk. menambahkan normal permukaan pada jaringan fusi untuk adegan tidak terstruktur @feng2024mfsn. Santo dkk. memakai jaringan konvolusi renggang 3D untuk menilai keterlaluan medan dan merencanakan gerak @santo2026terrain.

@tab-pustaka membandingkan pendekatan yang paling dekat dengan penelitian ini. Perbedaan utamanya bukan pada arsitektur baru, melainkan pada cara pengukuran: skenario LiDAR saja, kamera saja, dan fusi diuji dalam satu lingkungan, dengan sebaran antar-_seed_, uji berpasangan, dan pemeriksaan label.

#figure(placement: top, 
  tbl(columns: (3.1cm, 2.5cm, 3.2cm, 1fr), align: left,
    ([Penelitian], [Sensor], [Tingkat fusi], [Kaitan dengan penelitian ini]),
    [SalsaNext @cortinhal2020salsanext], [LiDAR], [Tidak ada], [Arsitektur S7 dan pembanding terpublikasi],
    [PointPainting @vora2020pointpainting], [LiDAR, kamera], [Awal (skor citra)], [Gagasan fusi per titik pada S2],
    [PMF @zhuang2021pmf], [LiDAR, kamera], [Fitur, dua aliran], [Pemisahan _encoder_ pada S5],
    [CLFT @gu2024clft], [LiDAR, kamera], [Fitur, _transformer_], [Alternatif gerbang yang lebih berat],
    [2DPASS @yan2022twodpass], [LiDAR, kamera saat latih], [Distilasi], [Distilasi pada S6],
    [GA-Nav @guan2022ganav], [Kamera], [Tidak ada], [Pembanding tugas _off-road_ pada citra],
    [Feng dkk. @feng2024mfsn], [LiDAR, kamera], [Fitur, normal permukaan], [Fusi pada adegan tidak terstruktur],
    [*Penelitian ini*], [LiDAR, kamera], [Tanpa fusi, awal, dan fitur], [Perbandingan terkendali atas delapan skenario],
  ),
  caption: [Perbandingan penelitian terkait.],
) <tab-pustaka>

= Bahan dan metode <metode>

== Alur penelitian

@gbr-alur merangkum alur penelitian. Audit dan eksplorasi data dilakukan lebih dulu pada seluruh _frame_. Praproses hanya dijalankan satu kali dan hasilnya disimpan sebagai _cache_ yang dipakai semua skenario, sehingga perbedaan hasil tidak dapat berasal dari perbedaan masukan. Pada kedelapan skenario, _checkpoint_ dan pascaproses dipilih hanya dari data validasi.

Bagan tersebut terbagi menjadi tiga tahap. Dua baris teratas menyiapkan data, dua baris di tengah melatih dan membandingkan skenario, dan baris terakhir menyajikan hasil. Bentuk simbol mengikuti konvensi diagram alir: pil untuk awal dan akhir, jajar genjang untuk data, persegi untuk proses, belah ketupat untuk keputusan, dan silinder untuk penyimpanan. Simbol yang sama dipakai pada @gbr-praproses, @gbr-evaluasi, dan @gbr-web.

#figure(dia.alur, caption: [Alur penelitian dari data mentah sampai aplikasi.]) <gbr-alur>

== Dataset

RELLIS-3D direkam oleh robot darat di lima sekuens _off-road_ @jiang2021rellis. Penelitian ini memakai _scan_ Velodyne VLP-32C dan citra kamera Basler beresolusi 1920 × 1200. _Split_ resmi untuk citra berisi 5.957 _frame_, dan 5.950 di antaranya memiliki pasangan _scan_, label, dan citra yang lengkap. Audit atas 216,6 juta titik mentah tidak menemukan nilai kosong, ID kelas yang tidak dikenal, atau jumlah label yang tidak cocok dengan jumlah titik.

Dua puluh ID label mentah dipetakan ke kelas _void_ dan 14 kelas aktif. Titik _void_ (32,2% dari titik mentah) dibuang. Dari _frame_ lengkap dipilih 1.500 _frame_ secara terstratifikasi di dalam _split_ resmi. Sebesar 40% kuota diisi _frame_ yang memuat sedikitnya 20 titik dari suatu kelas langka, dan 60% sisanya dibagi proporsional menurut sekuens. @tab-data merangkum hasilnya.

#let ct = D.counts
#figure(
  tbl(columns: (1fr, auto, auto, auto), align: (left, right, right, right),
    ([Butir], [Latih], [Validasi], [Uji]),
    [Jumlah _frame_], [900], [225], [375],
    [_Frame_ per sekuens 00000 / 00001 / 00002 / 00003 / 00004], [184 / 0 / 224 / 251 / 241], [71 / 154 / 0 / 0 / 0], [49 / 146 / 180 / 0 / 0],
    [Jumlah titik setelah praproses], [#rb(ct.train.sum())], [#rb(ct.val.sum())], [#rb(ct.test.sum())],
    [Titik di dalam FOV kamera], [15,5%], [14,3%], [15,9%],
    [Jumlah kelas yang memiliki titik], [14], [10], [14],
  ),
  caption: [Subset RELLIS-3D yang dipakai. Sekuens 00001 tidak memiliki _frame_ latih, sehingga 146 _frame_ ujinya berasal dari sekuens yang tidak dipakai untuk melatih bobot. Sekuens itu tetap muncul di data validasi.],
) <tab-data>

Nama kelas mengikuti dataset, yaitu _grass_ (rumput), _tree_ (pohon), _pole_ (tiang), _water_ (air), _vehicle_ (kendaraan), _log_ (batang kayu), _person_ (orang), _fence_ (pagar), _bush_ (semak), _concrete_ (beton), _barrier_ (pembatas), _puddle_ (genangan), _mud_ (lumpur), dan _rubble_ (puing).

@gbr-dist memperlihatkan dua sifat data yang penting untuk membaca hasil. Pertama, kelasnya sangat timpang. Kelas _bush_ memiliki 3,1 juta titik uji, sedangkan _water_ hanya memiliki empat. Kedua, kelas _pole_, _water_, _vehicle_, dan _fence_ tidak memiliki titik validasi, sehingga pemilihan _checkpoint_ hanya memantau sepuluh kelas.

#figure(fig("dist_kelas"), caption: [Jumlah titik per kelas setelah praproses, diurutkan menurut data latih. Angka 0 menandai kelas tanpa titik validasi.]) <gbr-dist>

== Praproses dan rekayasa fitur

@gbr-praproses menunjukkan urutan praproses. Titik dibatasi pada jarak 1 sampai 50 m, lalu divoxelisasi 0,08 m dengan mempertahankan titik pertama di setiap _voxel_. Setelah itu jalur terbagi dua. Jalur LiDAR menghitung fitur geometri dan konteks lokal langsung dari koordinat titik. Jalur kamera memproyeksikan titik yang sama ke citra untuk mengambil warnanya. Kedua jalur bertemu kembali pada tahap standardisasi, lalu hasilnya disimpan di _cache_ bersama.

#figure(dia.praproses, caption: [Praproses dan pembentukan fitur. Abu-abu muda menandai jalur LiDAR dan abu-abu tua menandai jalur kamera.]) <gbr-praproses>

Keluaran praproses adalah 15 fitur untuk setiap titik, yang dirinci pada @tab-fitur. Sebelas fitur berasal dari LiDAR dan empat dari kamera. Pemisahan ini penting karena skenario LiDAR hanya boleh melihat sebelas fitur pertama.

#figure(
  tbl(columns: (2.9cm, 4.8cm, 1.4cm, 1fr), align: (left, left, center, left),
    ([Kelompok], [Fitur], [Jumlah], [Alasan]),
    [Posisi], [$x$, $y$, $z$], [3], [Letak dan ketinggian titik],
    [Intensitas], [pantulan laser], [1], [Petunjuk bahan permukaan],
    [Jarak], [$r$], [1], [Kepadatan titik turun menurut jarak],
    [Sudut], [$sin theta$, $cos theta$, elevasi], [3], [Arah sinar tanpa lompatan pada ±180°],
    [Konteks lokal], [tinggi relatif, simpangan baku tinggi, log kepadatan pada _grid_ 0,5 m], [3], [Kekasaran dan bentuk permukaan di sekitar titik],
    [Kamera], [R, G, B, penanda di dalam FOV], [4], [Warna, hanya berlaku pada titik yang terlihat kamera],
  ),
  caption: [Lima belas fitur per titik. Sebelas fitur pertama berasal dari LiDAR.],
) <tab-fitur>

Titik LiDAR $bold(p)$ dipindahkan ke kerangka kamera lalu diproyeksikan ke piksel:

$ bold(p)_c = bold(T)_"os,cam"^(-1) bold(T)_"os,vel" bold(p), quad (u, v) = (f_x x_d + c_x, f_y y_d + c_y), $ <eq-proj>

dengan $(x_d, y_d)$ koordinat ternormalisasi setelah distorsi Brown-Conrady. Kedua matriks transformasi berasal dari berkas kalibrasi dataset. Arah transformasi tidak terdokumentasi dengan jelas, sehingga beberapa kemungkinan diuji terhadap label piksel. Susunan pada @eq-proj memberi kesepakatan tertinggi (71,8% pada sampel eksplorasi) dan dipakai seterusnya. Titik dinyatakan di dalam FOV apabila berada di depan kamera, jari-jari ternormalisasinya kurang dari 1, dan $(u, v)$ jatuh di dalam citra.

Tiga keputusan mencegah kebocoran data dan pergeseran distribusi. Statistik standardisasi dihitung hanya dari data latih. Statistik RGB dihitung hanya dari titik di dalam FOV, dan nilai RGB di luar FOV dinolkan setelah standardisasi sehingga nol berarti rata-rata, bukan hitam. Eksposur citra direntangkan per _frame_ antara persentil ke-2 dan ke-98 karena eksplorasi data menunjukkan pergeseran warna yang besar antarsekuens.

== Rancangan skenario

Delapan skenario pada @tab-skenario disusun bertingkat. Setiap skenario mengubah model atau metode pelatihan dan tidak mengubah data. S0 sampai S2 memperlakukan titik secara terpisah. S3 dan S7 menambahkan konteks spasial dengan dua representasi yang berbeda. S4 mengukur kamera sendirian, lalu S5 dan S6 menggabungkan kedua sensor.

#let par0(v) = if v == none { [n/a] } else { num(v / 1e6, d: 2) + " jt" }
#figure(
  tbl(size: 8pt, columns: (0.9cm, 3.9cm, 2.7cm, 2.6cm, 1.5cm, 1fr), align: (left, left, left, left, right, left),
    ([ID], [Model], [Masukan], [Fungsi _loss_], [Parameter], [Pertanyaan]),
    [S0], [XGBoost], [15 fitur titik], [_Log-loss_], par0(M.S0.n_params), [Batas fitur buatan tangan],
    [S1], [PointMLPNet], [11 fitur LiDAR], [CE], par0(M.S1.n_params), [Acuan jaringan per titik],
    [S2], [PointMLPNet], [15 fitur], [CE], par0(M.S2.n_params), [Nilai RGB per titik],
    [S3], [Point U-Net kNN], [11 fitur LiDAR], [CE + Lovász], par0(M.S3.n_params), [Nilai konteks spasial],
    [S4], [ResNet-34 beku + MLP], [Citra, titik di dalam FOV], [CE], par0(M.S4.n_params), [Informasi kamera sendirian],
    [S5], [Point U-Net + ResNet-34, fusi bergerbang], [11 fitur LiDAR dan citra], [CE + Lovász], par0(M.S5.n_params), [Nilai fusi tingkat fitur],
    [S6], [Sama dengan S5], [Sama dengan S5], [$cal(L)_"FCM"$], par0(M.S6.n_params), [Nilai _loss_ multimodal],
    [S7], [SalsaNext], [Citra jarak 64 × 1024], [CE + Lovász], par0(M.S7.n_params), [Representasi proyeksi],
  ),
  caption: [Rancangan delapan skenario. Jumlah parameter hanya menghitung bobot yang dilatih. ResNet-34 pada S4 sampai S6 dibekukan dan tidak dihitung. Angka S5 mencakup dua kepala bantu (2.716 bobot) yang hanya dipakai oleh _loss_ S6.],
) <tab-skenario>

== Arsitektur model

*Model per titik (S0, S1, S2).* S0 memakai XGBoost @chen2016xgboost dengan maksimal 400 pohon, kedalaman 8, laju pembelajaran 0,1, serta _subsampling_ baris dan kolom 0,8. PointMLPNet pada S1 dan S2 terdiri atas lapisan masuk 128 unit, tiga blok residual (@gbr-localagg(a)), dan satu lapisan keluaran. Ketiganya tidak melihat titik tetangga kecuali melalui tiga fitur konteks lokal.

*Point U-Net (S3).* Model per titik tidak dapat melihat bentuk benda karena setiap titik diproses sendiri. Point U-Net mengatasi hal itu dengan mengumpulkan informasi dari titik tetangga pada beberapa skala. Bentuk umumnya mengikuti U-Net @ronneberger2015unet, tetapi konvolusi diganti dengan agregasi tetangga bergaya PointNet++ @qi2017pointnetpp.

@gbr-unet menunjukkan susunannya, digambar dengan gaya diagram ResNet @he2016resnet: satu kotak mewakili satu lapisan, tulisannya menyebut jenis lapisan dan jumlah kanal, dan garis melengkung adalah koneksi pintas. Gambar dibaca dari atas ke bawah. Bagian atas adalah _encoder_, yang di setiap tingkat menggabungkan titik dalam satu _voxel_, memperbesar jumlah kanal, lalu menjalankan dua blok LocalAgg. Bagian bawah adalah _decoder_, yang menyebarkan kembali fitur kasar ke titik asalnya dan menggabungkannya dengan fitur halus. Ada dua jenis koneksi pintas. Garis penuh di kanan adalah jalur residual di dalam blok LocalAgg, sedangkan garis putus-putus di kiri menghubungkan _encoder_ dan _decoder_ pada tingkat yang sama.

#figure(placement: top, ars.unet, caption: [Arsitektur Point U-Net pada S3. Angka setelah koma adalah jumlah kanal. Makin gelap kotaknya, makin kasar _voxel_-nya. Garis penuh melengkung adalah jalur residual dan garis putus-putus adalah penggabungan fitur _encoder_ ke _decoder_.]) <gbr-unet>

Ukuran setiap tingkat dirinci pada @tab-tingkat. _Voxel_ membesar dari 0,08 m menjadi 3,0 m, sehingga 16 tetangga yang sama banyaknya mencakup wilayah yang makin luas. Tingkat halus menangkap tepi dan tekstur permukaan, sedangkan tingkat kasar menangkap susunan adegan. Kecuali pada kepala klasifikasi, setiap kotak linear pada @gbr-unet diikuti LayerNorm dan GELU.

#figure(
  tbl(columns: (2cm, 1fr, 1fr, 1fr, 1fr), align: (left, center, center, center, center),
    ([Tingkat], [Ukuran _voxel_], [Kanal _encoder_], [LocalAgg di _encoder_], [Kanal _decoder_]),
    [0], [0,08 m], [64], [1], [96],
    [1], [0,32 m], [128], [2], [128],
    [2], [1,0 m], [192], [2], [192],
    [3], [3,0 m], [256], [2], [tidak ada],
  ),
  caption: [Ukuran setiap tingkat pada Point U-Net. Tingkat 3 adalah titik terdalam, sehingga hanya menjadi masukan _decoder_.],
) <tab-tingkat>

*Blok LocalAgg.* Blok ini adalah satu-satunya bagian Point U-Net yang membuat titik saling bertukar informasi di dalam satu tingkat. Idenya sederhana: untuk setiap titik, bandingkan fitur dan posisinya dengan 16 titik terdekat, olah setiap perbandingan dengan MLP yang sama, lalu ambil nilai terbesar pada setiap kanal. Secara matematis:

$ bold(f)'_i = "GELU"("LN"(bold(f)_i + max_(j in cal(N)(i)) "MLP"([bold(f)_j - bold(f)_i, (bold(p)_j - bold(p)_i) / s]))), $ <eq-agg>

dengan $cal(N)(i)$ himpunan 16 titik terdekat dalam _frame_ yang sama (termasuk titik $i$ sendiri) dan $s$ empat kali ukuran _voxel_ pada tingkat tersebut.

@gbr-localagg menyandingkan blok ini dengan blok residual PointMLPNet. Keduanya mengikuti pola ResNet: masukan dijumlahkan dengan hasil olahan $F$, sehingga blok hanya perlu mempelajari perubahannya. Perbedaannya terletak pada isi $F$. Pada (a), $F$ hanya melihat titik itu sendiri. Pada (b), $F$ membandingkan titik itu dengan 16 tetangga, dan di sinilah konteks spasial masuk.

#figure(ars.localagg, caption: [Dua blok residual: (a) PointMLPNet pada S1 dan S2, dan (b) LocalAgg pada Point U-Net sesuai @eq-agg. $C$ adalah jumlah kanal pada tingkat tersebut.]) <gbr-localagg>

Dua pilihan pada blok LocalAgg memengaruhi hasil. Selisih posisi membuat blok peka terhadap bentuk lokal, bukan terhadap letak absolut. Operasi maksimum membuat keluarannya tidak bergantung pada urutan tetangga, sesuai dengan sifat awan titik yang tidak berurutan.

*Model kamera (S4).* Citra diperkecil menjadi 960 × 600 dan diproses oleh ResNet-34 @he2016resnet dengan bobot ImageNet yang dibekukan. Peta fitur layer2 dan layer3 disampel secara bilinear di posisi $(u, v)$ setiap titik, menghasilkan vektor 384 dimensi yang diklasifikasikan oleh MLP. Skenario ini hanya memprediksi titik di dalam FOV.

*Fusi bergerbang (S5 dan S6).* Kedua skenario ini menggabungkan Point U-Net dengan cabang kamera. Penggabungan dilakukan pada tingkat fitur, setelah setiap sensor diolah oleh jaringannya sendiri, sehingga masing-masing sensor dapat diwakili dengan cara yang sesuai.

@gbr-fusi memperlihatkan alurnya. Jalur kiri mengubah 11 fitur LiDAR menjadi laten $bold(z)_L$ untuk semua titik. Jalur kanan, yang diberi abu-abu muda, mengubah citra menjadi peta fitur, mengambil nilainya pada posisi $(u, v)$ setiap titik, dan menghasilkan laten $bold(z)_C$. Keduanya memiliki 96 kanal. Kamera hanya melihat sebagian adegan, sehingga titik di luar FOV melewati garis putus-putus melengkung dan memakai $bold(z)_L$ apa adanya.

#figure(ars.fusi, caption: [Susunan model fusi pada S5 dan S6. Point U-Net dipakai tanpa kepala klasifikasinya. S6 menambahkan kepala klasifikasi LiDAR dan kamera yang hanya dipakai untuk _loss_ saat pelatihan.]) <gbr-fusi>

Kotak gerbang fusi pada gambar tersebut menentukan seberapa besar setiap sensor dipercaya. Keputusannya dibuat untuk setiap titik dan setiap kanal:

$ bold(g) = sigma(bold(W)_g [bold(z)_L, bold(z)_C] + bold(b)), quad bold(z)_F = cases(bold(g) dot.o bold(z)_L + (1 - bold(g)) dot.o bold(W) bold(z)_C & quad "di dalam FOV", bold(z)_L & quad "di luar FOV".) $ <eq-gate>

@gbr-gerbang merinci perhitungan untuk titik di dalam FOV. Kedua laten digabung dan dilewatkan ke lapisan linear serta sigmoid, sehingga setiap nilai $bold(g)$ berada di antara 0 dan 1. Nilai yang mendekati 1 berarti model mengandalkan LiDAR, sedangkan nilai yang mendekati 0 berarti model mengandalkan kamera.

#figure(ars.gerbang, caption: [Isi gerbang fusi sesuai @eq-gate. Tanda × adalah perkalian per kanal dan tanda + adalah penjumlahan.]) <gbr-gerbang>

Gerbang memberi model pilihan untuk mengabaikan kamera ketika tidak membantu. Perlu dicatat bahwa titik di dalam dan di luar FOV berbagi _encoder_ LiDAR dan kepala klasifikasi yang sama. Sifat ini menjadi penting pada @kepekaan.

*SalsaNext (S7).* _Scan_ diproyeksikan ke citra jarak 64 × 1024 dengan lima kanal (jarak, $x$, $y$, $z$, dan intensitas). Apabila beberapa titik jatuh di piksel yang sama, titik terdekat yang dipakai. Prediksi piksel dikembalikan ke semua titik yang jatuh di piksel tersebut. Jaringannya ditulis ulang untuk penelitian ini dan tidak memakai bagian estimasi ketidakpastian dari versi aslinya.

== Fungsi loss dan pelatihan

S1, S2, dan S4 memakai _cross-entropy_ (CE) tanpa pembobotan kelas. S3, S5, dan S7 menambahkan Lovász-Softmax, yaitu pengganti yang dapat diturunkan untuk IoU @berman2018lovasz:

$ cal(L)_"seg" = cal(L)_"CE" + cal(L)_"Lovász". $ <eq-seg>

S6 memakai _loss_ multimodal yang menjumlahkan lima komponen dengan bobot ketidakpastian yang dipelajari @kendall2018multitask:

$ cal(L)_"FCM" = sum_(k in {F, L, C, "KD", "NCE"}) (1/2 e^(-s_k) cal(L)_k + 1/2 s_k). $ <eq-fcm>

Komponen $F$, $L$, dan $C$ adalah $cal(L)_"seg"$ pada kepala fusi, LiDAR, dan kamera. Komponen KD mendistilasi prediksi fusi ke cabang LiDAR dengan suhu 2 @hinton2015distill. Komponen NCE mendekatkan $bold(z)_L$ dan $bold(z)_C$ dari titik yang sama dengan InfoNCE @oord2018cpc. Cabang kamera dimatikan pada 20% langkah pelatihan (_modality dropout_).

Pengaturan pelatihan dirangkum pada @tab-latih. Pemilihan CE tanpa bobot didasarkan pada ablasi awal dengan PointMLPNet dan 15 fitur: tanpa pembobotan kelas, mIoU validasinya 0,235, sedangkan dengan pembobotan 0,212. Nilai uji ikut dihitung pada ablasi itu dan arahnya sama (0,184 berbanding 0,159).

#figure(
  tbl(columns: (4cm, 1fr, 1fr), align: left,
    ([Pengaturan], [S1, S2, S4], [S3, S5, S6, S7]),
    [Pengoptimal], [AdamW @loshchilov2019adamw, _weight decay_ 0,0001], [AdamW, _weight decay_ 0,0001],
    [Laju pembelajaran], [0,001 dengan _cosine annealing_], [0,002 dengan OneCycle, pemanasan 5%],
    [_Batch_], [8.192 titik], [4 _frame_ (S7: 8 _frame_)],
    [_Epoch_ maksimal], [30], [15, _patience_ 6],
    [Augmentasi], [Tidak ada], [Rotasi terhadap sumbu z, pencerminan, skala 0,95 sampai 1,05],
    [_Checkpoint_], [mIoU validasi tertinggi], [mIoU validasi tertinggi],
    [_Seed_], [0, 1, 2], [0, 1, 2],
  ),
  caption: [Pengaturan pelatihan jaringan saraf. S0 memakai penghentian dini 30 pohon berdasarkan _log-loss_ validasi. Semua pelatihan dijalankan pada satu GPU RTX PRO 6000 (96 GB).],
) <tab-latih>

== Protokol evaluasi dan uji statistik <protokol>

Metrik utama adalah _mean Intersection over Union_ (mIoU):

$ "mIoU" = 1 / abs(cal(C)) sum_(c in cal(C)) "TP"_c / ("TP"_c + "FP"_c + "FN"_c), $ <eq-miou>

dengan $cal(C)$ himpunan kelas yang memiliki titik label. Matriks kebingungan dijumlahkan atas semua _frame_ sebelum IoU dihitung. Hasil dilaporkan pada dua cakupan: 360° (semua titik, 14 kelas) dan di dalam FOV kamera (13 kelas karena _water_ tidak muncul). Akurasi keseluruhan (OA) dilaporkan sebagai pendamping karena metrik ini memberi bobot menurut jumlah titik, kebalikan dari mIoU yang memberi bobot sama pada setiap kelas.

@gbr-evaluasi menunjukkan protokolnya. Setiap angka adalah rerata dan simpangan baku populasi dari tiga _seed_. Pascaproses dipilih pada data validasi dari lima kandidat: tanpa pascaproses, pemungutan suara kNN dengan 5 atau 9 tetangga, _test-time augmentation_ (TTA), dan gabungan TTA dengan kNN-5. S0 dan S4 tidak memakai TTA sehingga hanya memiliki tiga kandidat. Angka utama dalam laporan ini adalah hasil tanpa pascaproses, kecuali pada uji berpasangan yang memakai hasil setelah pascaproses.

Bagan tersebut dibaca dari kiri atas. Data latih dan validasi berputar dalam lingkaran pelatihan sampai anggaran _epoch_ atau _patience_ habis. Data uji, yang diberi abu-abu tua, baru masuk setelah lingkaran itu selesai, dan pilihan pascaproses tetap ditentukan oleh data validasi. Baris terakhir menunjukkan pengolahan hasil uji menjadi simpulan perbandingan.

#figure(dia.evaluasi, caption: [Protokol pelatihan dan evaluasi. _Checkpoint_, pascaproses, dan suhu kalibrasi dipilih dari data validasi.]) <gbr-evaluasi>

Selisih terhadap S3 diuji dengan _bootstrap_ berpasangan 2.000 kali @efron1979bootstrap dan koreksi Holm @holm1979. Pengambilan ulang dilakukan menurut _frame_, dan sekali lagi menurut sekuens utuh karena _frame_ yang berurutan tidak saling bebas. Data uji hanya memiliki tiga sekuens, sehingga pengambilan ulang menurut sekuens hanya menghasilkan sepuluh susunan yang berbeda. Selang dari uji blok karena itu dibaca sebagai petunjuk keajekan antarsekuens, bukan sebagai uji signifikansi yang presisi.

== Analisis lanjutan

Peran setiap kelompok fitur diukur dengan _permutation importance_ @breiman2001rf pada 40 _frame_ validasi. Sumbangan tiap sensor pada model fusi diukur dengan nilai Shapley @lundberg2017shap atas dua pemain, LiDAR dan kamera, pada 40 _frame_ uji. _Integrated Gradients_ @sundararajan2017ig juga dihitung, tetapi tidak dipakai untuk menarik kesimpulan. Uji kewarasan dengan model berbobot acak @adebayo2018sanity menghasilkan urutan fitur yang masih mirip dengan model terlatih (korelasi peringkat 0,60 pada S3 dan 0,77 pada S5), sehingga atribusi tersebut tidak cukup spesifik terhadap apa yang dipelajari model.

Kalibrasi diukur dengan _expected calibration error_ (ECE) 15 bin sebelum dan sesudah _temperature scaling_ @guo2017calibration. Kemiripan antarskenario diukur dengan Cohen $kappa$ @cohen1960kappa pada prediksi dan _centered kernel alignment_ (CKA) @kornblith2019cka pada representasi. Kualitas label diperiksa dengan dua cara: _confident learning_ @northcutt2021cl pada S0, dan perbandingan langsung antara label LiDAR dan label piksel kamera di titik yang sama.

== Implementasi dan penyajian hasil

Semua jaringan ditulis dengan PyTorch tanpa pustaka konvolusi renggang. Hasil setiap skenario disimpan sebagai metrik, prediksi per titik, dan matriks kebingungan per _frame_, lalu disajikan lewat aplikasi Streamlit (@gbr-web). Aplikasi hanya membaca artefak dan tidak menjalankan model, sehingga angka yang tampil selalu sama dengan angka eksperimen.

Susunannya terdiri atas tiga lapis. Artefak eksperimen berada di sisi kiri, lapisan data di tengah membaca dan menyimpannya sementara, dan enam halaman di sisi kanan menampilkannya di peramban.

#figure(scale(92%, reflow: true, dia.webapp), caption: [Susunan aplikasi penjelajah hasil.]) <gbr-web>

= Hasil <hasil>

== Performa keseluruhan

@tab-utama menyajikan hasil utama. S3 memperoleh mIoU uji 360° tertinggi, #pm(M.S3.all.miou), diikuti S5 (#pm(M.S5.all.miou)), S6 (#pm(M.S6.all.miou)), dan S7 (#pm(M.S7.all.miou)). Ketiga model per titik berkumpul di sekitar 0,18. Di dalam FOV kamera, S5 (#pm(M.S5.fov.miou)) dan S3 (#pm(M.S3.fov.miou)) praktis setara.

#let bo(i, sc) = { let m = M.at(i).at(sc).miou; m }
#figure(
  tbl(size: 8pt, columns: (0.8cm, 1fr, 1fr, 1fr, auto, auto, auto, auto), align: (left, center, center, center, center, center, right, right),
    ([ID], [mIoU validasi], [mIoU uji 360°], [mIoU uji di dalam FOV], [OA 360°], [OA di dalam FOV], [Latensi (ms)], [Pelatihan (menit)]),
    ..S.map(i => {
      let r = M.at(i); let cam = i == "S4"
      ([#i], if cam [#pm(r.valfov)#super[a]] else { best(i == "S5", pm(r.val)) }, if cam [n/a#super[a]] else { best(i == "S3", pm(r.all.miou)) }, best(i == "S5", pm(r.fov.miou)),
       if cam [n/a] else { best(i == "S5", num(r.all.oa.at(0))) }, best(i == "S5", num(r.fov.oa.at(0))), num(r.ms, d: 1), num(r.menit, d: 1))
    }).flatten(),
  ) + note[#super[a] S4 hanya memprediksi titik di dalam FOV, sehingga nilai validasinya juga dihitung di dalam FOV dan skor 360° tidak berlaku. Latensi adalah rerata waktu jaringan atas 20 _scan_ uji, tanpa praproses dan tanpa ResNet-34 yang fiturnya sudah disimpan. Waktu pelatihan mencakup satu skenario penuh dengan tiga _seed_ beserta analisisnya.],
  caption: [Hasil utama, rerata ± simpangan baku dari tiga _seed_. Angka tebal adalah nilai tertinggi pada kolom tersebut.],
) <tab-utama>

@gbr-ikhtisar menyajikan angka yang sama secara visual agar jarak antarskenario lebih mudah dilihat. Warna menandai keluarga model: abu-abu untuk model per titik, biru untuk LiDAR berkonteks, jingga untuk kamera, dan hijau untuk fusi. Pada 360° terlihat lompatan yang jelas dari kelompok abu-abu ke kelompok biru dan hijau, sedangkan di dalam FOV batang S3 dan S5 hampir sama tinggi.

#figure(fig("ikhtisar"), caption: [mIoU uji semua skenario. Batang adalah rerata, garis galat adalah simpangan baku, dan titik putih adalah nilai setiap _seed_.])  <gbr-ikhtisar>

Dua pola pada @tab-utama perlu dijelaskan lebih lanjut. Pertama, S5 menang pada data validasi dan pada OA, tetapi kalah pada mIoU uji 360°. Kedua, sebaran S6 jauh lebih besar daripada skenario lain. Penyebab yang kedua terlihat pada @gbr-kurva: pada _seed_ 0, mIoU validasi S6 sempat melonjak di _epoch_ ke-2, tidak terlampaui selama enam _epoch_ berikutnya, lalu pelatihan berhenti dengan bobot yang belum matang. _Seed_ tersebut menghasilkan mIoU uji 0,278, sedangkan dua _seed_ lainnya 0,338 dan 0,332.

Pada gambar tersebut, setiap panel mewakili satu skenario dan setiap garis mewakili satu _seed_. Yang perlu diperhatikan adalah letak lingkaran, yaitu _epoch_ yang bobotnya dipakai untuk data uji. S1 mendatar sejak awal, sedangkan model berkonteks naik bertahap selama beberapa _epoch_.

#figure(fig("kurva_val"), caption: [mIoU validasi selama pelatihan. Setiap garis adalah satu _seed_ dan lingkaran menandai _checkpoint_ yang dipilih.]) <gbr-kurva>

@gbr-selisih menunjukkan uji berpasangan terhadap S3. S3 unggul atas S0, S1, S2, dan S7 pada kedua jenis _bootstrap_. Terhadap S5, selisih 360° adalah −0,039 dengan selang 95% [−0,050; −0,031] menurut _frame_, tetapi selang menurut blok sekuens [−0,046; +0,015] mencakup nol. Di dalam FOV, selisih S5 terhadap S3 hanya +0,003 dengan selang [−0,004; +0,011] (p Holm 0,401).

Setiap titik pada gambar tersebut adalah selisih satu skenario terhadap S3, dan garis mendatarnya adalah selang kepercayaan. Selang yang tidak menyentuh garis nol menunjukkan selisih yang ajek terhadap pengambilan ulang data.

#figure(placement: top, fig("selisih"), caption: [Selisih mIoU uji terhadap S3 dengan selang kepercayaan 95% dari _bootstrap_ berpasangan. Nilai di kiri garis nol berarti lebih rendah daripada S3.]) <gbr-selisih>

== Performa per kelas

@gbr-iou merinci IoU per kelas. Selain _water_ yang hanya memiliki empat titik, tujuh kelas hampir tidak terpelajari oleh model per titik, dengan IoU di bawah 0,05: _fence_, _vehicle_, _mud_, _barrier_, _rubble_, _log_, dan _pole_. Konteks spasial pada S3 mengangkat semuanya, dengan kenaikan terbesar pada _concrete_ (0,24 menjadi 0,83) dan _barrier_ (0,00 menjadi 0,40).

Setiap baris pada peta warna tersebut adalah skenario dan setiap kolom adalah kelas, dengan warna yang lebih gelap untuk IoU yang lebih tinggi. Angka di bawah nama kelas adalah jumlah titik uji (jt = juta, rb = ribu). Nilai pada kelas dengan titik sangat sedikit, seperti _vehicle_ di dalam FOV (2 titik), tidak bermakna dan sebaiknya diabaikan.

#figure(fig("iou_kelas"), caption: [IoU uji per kelas, rerata tiga _seed_. Kotak jingga menandai nilai tertinggi per kelas.]) <gbr-iou>

Kamera berperan paling jelas pada permukaan basah. Di dalam FOV, S4 yang hanya memakai kamera mencapai IoU 0,31 pada _puddle_, lebih dari empat kali S3 (0,07). Untuk _mud_, S5 mencapai 0,18 dibanding 0,07 pada S3. Keunggulan pada _puddle_ tidak semata-mata milik kamera: S7, yang hanya memakai LiDAR, mencapai 0,26, dan ketiga model per titik sekitar 0,15. S5 sendiri hanya mencapai 0,12. Kedua kelas tetap lemah di semua skenario.

@gbr-konfusi menunjukkan ke mana galat mengalir. Pada S3, 75% titik _puddle_ dan 57% titik _mud_ diprediksi sebagai _grass_. Kebingungan ini sesuai dengan dugaan awal karena ketiganya datar. Kebingungan lain juga masuk akal secara geometris: _rubble_ dengan _log_, serta _fence_ dengan _tree_.

Baris pada matriks tersebut adalah kelas label dan kolomnya adalah kelas prediksi, sehingga diagonal menunjukkan titik yang benar. Nilai di luar diagonal menunjukkan ke mana titik berpindah. Perbedaan paling jelas antara kedua matriks berada pada baris _barrier_, _rubble_, dan _log_. S5 memindahkan 59% titik _barrier_ dan 59% titik _log_ ke _grass_, sedangkan titik _rubble_ terbagi ke _log_ (35%) dan _grass_ (25%).

#figure(fig("konfusi"), caption: [Matriks kebingungan 360° yang dinormalisasi per baris (persen), gabungan tiga _seed_. Nilai di bawah 5% tidak ditulis.]) <gbr-konfusi>

== Asal selisih antara S3 dan S5 <kepekaan>

mIoU memberi bobot 1/14 kepada setiap kelas tanpa melihat jumlah titiknya. @gbr-kepekaan(a) menguraikan selisih S5 terhadap S3 menjadi sumbangan tiap kelas. Hampir seluruh kerugian S5 berasal dari empat kelas: _barrier_ (−0,021), _rubble_ (−0,012), _log_ (−0,008), dan _pole_ (−0,006). Jumlahnya −0,047, lebih besar daripada selisih total tanpa pascaproses (−0,038), sehingga pada sepuluh kelas lain S5 justru unggul secara bersih. Keempat kelas tersebut hanya memiliki 10.534 titik, atau 0,15% dari titik uji.

@gbr-kepekaan(b) mengulang perbandingan sambil membuang kelas yang titik ujinya di bawah suatu ambang. Pada ambang 5.000 titik, tersisa sembilan kelas pada 360° dan enam kelas di dalam FOV. Di sini S5 unggul 0,015 (selang 95% [0,013; 0,018]) pada 360° dan 0,035 [0,030; 0,041] di dalam FOV. Arah ini sama pada ketiga _seed_ dan bertahan pada ambang 10.000 dan 50.000. OA menunjukkan hal yang sama: di dalam FOV, S5 unggul 2,9 poin persentase [2,5; 3,4].

Kedua bagian gambar tersebut perlu dibaca bersama. Batang merah di bagian (a) menunjukkan kelas yang merugikan S5, dan batang hijau menunjukkan kelas yang menguntungkannya. Garis di bagian (b) menunjukkan akibatnya: begitu kelas kecil dikeluarkan, garis biru melintasi nol dan S5 menjadi lebih unggul.

#figure(placement: top, fig("kepekaan"), caption: [(a) Sumbangan setiap kelas terhadap selisih mIoU 360° antara S5 dan S3, diurutkan menurut jumlah titik uji. (b) Selisih yang sama ketika kelas di bawah ambang titik uji dikeluarkan, dengan selang _bootstrap_ _frame_ 95% dan setelah pascaproses. Wajik putih adalah pelatihan replikasi S5.]) <gbr-kepekaan>

Pola ini berulang pada pelatihan kedua. Konfigurasi S5 pernah terlatih ulang secara penuh dengan _seed_ yang sama karena antrean pelatihan yang tidak sengaja terduplikasi. Hasilnya (mIoU 360° 0,327 ± 0,009 dan di dalam FOV 0,334 ± 0,004) menunjukkan penguraian yang sangat mirip. Karena _seed_-nya sama, replikasi ini menguji keterulangan pelatihan, bukan ketahanan terhadap _seed_ baru. Pada mIoU 13 kelas di dalam FOV, selisih replikasi terhadap S3 adalah +0,009 [0,002; 0,016], sedikit lebih besar daripada pelatihan pertama (+0,003). Analisis kepekaan ini dirancang setelah hasil uji diketahui, sehingga sifatnya eksploratif. mIoU 14 kelas tetap menjadi metrik utama.

Kerugian pada _barrier_ juga memberi petunjuk tentang mekanismenya. @tab-rare memisahkan IoU menurut letak titik. Di dalam FOV, tempat kamera bekerja, S5 tidak lebih buruk daripada S3 pada _barrier_. Kerugiannya terjadi di luar FOV, tempat model hanya memakai LiDAR. Di wilayah itu S3 mengenali 68% titik _barrier_, sedangkan S5 hanya 12%, dengan 59% berpindah ke _grass_. Karena kamera tidak memberi masukan apa pun di luar FOV, kerugian ini tidak dapat berasal dari informasi kamera yang keliru. Perubahan pada _encoder_ dan kepala klasifikasi yang dipakai bersama lebih mungkin menjadi penyebabnya.

#let R = D.rare
#figure(
  tbl(columns: (4cm, 1fr, 1fr, 1fr, 1fr), align: (left, center, center, center, center),
    ([Kelas dan wilayah], [S3], [S5], [S5 (replikasi)], [S6]),
    [_barrier_, di dalam FOV], ..("S3", "S5", "S5r", "S6").map(i => [#num(R.at(i).at("in").at(0), d: 2)]),
    [_barrier_, di luar FOV], ..("S3", "S5", "S5r", "S6").map(i => best(i == "S3", [#num(R.at(i).out.at(0), d: 2)])),
    [_pole_, di luar FOV], ..("S3", "S5", "S5r", "S6").map(i => best(i == "S3", [#num(R.at(i).out.at(3), d: 2)])),
    [_rubble_, di dalam FOV], ..("S3", "S5", "S5r", "S6").map(i => best(i == "S3", [#num(R.at(i).at("in").at(1), d: 2)])),
    [_log_, di dalam FOV], ..("S3", "S5", "S5r", "S6").map(i => best(i == "S3", [#num(R.at(i).at("in").at(2), d: 2)])),
  ),
  caption: [IoU kelas langka menurut letak titik. Semua titik _rubble_ dan _log_ pada data uji berada di dalam FOV kamera.],
) <tab-rare>

== Perbedaan antara data validasi dan data uji

Penurunan dari validasi ke uji tampak besar, misalnya 0,469 menjadi 0,366 pada S3. Sebagian besar penurunan itu berasal dari susunan kelas. Data validasi tidak memuat _pole_, _water_, _vehicle_, dan _fence_, yaitu kelas dengan IoU uji paling tinggi 0,13 di semua skenario. @tab-valuji menghitung ulang mIoU uji pada sepuluh kelas yang ada di kedua _split_. Dengan ukuran ini S3 tidak turun sama sekali, sedangkan S5 turun 0,053. Penurunan S5 terutama berasal dari _rubble_ (IoU 0,74 pada validasi menjadi 0,17 pada uji) dan _barrier_ (0,44 menjadi 0,11). Pada S3, _rubble_ juga turun (0,72 menjadi 0,34), tetapi _barrier_ bertahan (0,42 menjadi 0,40). Jadi keunggulan S5 pada validasi tidak berpindah ke data uji bukan karena kelas yang hilang, melainkan karena kelas langka yang ada berperilaku berbeda.

#figure(
  tbl(columns: (4.6cm, ..(1fr,) * 7), align: (left, ..(center,) * 7),
    ([Ukuran], ..("S0", "S1", "S2", "S3", "S5", "S6", "S7").map(i => [#i])),
    [Validasi, 10 kelas], ..("S0", "S1", "S2", "S3", "S5", "S6", "S7").map(i => num(M.at(i).val.at(0))),
    [Uji, 10 kelas yang sama], ..("S0", "S1", "S2", "S3", "S5", "S6", "S7").map(i => num(D.test10.at(i))),
    [Uji, 14 kelas], ..("S0", "S1", "S2", "S3", "S5", "S6", "S7").map(i => num(M.at(i).all.miou.at(0))),
  ),
  caption: [mIoU 360° pada kelas yang sebanding antara validasi dan uji.],
) <tab-valuji>

@tab-seq menunjukkan bahwa performa juga bergantung pada sekuens. Semua model berkonteks paling kuat di sekuens 00002 dan jauh lebih lemah di 00000 dan 00001. S5 unggul atas S3 di sekuens 00000, sedangkan S3 unggul di dua sekuens lain. Perbedaan arah ini menjelaskan lebarnya selang _bootstrap_ blok pada @gbr-selisih.

#let Q = D.seq
#figure(
  tbl(columns: (4.6cm, ..(1fr,) * 7), align: (left, ..(center,) * 7),
    ([Sekuens uji], ..("S0", "S1", "S2", "S3", "S5", "S6", "S7").map(i => [#i])),
    ..(("00000", "49"), ("00001", "146"), ("00002", "180")).map(((q, n)) => ([#q (#n _frame_)], ..("S0", "S1", "S2", "S3", "S5", "S6", "S7").map(i => best((q == "00000" and i == "S5") or (q != "00000" and i == "S3"), num(Q.at(i).at(q).at(0)))))).flatten(),
  ),
  caption: [mIoU uji 360° per sekuens, dihitung atas kelas yang muncul di sekuens tersebut. Karena susunan kelasnya berbeda, angka hanya dibandingkan mendatar.],
) <tab-seq>

== Pengaruh jarak dan batas kelas

@gbr-jarak(a) menunjukkan keuntungan lain dari konteks spasial. Model per titik turun dari 0,26 sampai 0,28 pada jarak terdekat menjadi sekitar 0,10 pada jarak 30 sampai 50 m. S3 dan S5 tetap berada di kisaran 0,30 sampai 0,37. Penjelasan yang mungkin adalah agregasi bertingkat masih dapat menemukan struktur dari tetangga yang lebih lebar ketika titik makin jarang. S6 dan S7 turun lebih banyak, masing-masing menjadi 0,22 dan 0,23 pada jarak terjauh.

Bagian (b) pada gambar yang sama melihat jarak dengan cara lain, yaitu jarak sebuah titik ke kelas tetangganya. Sisi kiri sumbu mendatar adalah batas antarkelas, dan sisi kanan adalah bagian dalam objek.

#figure(fig("jarak_batas"), caption: [(a) mIoU menurut jarak dari sensor. (b) Akurasi menurut jarak titik ke titik terdekat dari kelas lain. Keduanya dihitung pada _seed_ 0.]) <gbr-jarak>

Galat berkumpul di batas kelas (@gbr-jarak(b)). Titik yang berjarak kurang dari 0,4 m dari kelas lain mencakup 20% titik uji, tetapi menyumbang 36% sampai 40% galat model berkonteks. Pada S3, mIoU di batas (kurang dari 0,2 m) adalah 0,22, sekitar setengah dari mIoU di bagian dalam objek (0,41). Pada jarak kurang dari 0,1 m dari batas, akurasi semua model berada di antara 0,48 dan 0,50, termasuk model per titik. Di wilayah itu arsitektur hampir tidak berpengaruh.

== Kualitas label

Label LiDAR pada Velodyne ditransfer dari sensor Ouster, bukan dianotasi langsung. Pada 1,07 juta titik uji di dalam FOV yang memiliki kedua label, label LiDAR sama dengan label piksel kamera pada 80,6% titik. @gbr-label menunjukkan dua pola. Kesepakatan turun dari 0,87 di bawah 5 m menjadi 0,68 di atas 30 m. Menurut kelas, data terbagi dua: lima kelas berada di atas 0,7, sedangkan tujuh kelas lain berada di bawah 0,35, termasuk _mud_ (0,34) dan _log_ (0,02).

Pada gambar tersebut, kesepakatan 1,0 berarti kedua label selalu sama. Nilai rendah berarti model dilatih dan dinilai dengan label yang diragukan oleh sensor kedua.

#figure(fig("label"), caption: [Kesepakatan antara label LiDAR dan label piksel kamera pada titik uji di dalam FOV. Garis galat pada (a) adalah selang _bootstrap_ _frame_ 95%. Kelas _water_ dan _vehicle_ tidak ditampilkan karena titiknya terlalu sedikit.]) <gbr-label>

Ketika kedua label berbeda, model memilih label kamera pada 32% sampai 39% titik, walaupun dilatih dengan label LiDAR. Pada _mud_, angkanya 57% sampai 94%. Artinya sebagian prediksi yang dihitung salah sebenarnya sesuai dengan label kedua. _Confident learning_ pada S0 memberi petunjuk yang searah: 10,5% titik latih dan 18,8% titik uji ditandai berpotensi salah label.

Perbedaan label tidak selalu berarti label LiDAR keliru. Galat kalibrasi, beda sudut pandang, dan oklusi juga dapat memasangkan titik dengan piksel yang salah, terutama pada objek tipis dan jauh. Angka 80,6% karena itu adalah ukuran kesepakatan, bukan ukuran kebenaran label.

== Interpretasi model

@gbr-perm menunjukkan bahwa tiga fitur konteks lokal adalah kelompok terpenting pada semua model yang menerimanya. Mengacaknya menghilangkan 47% sampai 66% mIoU validasi. Sebaliknya, warna RGB hanya menyumbang 6% pada S0 dan S2. Fitur ResNet menyumbang 6% sampai 7% pada S5 dan S6, tetapi angka ini dihitung pada seluruh titik, sedangkan kamera hanya menjangkau sekitar 14% titik validasi.

Setiap sel pada gambar tersebut menunjukkan berapa persen mIoU yang hilang ketika satu kelompok fitur diacak. Makin besar angkanya, makin bergantung model pada kelompok fitur itu.

#figure(fig("permutasi", w: 78%), caption: [Penurunan relatif mIoU validasi ketika satu kelompok fitur diacak (_seed_ 0). Nilai tidak berjumlah 100% karena fitur saling bergantung.]) <gbr-perm>

Untuk titik di dalam FOV, nilai Shapley memberi ukuran yang lebih adil. Pada S5, LiDAR menyumbang 0,246 mIoU dan kamera 0,070. Pada S6 angkanya 0,214 dan 0,078. Kedua model fusi dengan demikian bertumpu pada LiDAR. Rerata gerbang S5 berada di rentang sempit, 0,54 sampai 0,66, untuk semua kelas. Yang menarik, gerbang pada _mud_ dan _puddle_ (keduanya 0,66) termasuk yang paling condong ke LiDAR, padahal di kelas inilah kamera paling berguna. Gerbang tidak belajar memilih sensor menurut kelas.

== Kalibrasi dan ketidakpastian

Kalibrasi menjawab pertanyaan yang berbeda dari akurasi: apakah keyakinan model dapat dipercaya. Model yang terkalibrasi baik dan menyatakan yakin 80% seharusnya benar pada sekitar 80% titik. Ringkasannya ada pada @tab-kalibrasi.

#figure(
  tbl(columns: (5.2cm, ..(1fr,) * 8), align: (left, ..(center,) * 8),
    ([Ukuran], ..S.map(i => [#i])),
    [Suhu $T$], ..S.map(i => num(M.at(i).cal.at(0), d: 2)),
    [ECE sebelum penskalaan], ..S.map(i => num(M.at(i).cal.at(1))),
    [ECE sesudah penskalaan], ..S.map(i => best(M.at(i).cal.at(2) < M.at(i).cal.at(1), num(M.at(i).cal.at(2)))),
    [AUROC entropi terhadap galat], ..S.map(i => num(M.at(i).auroc, d: 2)),
  ),
  caption: [Kalibrasi pada data uji (_seed_ 0, setelah pascaproses). S4 dihitung di dalam FOV. Angka tebal menandai ECE yang membaik setelah penskalaan.],
) <tab-kalibrasi>

Penskalaan suhu menurunkan ECE S3 dari 0,054 menjadi 0,014 dan S5 dari 0,056 menjadi 0,012. Pada S1, S2, S4, dan S6, ECE justru naik. Satu suhu tidak cukup ketika kelebihan percaya diri terkumpul di bin keyakinan tertinggi, seperti pada S1. Entropi prediksi model berkonteks cukup berguna untuk menandai titik yang berisiko salah, dengan AUROC 0,76 sampai 0,79.

== Biaya komputasi

@gbr-biaya membandingkan akurasi dengan waktu inferensi. S3 memerlukan 68 ms per _scan_, atau sekitar 15 _scan_ per detik, dengan 0,74 juta parameter. SalsaNext sekitar 4,6 kali lebih cepat (15 ms) dengan mIoU 0,281. S5 memerlukan 88 ms, belum termasuk ResNet-34. Dari kedelapan skenario, S3 dan S7 adalah pilihan yang wajar untuk 360°: yang pertama untuk akurasi dan yang kedua untuk kecepatan.

Posisi terbaik pada gambar tersebut adalah kiri atas, yaitu model yang cepat sekaligus akurat.

#figure(fig("biaya", w: 72%), caption: [Akurasi terhadap latensi jaringan pada GPU RTX PRO 6000. Praproses dan ekstraksi fitur ResNet-34 tidak termasuk.]) <gbr-biaya>

== Kemiripan antarskenario dan contoh prediksi

@gbr-mirip menunjukkan dua kelompok. Model per titik saling sepakat ($kappa$ 0,70 sampai 0,80), demikian pula model berkonteks dan fusi ($kappa$ 0,69 sampai 0,78). Kesepakatan antarkelompok lebih rendah (0,54 sampai 0,64). S4 tidak masuk ke salah satunya, tetapi paling dekat dengan S5 ($kappa$ 0,68). Di dalam FOV, 95% titik diprediksi benar oleh sedikitnya satu skenario, tetapi pemungutan suara terbanyak hanya mencapai mIoU 0,288, di bawah model tunggal terbaik (0,332). Skenario saling melengkapi, tetapi suara dengan bobot sama tidak dapat memanfaatkannya. Salah satu penyebab yang mungkin adalah tiga dari delapan skenario lemah dengan cara yang serupa.

Kedua matriks tersebut bersifat simetris. Sel yang gelap berarti dua skenario berperilaku mirip, baik dalam kelas yang diprediksi (a) maupun dalam representasi yang dipelajari (b).

#figure(fig("kemiripan", w: 92%), caption: [Kemiripan antarskenario di dalam FOV kamera (_seed_ 0): (a) kesepakatan kelas prediksi dan (b) kemiripan representasi akhir.]) <gbr-mirip>

@gbr-kual memperlihatkan dua _scan_ dari sekuens 00000. Kedua model mengenali 75% sampai 82% titik _bush_, sedangkan _tree_ lebih beragam (57% sampai 78%) dan sering tertukar dengan _bush_. Genangan di depan robot hampir seluruhnya diprediksi sebagai _grass_: seluruhnya pada S3, dan 90% serta 96% pada S5. S5 mengenali lebih banyak _mud_ daripada S3 (38% berbanding 10% pada (a), 51% berbanding 14% pada (b)), tetapi sebagian besar titik yang ditandainya sebagai _mud_ berlabel lain. Titik berlabel _concrete_ juga menarik karena 60% sampai 66% di antaranya diprediksi sebagai _grass_ oleh kedua model.

Setiap contoh terdiri atas dua baris. Baris atas menampilkan titik pada citra kamera, sedangkan baris bawah menampilkan adegan dari atas seluas 60 × 37,5 m dengan segitiga sebagai posisi sensor.

#figure(placement: top, fig("kualitatif"), caption: [Label dan prediksi _seed_ 0 pada dua _scan_ uji sekuens 00000, yaitu (a) _scan_ 000136 dan (b) _scan_ 000118. Prediksi S5 berasal dari bobot replikasi.]) <gbr-kual>

= Pembahasan <pembahasan>

== Jawaban atas pertanyaan penelitian

*Fitur buatan tangan mentok di sekitar 0,18.* XGBoost dan MLP, dua keluarga model yang sangat berbeda, sampai pada angka yang hampir sama. Batasnya dengan demikian terletak pada informasi di dalam fitur per titik, bukan pada pemodelnya. Menambahkan RGB per titik juga hampir tidak mengubah hasil (0,181 menjadi 0,184). Satu piksel tidak membawa tekstur, dan warnanya bergeser menurut cahaya.

*Konteks spasial adalah sumber kenaikan terbesar.* mIoU naik dari 0,181 pada S1 menjadi 0,366 pada S3, jauh di atas sebaran antar-_seed_. Dua arsitektur yang berbeda, Point U-Net dan SalsaNext, sama-sama mengungguli model per titik, sehingga temuan ini tidak bergantung pada satu desain. Namun, S3 dan S7 juga memakai Lovász-Softmax, augmentasi, dan jadwal yang berbeda dari S1. Besarnya kenaikan karena itu adalah gabungan konteks dan resep pelatihan. Ketahanan terhadap jarak pada @gbr-jarak(a) mendukung peran konteks, tetapi ablasi terpisah tetap diperlukan untuk membagi sumbangannya.

*Kamera berguna, tetapi tidak merata.* S4 menunjukkan bahwa citra membawa informasi yang berguna tentang genangan. Informasi itu tidak sepenuhnya khas kamera, karena S7 mencapai IoU 0,26 pada _puddle_ hanya dengan LiDAR. S5 membawa sebagian keuntungan kamera ke model fusi dan unggul pada kelas yang cukup sering muncul. Harga yang dibayar adalah kelas langka. Pernyataan bahwa fusi tidak membantu hanya benar untuk mIoU 14 kelas, dan pernyataan bahwa fusi membantu hanya benar untuk kelas umum.

*Batas performa berasal dari beberapa sumber.* Galat di batas kelas hampir sama untuk semua arsitektur, kesepakatan label rendah pada tujuh dari dua belas kelas yang diukur, termasuk _mud_, dan sebaran sekuens uji sempit. Arsitektur yang lebih besar saja kemungkinan tidak akan menyelesaikan ketiganya.

== Mengapa fusi merugikan kelas langka

Data melemahkan satu penjelasan dan sejalan dengan penjelasan lain. Masukan kamera yang keliru saat prediksi tidak dapat menjelaskan kerugian pada _barrier_, karena kerugiannya terjadi di luar FOV. Penjelasan yang lebih cocok adalah perubahan pada bagian yang dipakai bersama. Kepala klasifikasi S5 harus melayani $bold(z)_F$ di dalam FOV dan $bold(z)_L$ di luar FOV, dua sebaran fitur yang berbeda. Kelas besar memiliki cukup contoh di kedua wilayah, sedangkan _barrier_ dengan 59.610 titik latih (0,34%) mudah terdesak ke kelas tetangganya.

Penjelasan ini masih berupa hipotesis. Cara mengujinya cukup murah: memisahkan kepala klasifikasi untuk kedua wilayah, atau membekukan _encoder_ S3 lalu hanya melatih cabang kamera dan gerbang. Apabila hipotesis ini benar, _barrier_ di luar FOV akan kembali ke tingkat S3 tanpa menghilangkan keuntungan pada _mud_.

Penggunaan _loss_ multimodal pada S6 tidak memperbaiki keadaan. Pada S6, mIoU validasi di _epoch_ awal lebih berfluktuasi, dan pada satu _seed_ hal itu membuat _checkpoint_ yang terpilih kurang baik. Dua _seed_ yang konvergen menghasilkan mIoU yang setara dengan S5, sehingga tidak ada bukti bahwa kelima komponen itu menambah sesuatu.

== Implikasi praktis

Pilihan model bergantung pada kegunaannya. Untuk pemetaan ke segala arah, S3 adalah pilihan terbaik karena paling kuat, tidak memerlukan kamera, dan berjalan 68 ms per _scan_. Untuk menilai jalur di depan robot, S5 layak dipertimbangkan karena OA di dalam FOV lebih tinggi dan lumpur lebih sering terdeteksi. Tidak satu pun dari keduanya cukup andal untuk keputusan keselamatan pada permukaan basah, karena lebih dari separuh titik _mud_ dan _puddle_ masih dianggap _grass_. Kesalahan ini berisiko karena permukaan yang sulit dilalui dilaporkan sebagai permukaan yang tampak aman.

Untuk penelitian berikutnya, mIoU sebaiknya dilaporkan bersama jumlah titik per kelas dan setidaknya satu ukuran yang tidak didominasi kelas langka. Dalam penelitian ini, satu kelas dengan 4.256 titik menyumbang lebih dari separuh selisih antara dua model teratas.

== Kedudukan terhadap hasil terpublikasi

SalsaNext terpublikasi mencapai 0,431 pada RELLIS-3D @jiang2021rellis, lebih tinggi daripada S7 (0,281) dan S3 (0,366). Angka tersebut tidak dapat dibandingkan langsung. Penelitian acuan memakai LiDAR Ouster 64 kanal dengan 7.800 _scan_ latih dan 3.343 _scan_ uji, sedangkan penelitian ini memakai Velodyne 32 kanal dengan 900 _frame_ latih dan 375 _frame_ uji. Perbandingan yang sah dalam laporan ini adalah perbandingan antarskenario.

== Kelebihan dan keterbatasan

Kekuatan penelitian ini terletak pada kendali percobaan. Semua skenario memakai titik yang sama, _checkpoint_ dan pascaproses dipilih tanpa melihat data uji, setiap angka utama disertai sebaran, dan temuan utama diperiksa ulang pada pelatihan replikasi. Keterbatasannya adalah sebagai berikut.

- *Sedikit sekuens uji.* Tiga sekuens tidak cukup untuk menyimpulkan performa di lokasi baru. Sekuens 00000 dan 00002 juga muncul di data latih, sedangkan 00000 dan 00001 muncul di data validasi, sehingga angkanya mungkin terlalu optimistis.
- *Resep pelatihan tidak sama persis.* Model per titik dan model berkonteks berbeda dalam _loss_, augmentasi, dan jadwal, seperti dibahas di atas.
- *Validasi tanpa empat kelas.* Pemilihan _checkpoint_ tidak dapat melihat _pole_, _water_, _vehicle_, dan _fence_.
- *Pemilihan frame tidak acak.* Kuota kelas langka juga berlaku pada data uji, sehingga sebaran kelasnya tidak sama dengan sebaran di lapangan.
- *Analisis lanjutan memakai satu seed.* Analisis batas kelas, label, dan kemiripan dihitung pada _seed_ 0. Untuk S5, bobotnya berasal dari replikasi karena bobot asli tertimpa.
- *Data uji pernah dilihat sebelumnya.* Eksplorasi data mencakup _frame_ uji, dan ablasi awal yang mendahului rancangan delapan skenario ikut melaporkan nilai uji. Rancangan skenario karena itu tidak sepenuhnya buta terhadap data uji.
- *Tiga seed.* Simpangan baku dari tiga nilai hanyalah perkiraan kasar.

= Kesimpulan <kesimpulan>

Penelitian ini membandingkan delapan skenario segmentasi semantik LiDAR pada RELLIS-3D dalam satu lingkungan eksperimen. Ada empat kesimpulan. Pertama, fitur per titik mencapai batas di sekitar 0,18 mIoU, apa pun modelnya. Kedua, model yang mempelajari konteks spasial menggandakan angka tersebut, dan Point U-Net yang hanya memakai LiDAR menjadi model terbaik dengan mIoU uji 0,366 ± 0,007. Ketiga, fusi kamera tidak menaikkan mIoU 14 kelas, tetapi unggul pada kelas yang cukup sering muncul dan menaikkan IoU lumpur di dalam FOV lebih dari dua kali lipat. Kerugiannya terpusat pada empat kelas yang mencakup 0,15% titik uji. Keempat, kesepakatan label LiDAR dan kamera hanya 80,6% dan jauh lebih rendah pada beberapa kelas yang sulit, sehingga perbaikan model saja kemungkinan tidak akan cukup.

Kontribusi utamanya adalah perbandingan terkendali yang menunjukkan bahwa nilai fusi bergantung pada cara mengukurnya, beserta penelusuran letak kerugiannya. Temuan ini dibatasi oleh jumlah sekuens uji, resep pelatihan yang tidak sepenuhnya seragam, dan label hasil transfer.

Langkah berikutnya, menurut urutan prioritas, adalah:

+ Menguji kepala klasifikasi terpisah atau _encoder_ LiDAR yang dibekukan, untuk mempertahankan kelas langka saat fusi.
+ Melatih PointMLPNet dengan _loss_ dan augmentasi yang sama seperti S3, agar sumbangan konteks spasial terukur tanpa campuran.
+ Membersihkan atau membobot ulang label pada kelas dengan kesepakatan rendah, seperti _mud_ dan _log_, dengan bantuan label kamera.
+ Memakai seluruh _frame_ latih dan validasi silang antarsekuens, agar perkiraan performa di lokasi baru lebih dapat dipercaya.

#heading(numbering: none, level: 1)[Pernyataan kontribusi penulis]

*Benedictus Ryu Gunawan:* pemodelan dan pelatihan. *Firdaus Mangkona:* penerapan aplikasi Streamlit dan dokumentasi. *Hilal Tsabitul Azmi Arba’i:* evaluasi skenario. *Rasya Arya Ramadhan:* eksplorasi data dan rekayasa fitur. *Muhammad Irzam Hafis Fabiansyah:* integrasi dan arsitektur.

#heading(numbering: none, level: 1)[Ketersediaan data dan kode]

RELLIS-3D tersedia di #link("https://github.com/unmannedlab/RELLIS-3D") dengan lisensi CC BY-NC-SA 3.0. Kode penelitian berada di #link("https://github.com/Final-Project-RKA/LIDAR-RELLIS"), dan aplikasi penjelajah hasil di #link("https://lidar-rellis-3d.streamlit.app/").

#heading(numbering: none, level: 1)[Pernyataan penggunaan AI generatif]

Selama penyusunan naskah ini, penulis menggunakan _Generative AI_ untuk merapikan draf teks, menulis kode pembuat diagram dan grafik, membantu analisis lanjutan atas hasil percobaan, serta memeriksa kesesuaian angka dengan berkas hasil. Grafik dibuat dari berkas hasil percobaan, dan diagram arsitektur digambar mengikuti kode model. Tidak ada data atau angka hasil yang dikarang oleh AI generatif, dan tidak ada gambar yang dibuat dengan _Generative AI_. Setelah menggunakan alat tersebut, penulis meninjau dan menyunting isi naskah sesuai kebutuhan dan bertanggung jawab penuh atas isinya.

#[
  #set text(size: 8.8pt)
  #set par(leading: 0.5em, first-line-indent: 0pt)
  #bibliography("references.bib", title: "Daftar pustaka", style: "elsevier-with-titles")
]

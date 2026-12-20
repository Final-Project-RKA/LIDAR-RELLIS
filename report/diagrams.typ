// Diagram alir vektor. Simbol mengikuti ISO 5807: pil = awal/akhir, jajar genjang = data,
// persegi = proses, belah ketupat = keputusan, silinder = penyimpanan.
#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge, shapes
#let ff = "Liberation Sans"
#let t(body, size: 7.8pt) = { set par(justify: false); text(font: ff, size: size, body) }
#let ket(body) = text(size: 6.9pt, body)
// Hanya hitam, putih, dan abu-abu: muda = jalur LiDAR atau langkah utama, tua = jalur kamera atau data uji.
#let ink = black
#let muda = luma(232)
#let tua = luma(200)
#let grey = white
#let st = 0.6pt + ink
#let proc(p, b, w: 30mm, h: 10mm, fill: white, name: none, ..a) = node(p, t(align(center, b)), width: w, height: h, shape: shapes.rect, stroke: st, fill: fill, name: name, inset: 3pt, ..a)
#let data(p, b, w: 32mm, h: 10mm, fill: grey, name: none, ..a) = node(p, t(align(center, b)), width: w, height: h, shape: shapes.parallelogram.with(angle: 14deg), stroke: st, fill: fill, name: name, inset: 2pt, ..a)
#let term(p, b, w: 26mm, h: 7.5mm, name: none, ..a) = node(p, t(align(center, strong(b))), width: w, height: h, shape: shapes.pill, stroke: st, fill: white, name: name, inset: 3pt, ..a)
#let dec(p, b, w: 32mm, h: 15mm, name: none, ..a) = node(p, t(align(center, b)), width: w, height: h, shape: shapes.diamond, stroke: st, fill: white, name: name, inset: 0pt, ..a)
#let store(p, b, w: 28mm, h: 12mm, fill: grey, name: none, ..a) = node(p, t(align(center, b)), width: w, height: h, shape: shapes.cylinder, stroke: st, fill: fill, name: name, inset: 3pt, ..a)
#let op(p, b, name: none, ..a) = node(p, t(b, size: 9pt), width: 6.5mm, height: 6.5mm, shape: shapes.circle, stroke: st, fill: white, name: name, inset: 0pt, ..a)
#let ln(..a) = edge(..a, "-|>", stroke: st, mark-scale: 70%)
#let dash(..a) = edge(..a, "-|>", stroke: (paint: ink, thickness: 0.6pt, dash: "dashed"), mark-scale: 70%)
#let lab(b) = box(fill: white, inset: 1.5pt, t(b, size: 6.4pt))
#let group(nodes, b, fill: none, ..a) = node(enclose: nodes, t(strong(b), size: 6.8pt), stroke: (paint: ink, thickness: 0.5pt, dash: "dashed"), fill: fill, inset: 7pt, corner-radius: 2pt, snap: false, ..a)
#let dg(..a) = diagram(spacing: (9mm, 7mm), edge-corner-radius: 1.5pt, ..a)

#let alur = dg(spacing: (9mm, 10mm),
  term((0, 0), [Mulai], name: <a>),
  data((1, 0), [RELLIS-3D\ #ket[5.950 frame berpasangan]], w: 38mm, name: <b>),
  proc((2, 0), [Audit data dan EDA\ #ket[keutuhan, kalibrasi, kelas]], w: 38mm, name: <c>),
  proc((2, 1), [Pemilihan frame terstratifikasi\ #ket[900 latih, 225 validasi, 375 uji]], w: 39mm, name: <d>),
  proc((1, 1), [Praproses dan ekstraksi fitur\ #ket[11 fitur LiDAR, 4 fitur kamera]], w: 38mm, name: <e>),
  store((0, 1), [Cache titik bersama\ #ket[masukan semua skenario]], w: 36mm, name: <f>),
  proc((0, 3), [Pelatihan skenario Si\ #ket[seed 0, 1, dan 2]], w: 36mm, fill: muda, name: <g>),
  proc((1, 3), [Pemilihan checkpoint dan\ pascaproses #ket[(hanya validasi)]], w: 38mm, name: <h>),
  proc((2, 3), [Evaluasi data uji\ #ket[360° dan di dalam FOV]], w: 38mm, name: <i>),
  dec((2, 4), [Semua\ skenario\ selesai?], name: <j>),
  proc((1, 4), [Perbandingan berpasangan\ #ket[bootstrap frame dan blok, Holm]], w: 38mm, name: <k>),
  proc((0, 4), [Analisis galat, label,\ dan interpretabilitas], w: 36mm, name: <l>),
  store((0, 5), [Artefak eksperimen\ #ket[metrik, prediksi, gambar]], w: 36mm, name: <m>),
  proc((1, 5), [Aplikasi Streamlit\ #ket[penjelajah hasil]], w: 38mm, name: <n>),
  term((2, 5), [Selesai], name: <o>),
  ln(<a>, <b>), ln(<b>, <c>), ln(<c>, <d>), ln(<d>, <e>), ln(<e>, <f>), ln(<f>, <g>), ln(<g>, <h>), ln(<h>, <i>), ln(<i>, <j>),
  ln(<j>, <k>), node((1.53, 3.72), t(size: 6.4pt)[ya], inset: 0pt, stroke: none),
  edge(<j.east>, (3, 4), (3, 2), (0, 2), stroke: st), node((1.45, 2), lab[tidak, lanjut ke skenario berikutnya], inset: 0pt, stroke: none),
  ln(<k>, <l>), ln(<l>, <m>), ln(<m>, <n>), ln(<n>, <o>),
)

#let praproses = dg(spacing: (6mm, 10mm),
  data((0, 0), [Scan Velodyne\ #ket[x, y, z, intensitas]], w: 34mm, fill: muda, name: <a>),
  data((1, 0), [Label titik mentah\ #ket[20 ID]], w: 36mm, name: <b>),
  data((2, 0), [Kalibrasi\ #ket[T, K, distorsi]], w: 34mm, name: <c>),
  data((3, 0), [Citra Basler\ #ket[1920 × 1200]], w: 34mm, fill: tua, name: <d>),
  proc((0.5, 1), [Penyaringan titik\ #ket[jarak 1 s.d. 50 m, buang void, 14 kelas]], w: 52mm, name: <e>),
  proc((0.5, 2), [Voxelisasi 0,08 m\ #ket[satu titik pertama per voxel]], w: 52mm, name: <f>),
  proc((0, 3), [Fitur geometri\ #ket[8 kolom]], w: 30mm, fill: muda, name: <g>),
  proc((1, 3), [Konteks lokal\ #ket[grid XY 0,5 m, 3 kolom]], w: 34mm, fill: muda, name: <h>),
  proc((2, 2), [Proyeksi titik ke piksel\ #ket[Brown-Conrady, uji FOV]], w: 36mm, name: <i>),
  proc((3, 2), [Normalisasi eksposur\ #ket[persentil 2 s.d. 98 per frame]], w: 38mm, fill: tua, name: <j>),
  proc((2.5, 3), [Pengambilan warna RGB + penanda FOV\ #ket[4 kolom]], w: 54mm, fill: tua, name: <k>),
  proc((1.5, 4), [Standardisasi z-score\ #ket[statistik dari data latih; RGB dinolkan di luar FOV]], w: 64mm, name: <l>),
  store((1.5, 5.45), [Cache bersama\ #ket[15 fitur, label, xyz, (u, v)]], w: 44mm, h: 11mm, name: <m>),
  ln(<a.south>, (0, 0.5), (0.5, 0.5), <e.north>), edge(<b.south>, (1, 0.5), (0.5, 0.5), stroke: st),
  ln(<e>, <f>), ln(<f>, (0.5, 2.5), (0, 2.5), <g>), ln(<f>, (0.5, 2.5), (1, 2.5), <h>), ln(<f>, <i>), ln(<c>, <i>), ln(<d>, <j>),
  ln(<i.south>, (2, 2.5), (2.5, 2.5), <k.north>), edge(<j.south>, (3, 2.5), (2.5, 2.5), stroke: st),
  ln(<g.south>, (0, 4), <l.west>), ln(<h.south>, (1, 3.52), (1.5, 3.52), <l.north>), edge(<k.south>, (2.5, 3.52), (1.5, 3.52), stroke: st), ln(<l>, <m>),
)

#let evaluasi = dg(spacing: (9mm, 10mm),
  store((0, 0), [Data latih\ #ket[900 frame]], w: 28mm, name: <a>),
  store((1, 0), [Data validasi\ #ket[225 frame]], w: 28mm, name: <b>),
  store((2, 0), [Data uji\ #ket[375 frame]], w: 28mm, fill: tua, name: <c>),
  proc((0, 1), [Latih satu epoch\ #ket[bobot model]], w: 34mm, name: <d>),
  proc((1, 1), [Hitung mIoU validasi\ #ket[simpan bobot terbaik]], w: 36mm, name: <e>),
  dec((1, 2), [Anggaran atau\ patience habis?], w: 38mm, h: 15mm, name: <f>),
  proc((1, 3), [Pilih pascaproses dan suhu\ #ket[kNN-5, kNN-9, TTA; temperature scaling]], w: 48mm, name: <g>),
  proc((2, 3), [Evaluasi data uji\ #ket[konfigurasi pilihan validasi]], w: 42mm, fill: tua, name: <h>),
  proc((2, 4), [Matriks kebingungan per frame\ #ket[3 seed, 360° dan di dalam FOV]], w: 46mm, name: <i>),
  proc((1, 4), [Bootstrap berpasangan 2.000 kali\ #ket[frame dan blok sekuens, koreksi Holm]], w: 48mm, name: <j>),
  proc((0, 4), [Simpulan\ perbandingan], w: 30mm, name: <k>),
  ln(<a>, <d>), ln(<b>, <e>), ln(<d>, <e>), ln(<e>, <f>), ln(<f.west>, (0, 2), <d.south>, label: lab[tidak], label-side: center, label-pos: 0.2), ln(<f>, <g>, label: t(size: 6.4pt)[ya], label-side: left), ln(<g>, <h>), ln(<c>, <h>), ln(<h>, <i>), ln(<i>, <j>), ln(<j>, <k>),
)

#let webapp = dg(spacing: (7mm, 1mm),
  store((0, 0), [output/\ #ket[metrik, prediksi, gambar]], w: 34mm, name: <a>),
  store((0, 2), [Titik uji dan citra\ #ket[hasil ekspor]], w: 34mm, name: <b>),
  proc((1, 1), [Lapisan data\ #ket[hanya membaca, dengan cache]], w: 40mm, name: <c>),
  proc((2, 1), [Enam halaman Streamlit\ #ket[ringkasan, satu skenario, perbandingan,\ frame uji, label dan sensor, scan 3D]], w: 50mm, h: 14mm, fill: muda, name: <d>),
  term((3, 1), [Peramban], w: 22mm, name: <e>),
  ln((0, 0), (0.5, 0), (0.5, 1), <c.west>), edge((0, 2), (0.5, 2), (0.5, 1), stroke: st), ln(<c>, <d>), ln(<d>, <e>),
)

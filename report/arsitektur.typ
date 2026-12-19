// Diagram arsitektur bergaya Gambar 1 dan 2 pada "Attention Is All You Need":
// alur dari bawah ke atas, kotak membulat berwarna pastel, wadah abu-abu dengan pengali N×.
#import "@preview/cetz:0.3.4": canvas, draw
#let ff = "Liberation Sans"
#let ink = rgb("#1b1b1b")
#let kuning = rgb("#F3F5C4") // jumlah dan normalisasi
#let jingga = rgb("#FFE2BB") // agregasi tetangga, gerbang
#let biru = rgb("#C9E9F6") // lapisan linear dan MLP
#let ungu = rgb("#DCDFF0") // kepala klasifikasi
#let hijau = rgb("#CDE8D0") // aktivasi dan pemilihan
#let merah = rgb("#FBE0E1") // masukan dan penyusunan fitur
#let abu = rgb("#F4F4F4")
#let st = 0.8pt + ink
#let T(b, s: 9.2pt) = text(font: ff, size: s, fill: ink, b)
#let K(b) = text(font: ff, size: 7.8pt, fill: luma(80), b)

#let kotak(x, y, b, w: 3.8, h: 0.8, fill: white) = {
  draw.rect((x - w / 2, y - h / 2), (x + w / 2, y + h / 2), radius: 0.13, stroke: st, fill: fill)
  draw.content((x, y), { set par(leading: 0.4em, justify: false); align(center, T(b)) })
}
#let wadah(x0, y0, x1, y1) = draw.rect((x0, y0), (x1, y1), radius: 0.35, stroke: st, fill: abu)
#let tulis(x, y, b, anchor: "center") = draw.content((x, y), anchor: anchor, { set par(leading: 0.45em, justify: false); align(if anchor == "west" { left } else if anchor == "east" { right } else { center }, T(b)) })
#let bulat(x, y, b) = { draw.circle((x, y), radius: 0.3, stroke: st, fill: white); draw.content((x, y), T(b, s: 12pt)) }
// Garis siku dengan sudut membulat; panah di ujung.
#let alir(..p, r: 0.25, putus: false, panah: true) = {
  let p = p.pos()
  let s = (paint: ink, thickness: 0.8pt, dash: if putus { "dashed" } else { none })
  let ke(a, b, d) = { let n = calc.sqrt(calc.pow(b.at(0) - a.at(0), 2) + calc.pow(b.at(1) - a.at(1), 2)); (a.at(0) + (b.at(0) - a.at(0)) * d / n, a.at(1) + (b.at(1) - a.at(1)) * d / n) }
  let awal = p.at(0)
  for i in range(1, p.len()) {
    if i == p.len() - 1 {
      draw.line(awal, p.at(i), stroke: s, mark: if panah { (end: "stealth", fill: ink, scale: 0.75, stroke: (dash: none, thickness: 0.4pt)) } else { none })
    } else {
      let a = ke(p.at(i), p.at(i - 1), r)
      let b = ke(p.at(i), p.at(i + 1), r)
      draw.line(awal, a, stroke: s)
      draw.bezier(a, b, p.at(i), stroke: s)
      awal = b
    }
  }
}
#let titik(x, y) = draw.circle((x, y), radius: 0.05, fill: ink, stroke: none)

#let unet = canvas(length: 1cm, {
  let e = 0
  let d = 8.8
  wadah(-2.4, 3.35, 2.4, 8.0)
  wadah(d - 2.4, 1.95, d + 2.4, 5.85)
  tulis(-2.65, 5.7, text(size: 12pt)[3×], anchor: "east")
  tulis(d + 2.65, 3.9, text(size: 12pt)[3×], anchor: "west")
  tulis(e, 0, [11 fitur LiDAR\ #K[N titik, voxel 0,08 m]])
  kotak(e, 1.35, [Linear], fill: merah)
  kotak(e, 2.5, [LocalAgg], fill: jingga)
  kotak(e, 4.95, [Max-pool voxel], fill: kuning)
  kotak(e, 6.1, [Linear], fill: biru)
  kotak(e, 7.25, [LocalAgg #sym.space.nobreak 2×], fill: jingga)
  alir((e, 0.42), (e, 0.95)); alir((e, 1.75), (e, 2.1)); alir((e, 2.9), (e, 4.55)); alir((e, 5.35), (e, 5.7)); alir((e, 6.5), (e, 6.85))
  alir((e, 7.65), (e, 8.65), (3.2, 8.65), (3.2, 1.25), (d, 1.25), (d, 2.4))
  // koneksi pintas, dengan celah pada persilangan
  titik(e, 3.95)
  alir((e, 3.95), (3.0, 3.95), putus: true, panah: false)
  alir((3.4, 3.95), (d - 1.9, 3.95), putus: true)
  tulis(4.85, 4.25, K[koneksi pintas])
  tulis(3.45, 7.4, K[keluaran _encoder_\ 256 kanal], anchor: "west")
  kotak(d, 2.8, [Sebar ke voxel asal], fill: kuning)
  kotak(d, 3.95, [Gabung], fill: merah)
  kotak(d, 5.1, [Linear], fill: biru)
  kotak(d, 6.75, [LocalAgg], fill: jingga)
  kotak(d, 8.25, [Linear], fill: ungu)
  tulis(d, 9.55, [14 logit per titik])
  alir((d, 3.2), (d, 3.55)); alir((d, 4.35), (d, 4.7)); alir((d, 5.5), (d, 6.35)); alir((d, 7.15), (d, 7.85)); alir((d, 8.65), (d, 9.3))
  tulis(d + 0.15, 7.5, K[z#sub[L], 96 kanal], anchor: "west")
  tulis(e, 9.1, strong[Encoder]); tulis(d + 3.3, 6.75, strong[Decoder])
})

#let localagg = canvas(length: 1cm, {
  wadah(-2.9, 0.85, 2.4, 7.2)
  tulis(0, 8.85, strong[(a) Blok LocalAgg])
  tulis(-1, 0, [Fitur f]); tulis(1, 0, [Posisi p])
  kotak(0, 2.0, [Fitur relatif], fill: merah)
  for k in (2, 1) { draw.rect((-1.9 + 0.12 * k, 2.8 + 0.12 * k), (1.9 + 0.12 * k, 3.6 + 0.12 * k), radius: 0.13, stroke: 0.6pt + luma(130), fill: biru) }
  kotak(0, 3.2, [MLP], fill: biru)
  tulis(2.65, 3.4, [16×], anchor: "west")
  kotak(0, 4.55, [Maksimum], fill: jingga)
  kotak(0, 5.6, [Jumlah & LayerNorm], fill: kuning)
  kotak(0, 6.65, [GELU], fill: hijau)
  alir((-1, 0.28), (-1, 1.6)); alir((1, 0.28), (1, 1.6)); alir((0, 2.4), (0, 2.8)); alir((0, 3.84), (0, 4.15)); alir((0, 4.95), (0, 5.2)); alir((0, 6.0), (0, 6.25)); alir((0, 7.05), (0, 7.85))
  titik(-1, 1.2)
  alir((-1, 1.2), (-2.45, 1.2), (-2.45, 5.6), (-1.9, 5.6))
  tulis(0, 8.15, [Fitur baru f′])
  let c = 8.6
  tulis(c, 8.85, strong[(b) Fitur relatif dan MLP untuk satu tetangga])
  for (x, b) in ((-2.6, [f#sub[j]]), (-1.0, [f#sub[i]]), (1.0, [p#sub[j]]), (2.6, [p#sub[i]])) { tulis(c + x, 0, b); alir((c + x, 0.28), (c + x, 0.9)) }
  kotak(c - 1.8, 1.3, [Selisih], w: 2.9, fill: merah)
  kotak(c + 1.8, 1.3, [Selisih], w: 2.9, fill: merah)
  kotak(c + 1.8, 2.55, [Bagi skala s], w: 2.9, fill: merah)
  kotak(c, 3.8, [Gabung], w: 6.5, fill: merah)
  kotak(c, 4.9, [Linear], fill: biru)
  kotak(c, 6.0, [GELU], fill: hijau)
  kotak(c, 7.1, [Linear], fill: biru)
  alir((c - 1.8, 1.7), (c - 1.8, 3.4)); alir((c + 1.8, 1.7), (c + 1.8, 2.15)); alir((c + 1.8, 2.95), (c + 1.8, 3.4))
  alir((c, 4.2), (c, 4.5)); alir((c, 5.3), (c, 5.6)); alir((c, 6.4), (c, 6.7)); alir((c, 7.5), (c, 7.95)); tulis(c, 8.2, K[ke Maksimum])
})

#let fusi = canvas(length: 1cm, {
  let k = 6.4
  wadah(-2.4, 0.95, 2.4, 4.75)
  wadah(k - 2.4, 0.95, k + 2.4, 4.75)
  tulis(-2.65, 2.85, strong[LiDAR], anchor: "east"); tulis(k + 2.65, 4.1, strong[Kamera], anchor: "west")
  tulis(0, 0, [11 fitur LiDAR\ #K[semua titik]]); tulis(k, 0, [Citra RGB\ #K[960 × 600]])
  kotak(0, 2.85, [Point U-Net\ #K[tanpa kepala klasifikasi]], h: 1.3, w: 4.0, fill: jingga)
  kotak(k, 1.7, [ResNet-34 beku], fill: luma(222))
  kotak(k, 2.85, [Sampel bilinear], fill: merah)
  kotak(k, 4.0, [MLP], fill: biru)
  tulis(k + 2.95, 2.85, [(u, v)], anchor: "west")
  alir((k + 2.9, 2.85), (k + 1.9, 2.85))
  alir((0, 0.42), (0, 2.2)); alir((k, 0.42), (k, 1.3)); alir((k, 2.1), (k, 2.45)); alir((k, 3.25), (k, 3.6))
  alir((0, 3.5), (0, 6.2)); alir((k, 4.4), (k, 6.2))
  tulis(0.15, 5.15, [z#sub[L]], anchor: "west"); tulis(k + 0.15, 5.15, [z#sub[C]], anchor: "west")
  kotak(k / 2, 6.6, [Gerbang fusi], w: k + 1.6, fill: jingga)
  kotak(k / 2, 7.9, [Pilih menurut FOV], fill: hijau)
  kotak(k / 2, 9.2, [Linear], fill: ungu)
  tulis(k / 2, 10.45, [14 logit per titik])
  alir((k / 2, 7.0), (k / 2, 7.5)); alir((k / 2, 8.3), (k / 2, 8.8)); alir((k / 2, 9.6), (k / 2, 10.2))
  tulis(k / 2 + 0.15, 8.55, [z#sub[F]], anchor: "west")
  titik(0, 5.6)
  alir((0, 5.6), (-1.7, 5.6), (-1.7, 7.9), (k / 2 - 1.9, 7.9), putus: true)
  tulis(-1.5, 8.2, K[titik di luar FOV], anchor: "west")
})

#let gerbang = canvas(length: 1cm, {
  let k = 7.0
  let m = k / 2
  tulis(0, 0, [z#sub[L]]); tulis(k, 0, [z#sub[C]])
  kotak(m, 1.3, [Gabung], w: 3.2, fill: merah)
  kotak(m, 2.5, [Linear], w: 3.2, fill: biru)
  kotak(m, 3.7, [Sigmoid], w: 3.2, fill: hijau)
  kotak(k, 2.5, [Linear W], w: 2.6, fill: biru)
  bulat(0, 5.0, [×]); bulat(k, 5.0, [×]); bulat(m, 6.3, [+])
  alir((0, 0.28), (0, 4.7)); alir((k, 0.28), (k, 2.1)); alir((k, 2.9), (k, 4.7))
  titik(0, 1.3); titik(k, 1.3)
  alir((0, 1.3), (m - 1.6, 1.3)); alir((k, 1.3), (m + 1.6, 1.3))
  alir((m, 1.7), (m, 2.1)); alir((m, 2.9), (m, 3.3))
  alir((m, 4.1), (m, 5.0), (0.3, 5.0)); alir((m, 4.1), (m, 5.0), (k - 0.3, 5.0))
  tulis(m / 2, 5.25, [g]); tulis(m + m / 2, 5.25, [1 − g])
  alir((0, 5.3), (0, 6.3), (m - 0.3, 6.3)); alir((k, 5.3), (k, 6.3), (m + 0.3, 6.3))
  alir((m, 6.6), (m, 7.2)); tulis(m, 7.5, [z#sub[F] untuk titik di dalam FOV])
})

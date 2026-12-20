// Diagram arsitektur bergaya Gambar 2 dan 3 pada "Deep Residual Learning for Image Recognition":
// alur dari atas ke bawah, satu kotak per lapisan bertuliskan "jenis, kanal", koneksi pintas melengkung.
// Hanya hitam, putih, dan abu-abu. Isi mengikuti src/harness/models.py dan src/model.py.
#import "@preview/cetz:0.3.4": canvas, draw
#let ff = "Liberation Sans"
#let ink = black
#let st = 0.7pt + ink
#let T(b, s: 8.6pt) = text(font: ff, size: s, fill: ink, b)
#let K(b) = text(font: ff, size: 7.8pt, fill: ink, b)
#let H = 0.54 // tinggi kotak

#let kotak(x, y, b, w: 4.2, h: H, fill: white) = {
  draw.rect((x - w / 2, y - h / 2), (x + w / 2, y + h / 2), stroke: st, fill: fill)
  draw.content((x, y), T(b))
}
#let tulis(x, y, b, anchor: "center") = draw.content((x, y), anchor: anchor, { set par(leading: 0.45em, justify: false); align(if anchor == "west" { left } else if anchor == "east" { right } else { center }, T(b)) })
#let tanda = (end: "stealth", fill: ink, scale: 0.6, stroke: (dash: none, thickness: 0.4pt))
#let pen(putus) = (paint: ink, thickness: 0.7pt, dash: if putus { "dashed" } else { none })
#let alir(..p, putus: false, panah: true) = draw.line(..p, stroke: pen(putus), mark: if panah { tanda } else { none })
#let bulat(x, y, b) = { draw.circle((x, y), radius: 0.24, stroke: st, fill: white); draw.content((x, y), T(b, s: 11pt)) }
// Koneksi pintas: keluar dari (x, y0), melengkung sejauh b di sisi s (1 kanan, -1 kiri), masuk ke (x1, y1).
#let pintas(x, y0, y1, e: 2.1, b: 1.5, s: 1, x1: none, putus: false) = {
  let xe = x + s * e
  let xt = if x1 == none { x } else { x1 }
  draw.line((x, y0), (xe, y0), stroke: pen(putus))
  draw.bezier((xe, y0), (xe, y1), (xe + s * b, y0), (xe + s * b, y1), stroke: pen(putus))
  draw.line((xe, y1), (xt, y1), stroke: pen(putus), mark: tanda)
}

#let unet = canvas(length: 1cm, {
  let d = 0.93 // jarak antarbaris
  let g = (white, luma(238), luma(218), luma(194))
  let y(i) = -i * d
  // (teks, tingkat, residual)
  let baris = (
    ([linear, 64], 0, false), ([LocalAgg, 64], 0, true),
    ([max-pool, voxel 0,32 m], 1, false), ([linear, 128], 1, false), ([LocalAgg, 128], 1, true), ([LocalAgg, 128], 1, true),
    ([max-pool, voxel 1,0 m], 2, false), ([linear, 192], 2, false), ([LocalAgg, 192], 2, true), ([LocalAgg, 192], 2, true),
    ([max-pool, voxel 3,0 m], 3, false), ([linear, 256], 3, false), ([LocalAgg, 256], 3, true), ([LocalAgg, 256], 3, true),
    ([sebar dan gabung, 448], 2, false), ([linear, 192], 2, false),
    ([sebar dan gabung, 320], 1, false), ([linear, 128], 1, false),
    ([sebar dan gabung, 192], 0, false), ([linear, 96], 0, false), ([LocalAgg, 96], 0, true),
    ([linear, 14], 0, false),
  )
  tulis(0, y(-0.85), [11 fitur LiDAR per titik])
  alir((0, y(-0.85) - 0.2), (0, y(0) + H / 2))
  for (i, (b, t, r)) in baris.enumerate() {
    kotak(0, y(i), b, fill: g.at(t))
    if i > 0 { alir((0, y(i - 1) - H / 2), (0, y(i) + H / 2)) }
    if r { pintas(0, y(i) + H / 2 + 0.11, y(i) - H / 2 - 0.1, b: 0.75) }
  }
  let n = baris.len() - 1
  alir((0, y(n) - H / 2), (0, y(n + 0.8) + 0.2))
  tulis(0, y(n + 0.8), [logit 14 kelas per titik])
  // koneksi pintas antartingkat
  for (a, z, b) in ((9, 14, 1.5), (5, 16, 3.0), (1, 18, 4.5)) { pintas(0, y(a) - H / 2 - 0.22, y(z), e: 2.5, b: b, s: -1, x1: -2.1, putus: true) }
  // keterangan tingkat di kanan
  let blok(a, z, b) = { let x = 3.3; draw.line((x, y(a) + 0.27), (x + 0.15, y(a) + 0.27), (x + 0.15, y(z) - 0.27), (x, y(z) - 0.27), stroke: 0.5pt + ink); tulis(x + 0.35, (y(a) + y(z)) / 2, b, anchor: "west") }
  blok(0, 1, [tingkat 0\ voxel 0,08 m]); blok(2, 5, [tingkat 1\ voxel 0,32 m]); blok(6, 9, [tingkat 2\ voxel 1,0 m]); blok(10, 13, [tingkat 3\ voxel 3,0 m])
  blok(14, 15, [kembali ke tingkat 2]); blok(16, 17, [kembali ke tingkat 1]); blok(18, 20, [kembali ke tingkat 0]); tulis(3.65, y(21), [kepala klasifikasi], anchor: "west")
})

#let localagg = canvas(length: 1cm, {
  // (a) blok residual PointMLPNet
  tulis(0, 1.35, strong[(a) PointMLPNet])
  tulis(0, 0.6, [*h*])
  alir((0, 0.38), (0, -0.63))
  kotak(0, -0.9, [linear, 128], w: 3.2)
  alir((0, -1.17), (0, -3.23)); tulis(0.2, -1.95, [BatchNorm, GELU,\ dropout 0,15], anchor: "west")
  kotak(0, -3.5, [linear, 128], w: 3.2)
  alir((0, -3.77), (0, -5.26)); tulis(0.2, -4.35, [BatchNorm], anchor: "west")
  bulat(0, -5.5, [+])
  alir((0, -5.74), (0, -6.9)); tulis(0.2, -6.25, [GELU], anchor: "west")
  pintas(0, 0.0, -5.5, e: 2.1, b: 1.5, x1: 0.24)
  tulis(3.4, -2.5, [*h*\ identitas], anchor: "west")
  tulis(-1.8, -2.2, [F(*h*)], anchor: "east"); tulis(-0.45, -5.5, [F(*h*) + *h*], anchor: "east")
  // (b) blok LocalAgg
  let c = 8.9
  tulis(c, 1.35, strong[(b) LocalAgg])
  tulis(c, 0.6, [*f*#sub[i], dengan *f*#sub[j] dan *p* dari 16 tetangga])
  alir((c, 0.38), (c, -0.63))
  kotak(c, -0.9, [selisih fitur dan posisi, C + 3], w: 4.8)
  alir((c, -1.17), (c, -1.63))
  kotak(c, -1.9, [linear, C], w: 4.8)
  alir((c, -2.17), (c, -3.03)); tulis(c + 0.2, -2.55, [GELU], anchor: "west")
  kotak(c, -3.3, [linear, C], w: 4.8)
  alir((c, -3.57), (c, -4.03))
  kotak(c, -4.3, [maksimum atas 16 tetangga, C], w: 4.8)
  alir((c, -4.57), (c, -5.26))
  bulat(c, -5.5, [+])
  alir((c, -5.74), (c, -6.9)); tulis(c + 0.2, -6.25, [LayerNorm, GELU], anchor: "west")
  pintas(c, 0.0, -5.5, e: 2.4, b: 1.5, x1: c + 0.24)
  tulis(c + 3.75, -2.5, [*f*#sub[i]\ identitas], anchor: "west")
  tulis(c - 0.45, -5.5, [F(*f*#sub[i]) + *f*#sub[i]], anchor: "east")
})

#let fusi = canvas(length: 1cm, {
  let k = 7.2
  let m = k / 2
  tulis(0, 0.55, [11 fitur LiDAR, semua titik]); tulis(k, 0.55, [citra RGB, 960 × 600])
  kotak(0, -2.35, [Point U-Net, 96], h: 3.9)
  alir((0, 0.33), (0, -0.4)); alir((k, 0.33), (k, -0.4))
  let g = luma(225)
  kotak(k, -0.67, [ResNet-34 beku, layer2 dan layer3], w: 5.4, fill: g)
  kotak(k, -1.79, [sampel bilinear di (u, v), 384], w: 5.4, fill: g)
  kotak(k, -2.91, [linear, 192], w: 5.4, fill: g)
  kotak(k, -4.03, [linear, 96], w: 5.4, fill: g)
  for y in (-0.67, -1.79, -2.91) { alir((k, y - H / 2), (k, y - 1.12 + H / 2)) }
  alir((0, -4.3), (0, -5.63)); alir((k, -4.3), (k, -5.63))
  tulis(0.2, -5.2, [*z*#sub[L]], anchor: "west"); tulis(k + 0.2, -5.0, [*z*#sub[C]], anchor: "west")
  kotak(m, -5.9, [gerbang fusi, 96 (titik di dalam FOV)], w: k + 1.6, fill: luma(200))
  alir((m, -6.17), (m, -7.58)); tulis(m + 0.2, -6.6, [*z*#sub[F]], anchor: "west")
  kotak(m, -7.85, [linear, 14])
  alir((m, -8.12), (m, -8.85)); tulis(m, -9.1, [logit 14 kelas per titik])
  pintas(0, -4.75, -7.2, e: 0.95, b: 1.6, s: -1, x1: m, putus: true)
  tulis(-2.35, -5.95, [titik di\ luar FOV], anchor: "east")
})

#let gerbang = canvas(length: 1cm, {
  let k = 8.0
  let m = k / 2
  tulis(0, 0.5, [*z*#sub[L]]); tulis(k, 0.5, [*z*#sub[C]])
  kotak(m, -0.7, [gabung, 192], w: 3.4)
  kotak(m, -1.8, [linear, 96], w: 3.4)
  kotak(k, -1.8, [linear, 96], w: 2.6)
  alir((0, 0.28), (0, -3.76)); alir((k, 0.28), (k, -1.53)); alir((k, -2.07), (k, -3.76))
  alir((0, -0.7), (m - 1.7, -0.7)); alir((k, -0.7), (m + 1.7, -0.7))
  alir((m, -0.97), (m, -1.53))
  draw.line((m, -2.07), (m, -4.0), stroke: st); tulis(m + 0.2, -2.65, [sigmoid], anchor: "west")
  alir((m, -4.0), (0.24, -4.0)); alir((m, -4.0), (k - 0.24, -4.0))
  bulat(0, -4.0, [×]); bulat(k, -4.0, [×])
  tulis(m / 2, -3.75, [*g*]); tulis(m * 1.5, -3.75, [1 − *g*])
  draw.bezier((0, -4.24), (m - 0.24, -5.6), (0, -5.3), (1.2, -5.6), stroke: pen(false), mark: tanda)
  draw.bezier((k, -4.24), (m + 0.24, -5.6), (k, -5.3), (k - 1.2, -5.6), stroke: pen(false), mark: tanda)
  bulat(m, -5.6, [+])
  alir((m, -5.84), (m, -6.6)); tulis(m, -6.85, [*z*#sub[F] untuk titik di dalam FOV])
})

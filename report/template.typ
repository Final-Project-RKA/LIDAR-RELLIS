// Tata letak satu kolom bergaya artikel Elsevier.
#let serif = ("Nimbus Roman", "Liberation Serif")
#let sans = "Liberation Sans"
#let accent = rgb("#0B4F8A")
#let idn(v, d) = str(calc.round(v, digits: d)).split(".").enumerate().map(((i, s)) => if i == 1 { s + "0" * (d - s.len()) } else { s }).join(",") + if d > 0 and not str(calc.round(v, digits: d)).contains(".") { "," + "0" * d } else { "" }
#let num(v, d: 3) = if v == none { [n/a] } else { idn(v, d).replace("-", "−") }
#let pm(a, d: 3) = [#num(a.at(0), d: d) ± #num(a.at(1), d: d)]
#let rb(n) = { let s = str(n); let o = ""; for (i, c) in s.clusters().enumerate() { if i > 0 and calc.rem(s.len() - i, 3) == 0 { o += "." }; o += c }; o }

#let tbl(columns: auto, align: left, size: 8.2pt, header, ..rows) = {
  set text(size: size)
  set par(justify: false, leading: 0.5em, first-line-indent: 0pt)
  table(columns: columns, align: align, stroke: none, inset: (x: 4pt, y: 3.2pt),
    table.hline(stroke: 0.9pt), table.header(..header.map(h => strong(h))), table.hline(stroke: 0.5pt), ..rows, table.hline(stroke: 0.9pt))
}
#let note(b) = block(above: 4pt, text(size: 7.6pt, b))

#let paper(title: none, short: none, short-authors: none, authors: (), affil: none, info: none, abstract: none, body) = {
  set document(title: title, author: authors.map(a => a.name))
  set text(font: serif, size: 10.5pt, lang: "id", region: "ID", hyphenate: true)
  set page(paper: "a4", margin: (x: 22mm, top: 24mm, bottom: 22mm),
    header: context { set text(size: 8pt); set par(spacing: 0pt); set block(spacing: 0pt); if here().page() > 1 { grid(columns: (1fr, auto), emph(short-authors), emph(short)); v(4pt); line(length: 100%, stroke: 0.4pt) } },
    footer: context { set text(size: 8pt); set par(spacing: 0pt); set block(spacing: 0pt); line(length: 100%, stroke: 0.4pt); v(4pt); grid(columns: (1fr, auto), [Kelompok 10, Final Project Data Mining, Desember 2026], [Halaman #counter(page).display() dari #counter(page).final().first()]) })
  set par(justify: true, leading: 0.64em, spacing: 0.64em, first-line-indent: 1.2em)
  set heading(numbering: "1.1.")
  show heading: set text(hyphenate: false)
  show heading.where(level: 1): it => block(above: 1.5em, below: 0.8em, sticky: true, text(size: 12pt, it))
  show heading.where(level: 2): it => block(above: 1.2em, below: 0.65em, sticky: true, text(size: 10.5pt, weight: "regular", style: "italic", it))
  show heading.where(level: 3): it => block(above: 1em, below: 0.6em, sticky: true, text(size: 10.5pt, weight: "regular", style: "italic", it))
  set math.equation(numbering: "(1)")
  show math.equation: set text(font: "New Computer Modern Math")
  show math.equation.where(block: true): set block(above: 0.9em, below: 0.9em)
  set figure(gap: 11pt, placement: none)
  set place(clearance: 1.5em)
  show figure: set block(above: 2em, below: 2em)
  show figure.where(kind: table): set figure.caption(position: top)
  show figure.where(kind: table): set block(breakable: false)
  show figure.caption: it => context { set text(size: 8.6pt); set par(justify: true, leading: 0.5em, first-line-indent: 0pt); set align(left); strong[#it.supplement #it.counter.display(it.numbering).] + h(0.4em) + it.body }
  show figure.where(kind: image): set figure(supplement: [Gambar])
  show figure.where(kind: table): set figure(supplement: [Tabel])
  set ref(supplement: it => if it.func() == heading { [Bagian] } else if it.func() == math.equation { [Persamaan] } else { it.supplement })
  set list(indent: 1em, spacing: 0.55em)
  set enum(indent: 1em, spacing: 0.55em)
  show link: set text(fill: accent)
  show cite: set text(fill: accent)

  set par(first-line-indent: 0pt)
  line(length: 100%, stroke: 0.6pt)
  v(8pt)
  align(left, par(leading: 0.5em, justify: false, text(size: 17pt, hyphenate: false, title)))
  v(6pt)
  text(size: 11.5pt, authors.map(a => box[#a.name#super(a.mark)]).join([, ]))
  v(3pt)
  text(size: 8.6pt, style: "italic", affil)
  v(6pt)
  line(length: 100%, stroke: 0.6pt)
  grid(columns: (42mm, 1fr), column-gutter: 8mm,
    { text(size: 9pt, tracking: 0.12em)[INFO ARTIKEL]; v(-3pt); line(length: 100%, stroke: 0.4pt); set text(size: 8.4pt); set par(justify: false, leading: 0.5em); info },
    { text(size: 9pt, tracking: 0.12em)[ABSTRAK]; v(-3pt); line(length: 100%, stroke: 0.4pt); set text(size: 9.2pt); set par(leading: 0.54em); abstract })
  line(length: 100%, stroke: 0.6pt)
  set par(first-line-indent: 1.2em)
  body
}

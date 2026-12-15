# Analisis Teorema Sumbu Sejajar pada Bandul Fisis (IEEE Conference LaTeX)

Paper IEEE Conference format dalam LaTeX, dikonversi dari dokumen Word asli.

## Struktur Folder

```
paper_bandul_latex/
├── paper.tex              # File LaTeX utama (IEEEtran conference)
├── README.md
└── figures/
    ├── fig3_1.png         # Dashboard posisi poros 0,170 m
    ├── fig3_2.png         # Dashboard posisi poros 0,251 m
    ├── fig3_3.png         # Dashboard posisi poros 0,550 m
    ├── fig4_1.png         # Periode vs posisi poros
    ├── fig4_2.png         # Momen inersia vs d²
    ├── fig4_3.png         # Simpangan sudut vs waktu (RK4)
    ├── fig4_4.png         # Persentase kesalahan
    ├── fig4_5.png         # Surface 3D periode
    ├── fig4_6.png         # Periode MATLAB
    ├── fig4_7.png         # Error MATLAB
    ├── fig4_8.png         # Momen inersia vs posisi
    ├── fig4_9.png         # Sudut vs waktu MATLAB
    ├── fig4_10.png        # Kecepatan sudut MATLAB
    └── fig_scheme.png     # Skema (jika ada)
```

## Cara Compile

```bash
pdflatex paper.tex
pdflatex paper.tex
```

atau:

```bash
latexmk -pdf paper.tex
```

## Catatan

- Template: `IEEEtran` conference class
- Gambar grafik/dashboard diekstrak dari Word
- Persamaan (yang di Word berupa gambar) diganti menjadi equation LaTeX murni
- 14 figure file + paper.tex

# Penyelesaian Integrasi Numerik

Tugas 2: aplikasi web dengan Python dan Streamlit untuk menghitung nilai hampiran integral tentu.

**Aplikasi:** https://integrasi-numerik-hilde.streamlit.app

---

# Penjelasan Kode

## 1. Struktur file

| File | Fungsi |
| --- | --- |
| `app.py` | Tampilan: input, hasil, grafik, tabel |
| `metode.py` | Rumus integrasi numerik |
| `requirements.txt` | Daftar pustaka yang dipasang Streamlit |
| `README.md` | Penjelasan kode (halaman ini) |

## 2. Alur program

1. Pengguna mengisi fungsi, batas a dan b, metode, serta jumlah segmen n atau lebar pias h.
2. `app.py` mengirim isian itu ke `metode.py`.
3. `metode.py` menghitung nilai hampiran integral.
4. `app.py` menampilkan hasil, galat, grafik, dan tabel perhitungan.

## 3. metode.py (bagian perhitungan)

### Membaca fungsi dengan aman
- `buat_fungsi(teks)` mengubah teks seperti `exp(-x^2)` menjadi fungsi yang bisa dihitung.
- `baca_angka(teks)` membaca batas integral, misalnya `pi/2`.
- Program tidak memakai `eval()`, karena pengguna bisa menyisipkan perintah berbahaya.
  Teks diurai dengan modul `ast`, dan hanya operasi matematika terdaftar yang diizinkan.
- Jika f(x) tak terdefinisi di suatu titik evaluasi, program menampilkan pesan kesalahan.

### Metode untuk fungsi
Lebar segmen adalah **h = (b − a) / n**. Untuk metode pada tabel di bawah, `titik_bobot()`
menghasilkan titik x dan bobot w, lalu hasilnya dihitung dengan **I ≈ Σ wᵢ f(xᵢ)**.

| Metode | Rumus | Syarat n |
| --- | --- | --- |
| Segiempat kiri | h (f₀ + f₁ + … + fₙ₋₁) | bebas |
| Segiempat kanan | h (f₁ + f₂ + … + fₙ) | bebas |
| Titik tengah | h Σ f(xᵢ + h/2) | bebas |
| Trapesium | h/2 (f₀ + 2f₁ + … + 2fₙ₋₁ + fₙ) | bebas |
| Simpson 1/3 | h/3 (f₀ + 4f₁ + 2f₂ + … + 4fₙ₋₁ + fₙ) | genap |
| Simpson 3/8 | 3h/8 (f₀ + 3f₁ + 3f₂ + 2f₃ + … + fₙ) | kelipatan 3 |

- `romberg()` menghitung trapesium dengan n = 1, 2, 4, …, lalu memperbaikinya dengan
  ekstrapolasi Richardson: R[i][j] = R[i][j−1] + (R[i][j−1] − R[i−1][j−1]) / (4ʲ − 1).
- `gauss_legendre()` memakai titik t dan bobot khusus pada selang [−1, 1], lalu memetakannya
  ke [a, b] dengan x = (a+b)/2 + (b−a)/2 · t.

### Input lebar pias h
`segmen_dari_h()` menghitung n = (b − a) / h. Jika hasilnya bukan bilangan bulat,
program menampilkan pesan kesalahan.

### Galat teoretis
`batas_galat()` menghitung |E| ≤ C · h^p · (b − a) · M, dengan M = nilai maksimum |turunan ke-k f(x)|
pada [a, b]. Turunan diperoleh dengan SymPy, dan M diperkirakan dari 1001 titik sampel.

| Metode | Galat | Orde |
| --- | --- | --- |
| Segiempat kiri / kanan | ± h/2 (b − a) f′(t) | O(h) |
| Titik tengah | h²/24 (b − a) f″(t) | O(h²) |
| Trapesium | −h²/12 (b − a) f″(t) | O(h²) |
| Simpson 1/3 | −h⁴/180 (b − a) f⁽⁴⁾(t) | O(h⁴) |
| Simpson 3/8 | −h⁴/80 (b − a) f⁽⁴⁾(t) | O(h⁴) |

### Data tabel
`integrasi_data()` selalu menghitung trapesium, karena jarak x boleh tidak sama.
Simpson hanya dipakai jika jarak x seragam. Untuk jumlah segmen ganjil, 3 segmen terakhir
memakai Simpson 3/8 dan sisanya Simpson 1/3.

## 4. app.py (bagian tampilan)

| Bagian kode | Kegunaan |
| --- | --- |
| `st.set_page_config`, `st.title` | Mengatur judul halaman |
| `st.sidebar.radio` | Memilih input fungsi atau data tabel |
| `mode_fungsi()` | Membaca isian, menghitung, dan menampilkan hasil |
| `nilai_acuan()` | Menghitung nilai pembanding dengan `quad` dari SciPy |
| `gambar()` | Menggambar kurva dan bangun hampiran dengan Plotly |
| `mode_data()` | Menampilkan tabel yang bisa diedit dan hasilnya |
| `try ... except` | Menampilkan kesalahan input sebagai pesan yang jelas |

- Galat mutlak = |nilai acuan − hasil hampiran|
- Galat relatif = galat mutlak / |nilai acuan|

## 5. Contoh perhitungan

∫ x² dx dari 0 sampai 3 (nilai eksak 9), n = 6, sehingga h = 0,5.

| x | 0 | 0,5 | 1 | 1,5 | 2 | 2,5 | 3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| f(x) | 0 | 0,25 | 1 | 2,25 | 4 | 6,25 | 9 |

- **Trapesium:** 0,5/2 × [0 + 2(0,25 + 1 + 2,25 + 4 + 6,25) + 9] = **9,125** (galat 0,125)
- **Simpson 1/3:** 0,5/3 × [0 + 4(0,25 + 2,25 + 6,25) + 2(1 + 4) + 9] = **9** (galat 0)

---

## Menjalankan di komputer sendiri

    pip install -r requirements.txt
    streamlit run app.py

## Cara penulisan fungsi
Perkalian memakai `*` (contoh `2*x`), pangkat memakai `^` atau `**`.
Fungsi: sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, exp, ln, log (= ln),
log10, sqrt, abs. Konstanta: pi, e.

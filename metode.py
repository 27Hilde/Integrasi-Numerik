"""
metode.py - Kumpulan metode integrasi numerik (bagian perhitungan).

Dipisahkan dari app.py (bagian tampilan) agar rumus mudah dibaca dan diuji.
Notasi mengikuti materi Integral Numerik:
    a, b : batas bawah dan batas atas integral
    n    : jumlah segmen (pias)
    h    : lebar segmen, h = (b - a) / n
"""
import ast

import numpy as np

# ---------------------------------------------------------------------------
# 1. PEMBACA FUNGSI f(x) YANG AMAN
# ---------------------------------------------------------------------------
# Aplikasi web bisa dipakai siapa saja, sehingga teks dari pengguna TIDAK boleh
# dijalankan dengan eval(). Teks diurai menjadi pohon sintaks (AST), lalu hanya
# operasi matematika yang terdaftar di bawah ini yang diizinkan.
FUNGSI = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan,
    "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
    "exp": np.exp, "ln": np.log, "log": np.log, "log10": np.log10,
    "sqrt": np.sqrt, "abs": np.abs,
}
KONSTANTA = {"pi": np.pi, "e": np.e}
OPERATOR = {
    ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply,
    ast.Div: np.divide, ast.Pow: np.power,
}


def _hitung(simpul, x):
    """Menghitung satu simpul pohon sintaks secara rekursif."""
    # Angka (dijadikan float agar pangkat besar tidak membuat server macet)
    if isinstance(simpul, ast.Constant) and type(simpul.value) in (int, float):
        return float(simpul.value)
    # Variabel x atau konstanta pi / e
    if isinstance(simpul, ast.Name):
        if simpul.id == "x" and x is not None:
            return x
        if simpul.id in KONSTANTA:
            return KONSTANTA[simpul.id]
        raise ValueError(f"Nama '{simpul.id}' tidak dikenal.")
    # Operasi dua bilangan: + - * / **
    if isinstance(simpul, ast.BinOp) and type(simpul.op) in OPERATOR:
        return OPERATOR[type(simpul.op)](_hitung(simpul.left, x),
                                         _hitung(simpul.right, x))
    # Tanda negatif / positif di depan bilangan
    if isinstance(simpul, ast.UnaryOp) and isinstance(simpul.op, (ast.USub, ast.UAdd)):
        nilai = _hitung(simpul.operand, x)
        return -nilai if isinstance(simpul.op, ast.USub) else nilai
    # Pemanggilan fungsi matematika, misalnya sin(x)
    if (isinstance(simpul, ast.Call) and isinstance(simpul.func, ast.Name)
            and simpul.func.id in FUNGSI and len(simpul.args) == 1
            and not simpul.keywords):
        return FUNGSI[simpul.func.id](_hitung(simpul.args[0], x))
    raise ValueError("Ekspresi tidak didukung. Tulis perkalian dengan '*', contoh: 2*x.")


def _urai(teks):
    """Mengubah teks menjadi pohon sintaks. Tanda ^ dianggap pangkat."""
    if len(teks) > 200:
        raise ValueError("Ekspresi terlalu panjang (maksimal 200 karakter).")
    try:
        return ast.parse(teks.strip().replace("^", "**"), mode="eval").body
    except SyntaxError:
        raise ValueError(f"Penulisan '{teks}' salah. Contoh yang benar: 2*x + sin(x)")


def buat_fungsi(teks):
    """Menghasilkan fungsi f(x) dari teks, dan menolak hasil tak hingga / tak terdefinisi."""
    pohon = _urai(teks)

    def f(x, ketat=True):
        # ketat=False dipakai grafik: titik tak terdefinisi dibiarkan kosong
        x = np.asarray(x, dtype=float)
        with np.errstate(all="ignore"):
            y = np.broadcast_to(_hitung(pohon, x), x.shape).astype(float)
        if not ketat:
            return np.where(np.isfinite(y), y, np.nan)
        if not np.all(np.isfinite(y)):
            buruk = np.atleast_1d(x)[~np.isfinite(np.atleast_1d(y))][0]
            raise ValueError(f"f(x) tidak terdefinisi di x = {buruk:g}.")
        return y

    return f


def baca_angka(teks):
    """Membaca batas integral, boleh berupa ekspresi seperti pi/2."""
    with np.errstate(all="ignore"):
        nilai = float(_hitung(_urai(teks), None))
    if not np.isfinite(nilai):
        raise ValueError(f"'{teks}' bukan bilangan berhingga.")
    return nilai


# ---------------------------------------------------------------------------
# 2. METODE INTEGRASI UNTUK FUNGSI
# ---------------------------------------------------------------------------
# Semua metode mengembalikan (x, bobot) sehingga  I = jumlah(bobot_i * f(x_i)).
# Dengan cara ini tabel perhitungan bisa ditampilkan dengan format yang sama.

def titik_bobot(metode, a, b, n):
    """Titik evaluasi dan bobot untuk metode yang dipilih."""
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)          # n segmen -> n+1 titik

    if metode == "Riemann Kiri":          # I = h * (f0 + f1 + ... + f(n-1))
        return x[:-1], np.full(n, h)
    if metode == "Riemann Kanan":         # I = h * (f1 + f2 + ... + fn)
        return x[1:], np.full(n, h)
    if metode == "Titik Tengah":          # f dihitung di tengah setiap segmen
        return x[:-1] + h / 2, np.full(n, h)
    if metode == "Trapesium":             # I = h/2 * (f0 + 2f1 + ... + 2f(n-1) + fn)
        w = np.full(n + 1, h)
        w[0] = w[-1] = h / 2
        return x, w
    if metode == "Simpson 1/3":           # I = h/3 * (f0 + 4f1 + 2f2 + ... + fn)
        if n % 2:
            raise ValueError("Simpson 1/3 membutuhkan n genap.")
        w = np.ones(n + 1)
        w[1:-1:2] = 4                     # indeks ganjil berbobot 4
        w[2:-1:2] = 2                     # indeks genap berbobot 2
        return x, w * h / 3
    if metode == "Simpson 3/8":           # I = 3h/8 * (f0 + 3f1 + 3f2 + 2f3 + ... + fn)
        if n % 3:
            raise ValueError("Simpson 3/8 membutuhkan n kelipatan 3.")
        w = np.full(n + 1, 3.0)
        w[3:-1:3] = 2                     # titik sambungan antar kelompok
        w[0] = w[-1] = 1
        return x, w * 3 * h / 8
    raise ValueError(f"Metode '{metode}' tidak dikenal.")


def integrasi(metode, f, a, b, n):
    """Nilai hampiran integral f dari a sampai b."""
    x, w = titik_bobot(metode, a, b, n)
    return float(np.sum(w * f(x)))


def gauss_legendre(f, a, b, titik):
    """
    Kuadratur Gauss-Legendre.
    Titik t pada selang [-1, 1] dipetakan ke [a, b]:  x = (a+b)/2 + (b-a)/2 * t
    """
    t, c = np.polynomial.legendre.leggauss(titik)
    x = (a + b) / 2 + (b - a) / 2 * t
    w = (b - a) / 2 * c
    return float(np.sum(w * f(x))), x, w


def romberg(f, a, b, tingkat):
    """
    Metode Romberg: trapesium dengan n = 1, 2, 4, ... lalu diperbaiki
    dengan ekstrapolasi Richardson:
        R[i][j] = R[i][j-1] + (R[i][j-1] - R[i-1][j-1]) / (4^j - 1)
    """
    R = np.full((tingkat, tingkat), np.nan)
    for i in range(tingkat):
        R[i, 0] = integrasi("Trapesium", f, a, b, 2 ** i)
        for j in range(1, i + 1):
            R[i, j] = R[i, j - 1] + (R[i, j - 1] - R[i - 1, j - 1]) / (4 ** j - 1)
    return float(R[-1, -1]), R


# ---------------------------------------------------------------------------
# 3. INTEGRASI DARI DATA TABEL (x, y)
# ---------------------------------------------------------------------------

def integrasi_data(x, y):
    """
    Trapesium selalu dapat dipakai (jarak x boleh tidak sama).
    Simpson hanya dipakai bila jarak x seragam:
      - n genap          -> Simpson 1/3
      - n ganjil (n >= 3)-> Simpson 1/3, dan 3 segmen terakhir dengan Simpson 3/8
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 2:
        raise ValueError("Minimal dibutuhkan 2 pasang data.")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("Data harus berupa angka berhingga.")
    h = np.diff(x)
    if np.any(h <= 0):
        raise ValueError("Nilai x harus urut naik dan tidak boleh kembar.")

    hasil = {"Trapesium": float(np.sum(h * (y[:-1] + y[1:]) / 2))}

    n = len(x) - 1
    if n >= 2 and np.allclose(h, h[0], rtol=1e-6, atol=0):
        a, b = x[0], x[-1]
        if n % 2 == 0:
            _, w = titik_bobot("Simpson 1/3", a, b, n)
            hasil["Simpson 1/3"] = float(np.sum(w * y))
            if n % 3 == 0:
                _, w = titik_bobot("Simpson 3/8", a, b, n)
                hasil["Simpson 3/8"] = float(np.sum(w * y))
        else:
            m = n - 3                     # jumlah segmen untuk bagian Simpson 1/3
            total = 0.0
            if m:
                _, w = titik_bobot("Simpson 1/3", a, x[m], m)
                total += np.sum(w * y[:m + 1])
            _, w = titik_bobot("Simpson 3/8", x[m], b, 3)
            total += np.sum(w * y[m:])
            nama = "Gabungan Simpson 1/3 + 3/8" if m else "Simpson 3/8"
            hasil[nama] = float(total)
    return hasil

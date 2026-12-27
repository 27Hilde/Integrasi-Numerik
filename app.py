"""
app.py - Antarmuka (UI/UX) Streamlit: Penyelesaian Integrasi Numerik.

Menjalankan di komputer sendiri:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.integrate import quad

import metode as m

# Daftar metode beserta syarat jumlah segmen
METODE_DASAR = ["Segiempat Kiri", "Segiempat Kanan", "Titik Tengah",
                "Trapesium", "Simpson 1/3", "Simpson 3/8"]

st.set_page_config(page_title="Integrasi Numerik", page_icon="∫", layout="wide")
st.title("∫ Penyelesaian Integrasi Numerik")

# Pilihan jenis masukan
sumber = st.sidebar.radio("Jenis input", ["Fungsi f(x)", "Data tabel (x, y)"])


def nilai_acuan(f, a, b):
    """Nilai pembanding berketelitian tinggi (SciPy quad) untuk menghitung galat."""
    nilai, galat = quad(lambda t: float(f(t)), a, b, limit=200)
    # Bila quad sendiri tidak yakin, galat tidak ditampilkan
    return nilai if galat <= max(1e-6, 1e-6 * abs(nilai)) else None


def gambar(f, a, b, x, nama, n):
    """Grafik f(x) beserta bangun hampiran yang dipakai metode."""
    halus = np.linspace(a, b, 600)
    fig = go.Figure(go.Scatter(x=halus, y=f(halus, ketat=False), name="f(x)", line=dict(width=3)))
    tepi = np.linspace(a, b, n + 1)
    isi = dict(fill="tozeroy", mode="lines", line=dict(width=1, color="orange"),
               showlegend=False, hoverinfo="skip")

    if nama in ("Segiempat Kiri", "Segiempat Kanan", "Titik Tengah"):
        for i, t in enumerate(x):                     # persegi panjang
            tinggi = float(f(t))
            fig.add_scatter(x=[tepi[i], tepi[i + 1]], y=[tinggi, tinggi], **isi)
    elif nama == "Trapesium":
        fig.add_scatter(x=tepi, y=f(tepi), **isi)
    elif nama.startswith("Simpson"):
        k = 2 if nama == "Simpson 1/3" else 3         # segmen per polinom
        for i in range(0, n, k):                      # parabola / kubik
            px = tepi[i:i + k + 1]
            koef = np.polyfit(px - px[0], f(px), k)
            u = np.linspace(px[0], px[-1], 40)
            fig.add_scatter(x=u, y=np.polyval(koef, u - px[0]), **isi)

    fig.add_scatter(x=x, y=f(x), mode="markers", name="titik evaluasi")
    fig.update_layout(xaxis_title="x", yaxis_title="f(x)", height=430,
                      margin=dict(t=20, b=20))
    st.plotly_chart(fig)


def mode_fungsi():
    """Halaman integrasi untuk fungsi f(x)."""
    # ---------- Input dan parameter ----------
    with st.sidebar:
        teks_f = st.text_input("Fungsi f(x)", "exp(-x^2)",
                               help="Contoh: x^3 + 2*x, sin(x), ln(x), sqrt(1+x^2)")
        teks_a = st.text_input("Batas bawah a", "0", help="Boleh: pi, pi/2, e")
        teks_b = st.text_input("Batas atas b", "1")
        nama = st.selectbox("Metode", METODE_DASAR + ["Romberg", "Gauss-Legendre"],
                            index=3)
        if nama == "Romberg":
            p = st.slider("Tingkat Romberg", 2, 10, 4)
        elif nama == "Gauss-Legendre":
            p = st.slider("Jumlah titik Gauss", 1, 20, 3)
        else:
            # Parameter boleh berupa jumlah segmen n atau lebar pias h
            cara = st.radio("Tentukan pias dengan", ["Jumlah segmen n", "Lebar pias h"])
            if cara == "Jumlah segmen n":
                p = int(st.number_input("Jumlah segmen n", 1, 10000, 6, step=1))
            else:
                teks_h = st.text_input("Lebar pias h", "0.125")
                p = None

    f = m.buat_fungsi(teks_f)
    a, b = m.baca_angka(teks_a), m.baca_angka(teks_b)
    if a >= b:
        raise ValueError("Batas bawah a harus lebih kecil dari batas atas b.")
    if p is None:                       # pengguna memberikan h
        p = m.segmen_dari_h(a, b, m.baca_angka(teks_h))

    # ---------- Perhitungan ----------
    R = None
    if nama == "Romberg":
        hasil, R = m.romberg(f, a, b, p)
        x, w = m.titik_bobot("Trapesium", a, b, 2 ** (p - 1))
    elif nama == "Gauss-Legendre":
        hasil, x, w = m.gauss_legendre(f, a, b, p)
    else:
        x, w = m.titik_bobot(nama, a, b, p)
        hasil = float(np.sum(w * f(x)))

    try:
        acuan = nilai_acuan(f, a, b)
    except ValueError:          # f tidak terdefinisi pada salah satu titik acuan
        acuan = None

    # ---------- Hasil ----------
    k1, k2, k3 = st.columns(3)
    k1.metric("Hasil hampiran", f"{hasil:.10g}")
    if acuan is not None:
        galat = abs(acuan - hasil)
        k2.metric("Galat mutlak", f"{galat:.3e}")
        k3.metric("Galat relatif",
                  f"{galat / abs(acuan):.3e}" if abs(acuan) > 1e-12 else "-")
        st.caption(f"Nilai acuan (SciPy quad): {acuan:.12g}")
    else:
        st.info("Nilai acuan tidak dapat dihitung dengan teliti, galat tidak ditampilkan.")

    tab1, tab2, tab3 = st.tabs(["Grafik", "Langkah perhitungan", "Perbandingan metode"])

    with tab1:
        if nama in ("Romberg", "Gauss-Legendre"):
            gambar(f, a, b, x, nama, 1)
        elif p <= 200:
            gambar(f, a, b, x, nama, p)
        else:
            st.info("Grafik bangun hampiran ditampilkan untuk n ≤ 200.")

    with tab2:
        if nama not in ("Romberg", "Gauss-Legendre"):
            st.latex(rf"h=\frac{{b-a}}{{n}}=\frac{{{b:g}-({a:g})}}{{{p}}}={(b - a) / p:.6g}")
        st.latex(r"I \approx \sum_i w_i\, f(x_i)")
        if nama in m.GALAT:             # galat teoretis untuk metode pias & Newton-Cotes
            _, orde, k, rumus = m.GALAT[nama]
            st.write(f"**Galat teoretis**, orde O(h^{orde}), dengan a < t < b:")
            st.latex(rumus)
            batas = m.batas_galat(nama, teks_f, a, b, p)
            if batas is None:
                st.info("Batas galat tidak tersedia untuk fungsi ini.")
            else:
                st.write(f"Perkiraan batas galat: |E| ≤ **{batas:.3e}**")
        if R is not None:
            st.write("Tabel Romberg (baris: n = 1, 2, 4, …; kolom: tingkat ekstrapolasi)")
            st.dataframe(pd.DataFrame(R, columns=[f"O(h^{2 * j + 2})" for j in range(p)]))
            st.write("Titik trapesium pada tingkat paling halus:")
        y = f(x)
        tabel = pd.DataFrame({"x_i": x, "f(x_i)": y, "bobot w_i": w, "w_i·f(x_i)": w * y})
        st.dataframe(tabel)
        st.download_button("Unduh tabel (CSV)", tabel.to_csv(index=False),
                           "perhitungan.csv", "text/csv")

    with tab3:
        n = p if nama in METODE_DASAR else 6
        st.write(f"Semua metode segmen dengan n = {n}")
        baris = []
        for met in METODE_DASAR:
            try:
                v = m.integrasi(met, f, a, b, n)
                baris.append({"Metode": met, "Hasil": v,
                              "Galat mutlak": None if acuan is None else abs(acuan - v),
                              "Keterangan": "OK"})
            except ValueError as err:       # syarat n tidak terpenuhi, dll.
                baris.append({"Metode": met, "Hasil": None,
                              "Galat mutlak": None, "Keterangan": str(err)})
        st.dataframe(pd.DataFrame(baris), hide_index=True,
                     column_config={"Hasil": st.column_config.NumberColumn(format="%.10f"),
                                    "Galat mutlak": st.column_config.NumberColumn(format="%.3e")})


def mode_data():
    """Halaman integrasi untuk data hasil pengukuran."""
    st.write("Ubah, tambah, atau hapus baris data di bawah ini.")
    awal = pd.DataFrame({"x": [0.0, 0.2, 0.4, 0.6, 0.8],
                         "y": [0.2, 1.288, 2.456, 3.464, 0.232]})
    data = st.data_editor(awal, num_rows="dynamic").dropna()
    hasil = m.integrasi_data(data["x"], data["y"])

    for kolom, (nama, nilai) in zip(st.columns(len(hasil)), hasil.items()):
        kolom.metric(nama, f"{nilai:.10g}")
    if len(hasil) == 1:
        st.info("Simpson memerlukan minimal 3 data dengan jarak x yang sama.")

    fig = go.Figure(go.Scatter(x=data["x"], y=data["y"], fill="tozeroy",
                               mode="lines+markers"))
    fig.update_layout(xaxis_title="x", yaxis_title="y", height=400)
    st.plotly_chart(fig)


# Jalankan halaman; kesalahan input ditampilkan sebagai pesan yang mudah dipahami
try:
    # Ditulis dengan if/else biasa: ekspresi satu baris akan ikut dicetak Streamlit
    if sumber == "Fungsi f(x)":
        mode_fungsi()
    else:
        mode_data()
except (ValueError, OverflowError, ZeroDivisionError, RecursionError) as err:
    st.error(str(err))

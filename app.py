import math
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from engine import (FILM, GENRE, USERS, R, DF, S, W, A_BOBOT, B_BOBOT,
                    perkalian_matriks, determinan_2x2, gauss_jordan,
                    cosine_similarity, rekomendasi, eigen, pengujian)

st.set_page_config(page_title="CineMatrix",page_icon="🎬",layout="wide")
ASSETS=Path(__file__).parent/"assets"
posters={"Frozen":"frozen.jpg","Titanic":"titanic.png","The Conjuring":"conjuring.png"}
st.markdown("""
<style>
.block-container {padding-top:2.5rem; padding-bottom:2rem; max-width:1350px;}
[data-testid="stSidebar"] {border-right:1px solid #263049;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:.4rem .6rem; border-radius:8px;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:#322654;}
[data-testid="stMetric"] {background:#151d2f; border:1px solid #29334c; border-radius:14px; padding:16px;}
[data-testid="stMetricValue"] {font-weight:700;}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:14px;}
.hero {padding:28px 30px; border:1px solid #39345a; border-radius:18px; margin-bottom:22px;
background:radial-gradient(ellipse at 90% 25%,#583b92 0%,#211e3b 35%,#151d2f 75%);}
.hero h1 {font-size:2.3rem; margin:0; padding:0; letter-spacing:-1.4px;}
.hero p {color:#c9c3e4; margin:8px 0 0;}
.eyebrow {font-size:.75rem; color:#c4b5fd; font-weight:700; letter-spacing:1.5px;}
</style>
""",unsafe_allow_html=True)

pages=["Dashboard","Rekomendasi Film","Dataset Rating","Operasi Matriks","Determinan","OBE & SPL","Cosine Similarity","Nilai dan Vektor Eigen","Transformasi Linier","Pengujian"]
icons=["⌂","▶","▦","⊞","◇","≋","∠","λ","↗","✓"]
with st.sidebar:
    st.markdown("## 🎬 CineMatrix")
    st.caption("Aljabar Matriks • Proyek 1")
    page=st.radio("Navigasi",pages,format_func=lambda x:f"{icons[pages.index(x)]}   {x}",label_visibility="collapsed")
    st.divider()
    st.caption("Dataset sintetis · Rating 1–5")

def heading(title,sub):
    st.title(title)
    st.caption(sub)

def chart(fig):
    fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10,r=10,t=35,b=15),font=dict(color="#DDE3F0"))
    st.plotly_chart(fig,use_container_width=True)

def cards(table):
    if table.empty:
        st.info("Semua film sudah diberi rating. Tidak ada kandidat rekomendasi baru.")
        return
    cols=st.columns(len(table.head(3)))
    for k,(_,row) in enumerate(table.head(3).iterrows()):
        with cols[k]:
            with st.container(border=True):
                pic=ASSETS/posters.get(row.Film,"")
                if pic.is_file(): st.image(str(pic),use_container_width=True)
                st.caption(f"TOP {k+1}  •  {row.Genre}")
                st.subheader(row.Film)
                st.metric("Skor rekomendasi",f"{row.Skor:.4f}")
                st.progress(float(row.Skor))

def matriks(M):
    st.dataframe(pd.DataFrame(M).round(4),use_container_width=True,hide_index=True)

def chart_score(table):
    if not table.empty:
        fig=px.bar(table,x="Film",y="Skor",color="Film",text_auto=".4f",
                   color_discrete_sequence=["#A78BFA","#38BDF8","#F472B6"])
        fig.update_layout(showlegend=False,yaxis_range=[0,1],height=330)
        chart(fig)

if page=="Dashboard":
    st.markdown('<div class="hero"><div class="eyebrow">SISTEM REKOMENDASI FILM</div><h1>Temukan film berikutnya.</h1><p>Analisis preferensi pengguna dengan Cosine Similarity dan Aljabar Matriks.</p></div>',unsafe_allow_html=True)
    for col,label,value in zip(st.columns(4),["Pengguna","Film","Total rating","Materi"],[len(USERS),len(FILM),int(DF.count().sum()),7]):
        col.metric(label,value)
    st.subheader("Rekomendasi untuk U1")
    cards(rekomendasi(0))
    a,b=st.columns([1,1])
    with a:
        st.subheader("Popularitas film")
        data=DF.count().rename_axis("Film").reset_index(name="Jumlah rating").sort_values("Jumlah rating")
        fig=px.bar(data,x="Jumlah rating",y="Film",orientation="h",color_discrete_sequence=["#8B5CF6"])
        fig.update_layout(height=300,xaxis_range=[0,5.2]);chart(fig)
    with b:
        st.subheader("Bobot kriteria")
        fig=px.pie(names=["Genre","Rating","Popularitas"],values=W,hole=.64,color_discrete_sequence=["#8B5CF6","#38BDF8","#F472B6"])
        fig.update_traces(textinfo="percent");fig.update_layout(height=300);chart(fig)

elif page=="Rekomendasi Film":
    heading("Rekomendasi Film","Film yang belum diberi rating, diurutkan berdasarkan skor tertinggi.")
    target=USERS.index(st.selectbox("Pilih pengguna",USERS,key="rec_user"))
    data=rekomendasi(target)
    st.caption(f"{int(DF.iloc[target].count())} film telah dirating · {len(data)} kandidat")
    cards(data)
    if not data.empty:
        st.subheader("Perbandingan skor")
        chart_score(data)
        st.dataframe(data.round(4),use_container_width=True,hide_index=True)

elif page=="Dataset Rating":
    heading("Dataset Rating","Baris = pengguna, kolom = film. Nilai kosong tidak dianggap nol.")
    st.dataframe(DF,use_container_width=True)
    st.dataframe(pd.DataFrame({"Film":FILM,"Genre":GENRE,"Jumlah rating":DF.count().values}),hide_index=True,use_container_width=True)
    st.download_button("Unduh dataset CSV",DF.to_csv(index_label="Pengguna"),"dataset_rating_film.csv","text/csv")
    st.caption("Data sintetis untuk demonstrasi, bukan data pengguna asli.")

elif page=="Operasi Matriks":
    heading("Operasi Matriks","Eksplorasi submatriks 2 × 2 dengan nilai rating lengkap.")
    A=[[5,4],[4,5]]; B=[[2,3],[3,2]]
    x,y=st.columns(2)
    with x: st.subheader("Matriks A");matriks(A)
    with y: st.subheader("Matriks B");matriks(B)
    op=st.selectbox("Operasi",["A + B","A × B","Transpose A","Perkalian skalar"])
    if op=="A + B": hasil=[[A[i][j]+B[i][j] for j in range(2)] for i in range(2)]
    elif op=="A × B": hasil=perkalian_matriks(A,B)
    elif op=="Transpose A": hasil=[list(r) for r in zip(*A)]
    else:
        k=st.number_input("Skalar",value=2.0);hasil=[[k*x for x in row] for row in A]
    st.subheader("Hasil");matriks(hasil)
    with st.expander("Transpose matriks rating lengkap"):
        st.dataframe(DF.T,use_container_width=True)

elif page=="Determinan":
    heading("Determinan","Menguji matriks singular dan non-singular.")
    mode=st.selectbox("Kasus",["Normal","Singular","Kustom"])
    M=[[5,4],[4,5]] if mode=="Normal" else [[2,4],[2,4]]
    if mode=="Kustom":
        M=st.data_editor(pd.DataFrame(M),hide_index=True).values.tolist()
    matriks(M)
    det=determinan_2x2(M)
    st.latex(r"\det(A)=ad-bc")
    st.write(f"({M[0][0]} × {M[1][1]}) − ({M[0][1]} × {M[1][0]})")
    st.metric("Determinan",f"{det:g}")
    if abs(det)<1e-10: st.warning("Singular — tidak memiliki invers.")
    else: st.success("Non-singular — memiliki invers.")

elif page=="OBE & SPL":
    heading("OBE & Sistem Persamaan Linier","Gauss-Jordan manual: setiap langkah operasi baris ditampilkan.")
    choice=st.selectbox("Pilih sistem",["Bobot kriteria","Tak hingga solusi","Tidak memiliki solusi"])
    A,b=(A_BOBOT,B_BOBOT) if choice=="Bobot kriteria" else ([[1,1],[2,2]],[2,4] if choice=="Tak hingga solusi" else [2,5])
    w,status,steps=gauss_jordan(A,b)
    st.latex(r"Aw=b")
    idx=st.slider("Tahapan OBE",0,len(steps)-1,0,format="%d")
    st.write(steps[idx][0]);matriks(steps[idx][1])
    st.subheader("Matriks RREF");matriks(steps[-1][1])
    st.info(status)
    if w is not None:
        for col,label,val in zip(st.columns(3),["Genre","Rating","Popularitas"],w): col.metric(label,f"{val:.2f}")
        st.write("Verifikasi A · w =",np.round(perkalian_matriks(A,[[v] for v in w]),4).ravel().tolist(),"| Target b =",b)
    with st.expander("Seluruh langkah OBE"):
        for label,M in steps: st.write(label);matriks(M)

elif page=="Cosine Similarity":
    heading("Cosine Similarity","Hanya film yang sama-sama dirating digunakan dalam dot product.")
    st.latex(r"\cos(\theta)=\frac{u\cdot v}{\|u\|\|v\|}")
    fig=px.imshow(S,x=USERS,y=USERS,zmin=0,zmax=1,text_auto=".3f",color_continuous_scale=["#171d37","#6343ad","#c4b5fd"])
    fig.update_layout(height=430);chart(fig)
    a,b=st.columns(2)
    u=USERS.index(a.selectbox("Pengguna pertama",USERS,index=0))
    v=USERS.index(b.selectbox("Pengguna kedua",USERS,index=4))
    ortak=[(FILM[j],R[u][j],R[v][j]) for j in range(len(FILM)) if R[u][j] is not None and R[v][j] is not None]
    st.dataframe(pd.DataFrame(ortak,columns=["Film","Rating pertama","Rating kedua"]),hide_index=True,use_container_width=True)
    st.metric("Kemiripan",f"{cosine_similarity(R[u],R[v]):.6f}")
    st.caption("Dataset kecil dengan rating positif dapat menghasilkan kemiripan yang tinggi.")

elif page=="Nilai dan Vektor Eigen":
    heading("Nilai dan Vektor Eigen","Eksplorasi submatriks kemiripan 2 × 2.")
    a,b=st.columns(2)
    i=USERS.index(a.selectbox("Pengguna pertama",USERS))
    others=[u for u in USERS if u!=USERS[i]]
    j=USERS.index(b.selectbox("Pengguna kedua",others,index=len(others)-1))
    E,values,vectors=eigen(i,j)
    matriks(E);st.latex(r"Av=\lambda v")
    for k in range(2):
        with st.container(border=True):
            st.subheader(f"Pasangan eigen {k+1}")
            st.write(f"Nilai eigen: {values[k]:.6f}")
            st.write("Vektor eigen:",np.round(vectors[:,k],6))
            st.write("Av:",np.round(E@vectors[:,k],6))
            st.write("λv:",np.round(values[k]*vectors[:,k],6))
            (st.success if np.allclose(E@vectors[:,k],values[k]*vectors[:,k]) else st.error)("Verifikasi persamaan eigen")

elif page=="Transformasi Linier":
    heading("Transformasi Linier","Vektor fitur dipetakan menjadi satu skor rekomendasi.")
    st.latex(r"T(x)=0.5g+0.3r+0.2p")
    table=rekomendasi(0)
    f=st.selectbox("Film kandidat untuk U1",list(table.Film))
    row=table[table.Film==f].iloc[0]
    g,r,p=[float(row[x]) for x in ["Preferensi Genre","Rating Berbobot","Popularitas"]]
    st.dataframe(pd.DataFrame({"Fitur":["Genre","Rating berbobot","Popularitas"],"Nilai":[g,r,p],"Bobot":W,"Kontribusi":[g*W[0],r*W[1],p*W[2]]}).round(6),hide_index=True,use_container_width=True)
    st.metric("Skor rekomendasi",f"{row.Skor:.6f}")
    st.caption("Genre belum dikenal diberi nilai netral 0,5; bobot berasal dari asumsi SPL.")

elif page=="Pengujian":
    heading("Pengujian Program","Pengujian otomatis algoritma dan kasus batas.")
    tests=pengujian()
    passed=sum(bool(x[1]) for x in tests)
    st.metric("Pengujian lulus",f"{passed}/{len(tests)}")
    st.dataframe(pd.DataFrame([(n,"LULUS" if ok else "GAGAL") for n,ok in tests],columns=["Pengujian","Hasil"]),hide_index=True,use_container_width=True)
    if passed==len(tests): st.success("Seluruh pengujian algoritma lulus.")
    else: st.error("Terdapat pengujian yang gagal.")
    st.caption("Pengujian ini tidak menggantikan validasi hitung tangan atau uji akurasi terhadap pengguna nyata.")

# CineMatrix

Antarmuka Streamlit dari Proyek 1 Aljabar Matriks, dengan dataset sintetis 5 pengguna × 6 film. Rating kosong bukan 0.

## Menjalankan di Windows
Dari terminal pada folder ini:
python -m pip install -r requirements.txt
python -m streamlit run app.py

Buka http://localhost:8501. Pilih U1 untuk tiga kandidat rekomendasi; U2–U5 telah merating semua film. Bobot SPL berdasarkan asumsi 0,5/0,3/0,2. Modul eigen memakai NumPy dengan verifikasi Av = λv. Perkalian, determinan, Gauss-Jordan, cosine dan transformasi menggunakan algoritma manual.

## Sumber gambar promosi (thumbnail untuk demo pendidikan)
- Frozen: https://www.themoviedb.org/movie/109445-frozen/images/posters
- Titanic: https://posteritati.com/poster/37551/titanic-original-1997-us-one-sheet-movie-poster
- The Conjuring: https://www.daily.co.kr/life3130155644

Gambar film tetap milik pemegang haknya; bukan karya orisinal pembuat aplikasi. Aplikasi lokal untuk demonstrasi pendidikan. Dataset dan bobot bukan hasil survei nyata.

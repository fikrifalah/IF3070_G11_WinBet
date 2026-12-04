# IF3070_G11_WinBet

Tugas Besar II IF3070 Kelompok 11 mencakup klasifikasi situs phishing dan regresi rating pemain sepak bola. Notebook gabungan menjalankan implementasi CART, Logistic Regression, Naive Bayes, dan Linear Regression, lalu membandingkan hasilnya dengan scikit-learn.

## Struktur repository

| Lokasi | Isi |
|---|---|
| `IF3070_G11_WinBet_Notebook.ipynb` | Notebook gabungan untuk menjalankan eksperimen |
| `src/dtl/` | CART dan eksperimen Decision Tree Learning |
| `src/LogisticRegression/` | Logistic Regression dan eksperimennya |
| `src/Naive Bayes/` | Naive Bayes dan eksperimennya |
| `src/Linear Regression/` | Linear Regression, pipeline Ridge, dan notebook pendukung |
| `src/data/classification/` | `train.csv`, `test.csv`, dan `sample_submission.csv` untuk klasifikasi |
| `src/data/regression/` | `train.csv`, `test.csv`, dan `sample_submission.csv` untuk regresi |
| `output/` | Hasil eksperimen tiap algoritma dan dua CSV final di `notebook_winbet/` |
| `submitted_classification.csv`, `submitted_regression.csv` | CSV pengajuan Kaggle yang dipakai untuk verifikasi |
| `docs/` | Tempat laporan akhir dalam format PDF |
| `tests/` | Pengujian implementasi |

## Setup dan menjalankan notebook

1. Clone repository atau ekstrak ZIP, lalu buka folder proyek di VS Code melalui **File → Open Folder**. Kode sumber dan dataset berada di dalam `src/`.
2. Pasang ekstensi **Python** dan **Jupyter**. Gunakan Python 3.12. Dari PowerShell di folder proyek, jalankan perintah berikut.

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

3. Buka [notebook gabungan](IF3070_G11_WinBet_Notebook.ipynb), pilih kernel Python dari `.venv`, lalu klik **Run All**. Notebook membaca kedua dataset dari `src/data/`.
4. Buka `output/notebook_winbet/` untuk melihat hasil eksekusi. Notebook melatih ulang Logistic Regression threshold dengan λ = 30 dan Ridge berbasis posisi, lalu membandingkan kedua CSV final dengan `submitted_classification.csv` dan `submitted_regression.csv` di root.

Git melacak `submission_classification.csv` dan `submission_regression.csv` di `output/notebook_winbet/` agar CSV final tersedia di repo. Metrik, grafik, dan model tambahan di folder tersebut dibuat kembali saat **Run All** dan dikecualikan dari Git untuk menghindari duplikasi. Folder output tiap algoritma tetap menyimpan artefak eksperimen tim.

## Uji implementasi

Jalankan dari folder proyek dengan interpreter lingkungan yang dipilih untuk notebook.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

## Membuat ulang kontur log-loss

Gambar dan video tersedia di `output/Logistic Regression/plots/`. Untuk membuatnya ulang, jalankan perintah berikut dari folder proyek.

```powershell
.\.venv\Scripts\python.exe -m src.LogisticRegression.logreg_contour --data-dir src/data/classification
```

## Pembagian tugas

| Nama | NIM | Pembagian tugas |
|---|---|---|
| Satria Guna Darma | 18224011 | Naive Bayes |
| Daniel Benaya Toar Supaath | 18224047 | Notebook gabungan dan integrasi proyek |
| Fikrifalah Muslich | 18224069 | Linear Regression dan Ridge |
| Sirojul Firdaus | 18224095 | Logistic Regression |
| Haidarrozan Pramasony | 18224103 | Decision Tree Learning (CART) |

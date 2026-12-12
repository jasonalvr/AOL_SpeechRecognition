# Penilai Presentasi berbasis ASR Bahasa Indonesia (Common Voice + Whisper)

Alur proyek:

1. **Bukti model** - ukur WER/CER Whisper (baseline vs hasil fine-tuning) pada data uji Common Voice
   Indonesia **dan** pada rekaman presentasi sendiri.
2. **Penilaian presentasi** - dari transkrip + timestamp kata dihitung metrik objektif
   (kecepatan bicara, kata pengisi, jeda, kejelasan) menjadi skor 0-100.
3. **Aplikasi web** - rekam/unggah audio, transkripsi langsung saat berlatih, skor per aspek, dan transkrip.

```
src/        inspect_cv, eval_asr, finetune_whisper, report, presentation_metrics, scoring, align, live, visual
app/        aplikasi Flask (app.py + templates/index.html)
tests/      tes logika inti        docs/AI_USAGE.md   catatan penggunaan AI
data/       taruh dataset di sini (TIDAK di-commit)     results/   hasil evaluasi
```

## 0. Instalasi
```
conda activate ai
pip install -r requirements.txt
copy .env.example .env      # opsional: ganti model ASR
python -m unittest discover -s tests -t . -v      # semua tes harus OK
node tests/pose_test.js && node tests/js_test.js  # (opsional, perlu Node.js) tes sisi browser
```

## 1. Unduh Common Voice Indonesia
Unduh dari halaman dataset Common Voice (kini lewat **Mozilla Data Collective**; perlu akun dan setuju syarat).
Ekstrak ke `data/`, sehingga ada folder berisi `train.tsv`, `dev.tsv`, `test.tsv`, `validated.tsv`, `clips/`.
Cek nama folder sebenarnya, contoh di bawah memakai `data/cv-corpus-24.0-2025-12-05/id`.

Aturan dataset: **dilarang** mengidentifikasi pembicara dan **dilarang** membagikan ulang dataset
(jangan commit ke GitHub; `.gitignore` sudah mengecualikan `data/`).

```
python -m src.inspect_cv --cv-dir data/cv-corpus-24.0-2025-12-05/id
```
Hasil di `results/cv_stats.json` (jumlah klip, pembicara, panjang kalimat, gender/usia, dan **cek kebocoran** pembicara antar split).

## 2. Baseline (tanpa fine-tuning)
```
python -m src.eval_asr --model small  --name baseline_small  --cv-dir data/cv-corpus-24.0-2025-12-05/id --split test --limit 500
python -m src.eval_asr --model medium --name baseline_medium --cv-dir data/cv-corpus-24.0-2025-12-05/id --split test --limit 500
```
`--limit 0` = seluruh test set (lebih meyakinkan, tapi lama di CPU).

## 3. Fine-tuning (disarankan di GPU: Google Colab / Kaggle)
```
pip install -r requirements-train.txt
python -m src.finetune_whisper --cv-dir data/cv-corpus-24.0-2025-12-05/id --base-model openai/whisper-small --out-dir models/whisper-small-id-cv --max-steps 4000
```
Hanya `train` dan `dev` yang dipakai (dev untuk memilih checkpoint). **Test set tidak disentuh.**

Konversi agar bisa dipakai faster-whisper (engine yang sama dengan baseline):
```
ct2-transformers-converter --model models/whisper-small-id-cv --output_dir models/whisper-small-id-cv-ct2 --copy_files tokenizer.json preprocessor_config.json --quantization int8
python -m src.eval_asr --model models/whisper-small-id-cv-ct2 --name finetuned_small --cv-dir data/cv-corpus-24.0-2025-12-05/id --split test --limit 500
```

## 4. Test set presentasi sendiri (WAJIB untuk klaim "bagus untuk presentasi")
Common Voice berisi kalimat **dibacakan**, bukan pidato spontan. Rekam 15-30 menit presentasi/ucapan
spontan (potong per 10-30 detik), transkrip manual, buat `data/presentasi/manifest.tsv` (pemisah TAB):
```
path	sentence
rekaman_001.wav	selamat pagi semuanya hari ini saya akan menjelaskan proyek kami
```
```
python -m src.eval_asr --model small --name baseline_small_presentasi --manifest data/presentasi/manifest.tsv
python -m src.eval_asr --model models/whisper-small-id-cv-ct2 --name finetuned_small_presentasi --manifest data/presentasi/manifest.tsv
```

## 5. Tabel & grafik untuk presentasi
```
python -m src.report
```
Menghasilkan `results/summary.md` dan `results/wer_comparison.png` (error bar = CI 95% bootstrap).
Contoh kesalahan terburuk: `results/<nama>_worst20.tsv`.

## 6. Jalankan aplikasi
```
python -m app.app          # buka http://127.0.0.1:5000
```
Untuk memakai model hasil fine-tuning: set `ASR_MODEL=models/whisper-small-id-cv-ct2` di `.env`.

## Transkripsi langsung saat berlatih
Saat **Mulai rekam**, teks muncul beberapa detik setelah Anda bicara (abu miring = sementara, hitam = final).
- **Isi "Naskah latihan"** (opsional) lalu bacakan: kata naskah diberi warna - hijau tepat, **merah = substitusi**
  (kata yang terdengar ditampilkan di kurung), **oranye coret = deletion** (terlewat), abu miring = insersi (tambahan).
  Bagian naskah yang belum dibaca tetap abu pudar dan **tidak** dihitung sebagai deletion.
- Panel menampilkan jumlah S/D/I, persentase kata bermasalah, dan kecepatan (kata/menit, hanya waktu berbicara).
  Saran muncul bila banyak kata terlewat (indikasi terlalu cepat) atau banyak kata salah (indikasi artikulasi kurang jelas).
- Saat **Nilai presentasi**, naskah yang sama dihitung ulang dengan model akhir dan menjadi komponen skor
  **Ketepatan naskah** (bobot 20%; bobot lain diperkecil proporsional).
- **Cara kerja:** browser mengirim audio PCM 16 kHz lewat Socket.IO; server memotong per jeda (VAD energi),
  menjalankan Whisper pada segmen berjalan (`LIVE_ASR_MODEL`, default `base`). Perlu `pip install -r requirements.txt`
  (memuat `flask-socketio`).
- **Latensi:** 1-4 detik di CPU. Jika muncul "Server tertinggal", pakai `LIVE_ASR_MODEL=tiny`.
- **Peringatan interpretasi:** substitusi/deletion bisa disebabkan model live yang kecil, noise, atau mikrofon - bukan
  hanya artikulasi. Gunakan sebagai petunjuk latihan, bukan vonis.
- Tes: `python tests/render_index.py /tmp/inline_live.js && node tests/live_ui_test.js /tmp/inline_live.js`, serta `node tests/js_test.js`.

## Fitur kamera
Centang **Gunakan kamera** lalu **Mulai rekam**. Browser meminta izin kamera + mikrofon.
- **Privasi:** video diproses di browser dan **tidak diunggah**. Server hanya menerima audio dan
  ringkasan angka (jumlah frame wajah terdeteksi, jumlah frame menghadap kamera, gerak kepala).
- **Cara kerja:** MediaPipe Face Landmarker (dimuat dari CDN jsDelivr, perlu internet saat pertama dipakai)
  mengambil 5 sampel/detik. Arah kepala dihitung dari matriks transformasi wajah (`app/static/pose.js`).
  "Menghadap kamera" = menoleh dan menunduk/mendongak tidak lebih dari 25 derajat.
- **Skor:** bila data visual valid, muncul komponen **Kontak kamera (proksi)** berbobot 20%
  (bobot lain diturunkan, lihat `weights_visual` di `src/scoring.py`). Tanpa kamera, rubrik lama dipakai.
- **Offline:** unduh `face_landmarker.task` (model Face Landmarker MediaPipe) dan taruh di
  `app/static/models/`; halaman akan memakainya lebih dulu. Skrip CDN tetap perlu internet.
- Video rekaman bisa diputar ulang di halaman untuk Anda tonton sendiri (tersimpan hanya di memori browser).

## Batasan (jujur)
- **Kontak kamera hanyalah proksi arah kepala, bukan pelacakan pandangan mata.** Asumsinya Anda
  presentasi menghadap kamera (mis. presentasi online). Pada presentasi tatap muka yang menghadap
  layar/audiens, skor komponen ini tidak bermakna - matikan kamera atau abaikan komponennya.
- Deteksi wajah turun kualitasnya pada cahaya redup, kacamata gelap, masker, atau wajah terlalu jauh.
- Fitur kamera dan transkripsi langsung **belum diuji di browser/mikrofon sungguhan** oleh penulis. Yang dites: mesin
  streaming dengan audio sintetis dan model tiruan, penyejajaran kata (identik Python vs JS pada 2.000 kasus acak),
  resampler, dan logika tampilan dengan DOM tiruan. Transkripsi Whisper nyata, AudioWorklet, dan Socket.IO nyata perlu Anda coba.
- **Belum diuji dengan model/data/mikrofon/API asli**: yang sudah dites hanya logika inti (tes Python + tes Node untuk arah kepala, penyejajaran kata, resampler audio, dan logika UI langsung), alur
  evaluasi dengan Whisper tiruan, dan endpoint Flask dengan ASR tiruan. `finetune_whisper.py`
  (terutama opsi `--lora`), transkripsi nyata, rekaman browser.
- Whisper cenderung **menghilangkan filler** ("eee"); hitungan filler bisa lebih rendah dari kenyataan.
  Validasi dengan beberapa rekaman bertranskrip manual.
- "Kejelasan" = proksi confidence ASR, **bukan** penilaian pelafalan yang tervalidasi.
- Ambang skor di `src/scoring.py` adalah **asumsi awal**. Validasi dengan membandingkan skor aplikasi
  dan penilaian manusia, lalu sesuaikan `DEFAULT_CONFIG`.
- Fine-tuning belum tentu mengalahkan Whisper bawaan. Laporkan hasilnya apa adanya.
- Normalisasi teks tidak mengubah angka ("2024" vs "dua ribu dua puluh empat" dihitung beda).

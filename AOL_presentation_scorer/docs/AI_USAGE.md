# Catatan Penggunaan AI

> Isi dan lengkapi dengan kata-kata Anda sendiri. Dokumen ini untuk transparansi kepada dosen.

## 1. AI sebagai alat bantu pengembangan
| Bagian proyek | Dibantu AI? | Prompt utama (ringkas) | Yang saya ubah/perbaiki sendiri | Cara saya memverifikasi |
|---|---|---|---|---|
| Pipeline evaluasi WER/CER | Ya | ... | ... | Tes unit, cek manual 20 contoh |
| Skrip fine-tuning | Ya | ... | ... | ... |
| Rubrik skor presentasi | Ya | ... | Ambang batas disesuaikan: ... | Dibandingkan dengan penilaian manusia: ... |
| Aplikasi web | Ya | ... | ... | ... |

## 2. AI sebagai fitur aplikasi
- Model ASR: Whisper (faster-whisper), fine-tuned pada Common Voice Indonesia: ...
- Deteksi wajah: MediaPipe Face Landmarker (model pihak ketiga, berjalan di browser, video tidak diunggah).
- Skor presentasi dihitung oleh aturan kode (`src/scoring.py`), tanpa LLM.

## 3. Keterbatasan yang saya temukan
- ...

## 4. Hal yang bisa saya jelaskan sendiri (untuk tanya jawab)
- Arti WER/CER dan cara hitungnya.
- Mengapa baseline dan model fine-tuned dievaluasi dengan engine dan normalisasi yang sama.
- Mengapa test set presentasi sendiri diperlukan di samping Common Voice.
- Mengapa skor dihitung dengan aturan kode yang transparan.

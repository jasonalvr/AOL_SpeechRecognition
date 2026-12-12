import os
import tempfile
import time
from pathlib import Path

from flask import Flask, jsonify, render_template, request

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

try:
    from flask_socketio import SocketIO
except ImportError:  # transkripsi langsung dinonaktifkan, fitur lain tetap jalan
    SocketIO = None

from src.align import script_metrics
from src.live import LiveManager
from src.presentation_metrics import compute_metrics
from src.scoring import score_presentation
from src.visual import sanitize_visual

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB
socketio = SocketIO(app, async_mode="threading") if SocketIO else None

ASR_MODEL = os.getenv("ASR_MODEL", "small")                 # penilaian akhir (lebih akurat)
LIVE_ASR_MODEL = os.getenv("LIVE_ASR_MODEL", "base")        # tampilan langsung (lebih cepat)
ASR_DEVICE = os.getenv("ASR_DEVICE", "cpu")
ASR_COMPUTE_TYPE = os.getenv("ASR_COMPUTE_TYPE", "int8")
# Whisper cenderung membuang "eee/emm"; prompt ini membantu agar filler tetap ditranskripsi.
FILLER_PROMPT = os.getenv(
    "ASR_PROMPT",
    "Eee, emm, anu, jadi, kayak, gitu. Selamat pagi, hari ini saya akan mempresentasikan proyek kami.",
)

_models = {}


def _load(name):
    if name not in _models:
        from faster_whisper import WhisperModel

        print(f"Memuat model ASR '{name}' ...")
        _models[name] = WhisperModel(name, device=ASR_DEVICE, compute_type=ASR_COMPUTE_TYPE)
        print(f"Model '{name}' siap.")
    return _models[name]


def get_model():
    return _load(ASR_MODEL)


def get_live_model():
    return _load(LIVE_ASR_MODEL)


def transcribe_audio(path, language="id"):
    """Penilaian akhir. Return (teks, daftar_kata[{word,start,end,probability}], durasi_audio_detik)."""
    segments, info = get_model().transcribe(
        path, language=language, task="transcribe", beam_size=5,
        word_timestamps=True, vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=1500),  # jeda <1.5 dtk tidak dibuang VAD
        condition_on_previous_text=False, initial_prompt=FILLER_PROMPT,
    )
    words, parts = [], []
    for seg in segments:
        parts.append(seg.text.strip())
        for w in seg.words or []:
            words.append({"word": w.word.strip(), "start": w.start, "end": w.end, "probability": w.probability})
    return " ".join(parts).strip(), words, float(info.duration)


def live_transcribe(audio, language):
    """Transkripsi cepat untuk tampilan langsung (tanpa prompt filler agar tidak berhalusinasi)."""
    segments, _ = get_live_model().transcribe(
        audio, language=language, task="transcribe", beam_size=1, temperature=0.0,
        vad_filter=True, vad_parameters=dict(min_silence_duration_ms=500),
        condition_on_previous_text=False,
    )
    return " ".join(s.text.strip() for s in segments).strip()


# ---------------- Socket.IO: transkripsi langsung ----------------
live = LiveManager()

if socketio:
    @socketio.on("live_start")
    def on_live_start(data):
        sid = request.sid
        language = "en" if (data or {}).get("language") == "en" else "id"
        live.start(
            sid,
            lambda audio: live_transcribe(audio, language),
            lambda ev: socketio.emit("live", ev, to=sid),
            prepare=get_live_model,
        )

    @socketio.on("audio")
    def on_audio(data):
        live.feed(request.sid, data)

    @socketio.on("live_stop")
    def on_live_stop():
        live.stop(request.sid)

    @socketio.on("disconnect")
    def on_disconnect():
        live.stop(request.sid)


# ---------------- HTTP ----------------
@app.route("/")
def index():
    return render_template("index.html", asr_model=ASR_MODEL, live_model=LIVE_ASR_MODEL,
                           live_available=socketio is not None)


@app.route("/health")
def health():
    return jsonify({"ok": True, "asr_model": ASR_MODEL, "live_model": LIVE_ASR_MODEL,
                    "live_available": socketio is not None})


@app.route("/analyze", methods=["POST"])
def analyze():
    f = request.files.get("audio")
    if not f or not f.filename:
        return jsonify({"error": "Tidak ada file audio."}), 400
    language = "en" if request.form.get("language") == "en" else "id"
    suffix = Path(f.filename).suffix or ".webm"

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        f.save(tmp.name)
        tmp.close()
        t0 = time.time()
        text, words, audio_sec = transcribe_audio(tmp.name, language)
        t_asr = time.time() - t0

        metrics = compute_metrics(words)
        visual = sanitize_visual(request.form.get("visual"))
        if visual:
            metrics["visual"] = visual
        script = script_metrics(request.form.get("script", ""), text)
        if script:
            metrics["script"] = script
        score = score_presentation(metrics, visual=visual, script=script)
        return jsonify({
            "transcript": text, "metrics": metrics, "score": score,
            "visual_used": bool(visual), "script_used": "script_accuracy" in score.get("components", {}),
            "audio_seconds": round(audio_sec, 1), "asr_seconds": round(t_asr, 1), "asr_model": ASR_MODEL,
        })
    except Exception as e:
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


if __name__ == "__main__":
    print("Buka http://127.0.0.1:5000")
    if socketio:
        socketio.run(app, port=5000, debug=False, use_reloader=False)
    else:
        print("[!] flask-socketio belum terpasang: transkripsi langsung nonaktif. pip install flask-socketio simple-websocket")
        app.run(port=5000, debug=False)

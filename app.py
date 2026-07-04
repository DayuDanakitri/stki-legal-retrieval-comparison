"""
app.py
======
Server Flask untuk Sistem Tanya Jawab UU ITE berbasis RAG.

Mendukung 3 mode retrieval yang dipilih user dari UI:
- "embedding"  -> retrieval_embedding.retrieve()   (Gemini dense embedding)
- "tfidf"      -> retrieval_tfidf.retrieve()       (TF-IDF + cosine similarity)
- "compare"    -> menjalankan KEDUANYA, ditampilkan berdampingan

Arsitektur sengaja dibuat modular: app.py TIDAK tahu detail implementasi
masing-masing metode retrieval, cukup memanggil retrieve(query, k). Kalau nanti
mau menambah metode lain (BM25, dsb), cukup buat retrieval_bm25.py baru dengan
signature retrieve() yang sama, lalu daftarkan di _jalankan_satu_metode().
"""

import os
import time
import json
from flask import Flask, request, render_template, jsonify

from dotenv import load_dotenv
from google import genai
from google.genai import types

import retrieval_embedding
import retrieval_tfidf

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

app = Flask(__name__)
client = genai.Client(api_key=GEMINI_API_KEY)

EVAL_JSON_PATH = "hasil_evaluasi_lengkap.json"


# =====================================================================
# HALAMAN (VIEWS)
# =====================================================================

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/chat")
def chat():
    return render_template("chat.html")


@app.route("/evaluasi")
def evaluasi():
    return render_template("evaluasi.html")


@app.route("/tentang")
def tentang():
    return render_template("tentang.html")


# =====================================================================
# API: DATA EVALUASI (dibaca dari file JSON yang di-dump fase3_evaluasi.py)
# Tidak dihitung ulang di request -- cukup baca file statis.
# =====================================================================

@app.route("/api/evaluasi")
def api_evaluasi():
    if not os.path.exists(EVAL_JSON_PATH):
        return jsonify({
            "error": f"File '{EVAL_JSON_PATH}' belum ada. Jalankan fase3_evaluasi.py "
                     f"(versi yang sudah menyimpan JSON) terlebih dahulu."
        }), 404
    with open(EVAL_JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return jsonify(data)


# =====================================================================
# GENERATION (Gemini Flash) - dipakai bersama oleh semua metode retrieval
# =====================================================================

def _generate_jawaban(kueri_user, top_dokumen):
    konteks_gabungan = "\n\n".join(
        [f"Sumber: {doc['pasal']}\nIsi Regulasi: {doc['teks_isi']}" for doc in top_dokumen]
    )
    prompt = f"""
Anda adalah asisten hukum AI yang ramah dan objektif.
Jawablah HANYA berdasarkan konteks regulasi yang diberikan.
Jangan menggunakan pengetahuan di luar konteks.
Jika informasi tidak ditemukan dalam konteks, katakan bahwa informasi tersebut tidak tersedia.

Konteks Hukum:
{konteks_gabungan}

Pertanyaan:
{kueri_user}
"""
    response_gen = None
    for i in range(5):
        try:
            response_gen = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.2)
            )
            break
        except Exception as e:
            print(f"Generate gagal percobaan {i+1}: {e}")
            time.sleep(5)
    if response_gen is None:
        raise RuntimeError("Model Gemini 2.5 Flash sedang mengalami high demand. Coba lagi.")
    return response_gen.text


_RETRIEVER = {
    "embedding": retrieval_embedding.retrieve,
    "tfidf": retrieval_tfidf.retrieve,
}


def _jalankan_satu_metode(metode, kueri_user):
    """Menjalankan retrieval + generation untuk SATU metode, sambil mengukur waktu total."""
    if metode not in _RETRIEVER:
        raise ValueError(f"Metode tidak dikenal: {metode}")

    start = time.perf_counter()
    top_dokumen = _RETRIEVER[metode](kueri_user, k=3)
    jawaban = _generate_jawaban(kueri_user, top_dokumen)
    durasi = time.perf_counter() - start

    return {
        "metode": metode,
        "top_retrieval": [
            {"pasal": d["pasal"], "skor": round(d["skor"], 4)} for d in top_dokumen
        ],
        "jawaban": jawaban,
        "waktu": round(durasi, 3)
    }


@app.route("/tanya", methods=["POST"])
def tanya():
    data = request.json or {}
    kueri_user = data.get("kueri")
    metode = data.get("metode", "embedding")  # "embedding" | "tfidf" | "compare"

    if not kueri_user:
        return jsonify({"error": "Kueri tidak boleh kosong"}), 400

    try:
        print("\n" + "=" * 50)
        print(f"[LOG] USER BERTANYA ({metode}): {kueri_user}")

        if metode == "compare":
            hasil_embedding = _jalankan_satu_metode("embedding", kueri_user)
            hasil_tfidf = _jalankan_satu_metode("tfidf", kueri_user)
            return jsonify({
                "mode": "compare",
                "embedding": hasil_embedding,
                "tfidf": hasil_tfidf
            })
        else:
            hasil = _jalankan_satu_metode(metode, kueri_user)
            return jsonify({"mode": "single", **hasil})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# =====================================================================
# API: PERHITUNGAN MANUAL TF-IDF (tombol "Lihat Perhitungan Manual")
# =====================================================================

@app.route("/manual_tfidf", methods=["POST"])
def manual_tfidf():
    data = request.json or {}
    kueri_user = data.get("kueri")
    if not kueri_user:
        return jsonify({"error": "Kueri tidak boleh kosong"}), 400
    try:
        hasil = retrieval_tfidf.hitung_manual(kueri_user)
        return jsonify(hasil)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("[*] Menjalankan Server STKI Hukum Lokal...")
    app.run(debug=True, port=5000)
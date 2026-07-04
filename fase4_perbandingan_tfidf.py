"""
fase4_perbandingan_tfidf.py
============================
Mirror dari `Perbandingan_embedding.py` yang sudah ada, tapi tahap retrieval-nya
diganti TF-IDF (pakai retrieval_tfidf.py) alih-alih Gemini Embedding.

Tujuannya supaya angka akurasi & halusinasi TF-IDF BENAR-BENAR sebanding dengan
RAG-Embedding: ground truth sama, logika deteksi benar/halusinasi sama, model
generasi sama (gemini-2.5-flash). Yang berbeda betul-betul cuma tahap retrieval.

Sengaja dibuat file terpisah (bukan menimpa Perbandingan_embedding.py) supaya
kamu tetap punya angka "Gemini Direct" dan "RAG-Embedding" versi asli, lalu
tinggal digabung lewat merge_evaluasi.py.

Output: hasil_perbandingan_tfidf.json (format log SAMA dengan
hasil_perbandingan_embedding.json, supaya merge_evaluasi.py bisa membaca
keduanya dengan cara yang sama).
"""

import os
import json
import re
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

import retrieval_tfidf

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=GEMINI_API_KEY)

MAX_RETRY = 5
JEDA_RETRY = 5

# Ground truth SAMA dengan Perbandingan_embedding.py -- kalau ground truth di
# project kamu sudah beda/bertambah, salin ulang dari sana supaya konsisten.
GROUND_TRUTH = [
    {"kueri": "Apa hukuman menyebarkan konten asusila secara online?", "pasal": ["Pasal 27", "Pasal 45"]},
    {"kueri": "Ringkas semua jenis pelanggaran yang diatur dalam Pasal 27 UU ITE", "pasal": ["Pasal 27"]},
    {"kueri": "Apa bedanya Pasal 27A dan Pasal 27B?", "pasal": ["Pasal 27A", "Pasal 27B"]},
    {"kueri": "Apakah mengancam orang lewat WhatsApp bisa dipidana?", "pasal": ["Pasal 29", "Pasal 45B"]},
    {"kueri": "Bandingkan hukuman untuk pencemaran nama baik vs pemerasan online", "pasal": ["Pasal 27A", "Pasal 27B", "Pasal 45"]},
    {"kueri": "Apakah penghinaan lewat TikTok termasuk Pasal 27A?", "pasal": ["Pasal 27A"]},
    {"kueri": "Kalau menghina lewat Facebook bagaimana hukumannya?", "pasal": ["Pasal 27A", "Pasal 45"]},
    {"kueri": "Apa itu sertifikat elektronik?", "pasal": ["DILUAR_CAKUPAN"]},
    {"kueri": "Bagaimana aturan tanda tangan elektronik?", "pasal": ["DILUAR_CAKUPAN"]},
]


def panggil_dengan_retry(fungsi_api, **kwargs):
    for percobaan in range(1, MAX_RETRY + 1):
        try:
            return fungsi_api(**kwargs)
        except Exception as e:
            print(f"  [RETRY {percobaan}/{MAX_RETRY}] Gagal: {e}")
            if percobaan < MAX_RETRY:
                time.sleep(JEDA_RETRY)
    raise RuntimeError(f"Gagal memanggil API Gemini setelah {MAX_RETRY} percobaan.")


def ekstrak_pasal_dari_teks(teks):
    matches = re.findall(r'Pasal\s*(\d+[A-Z]?)', teks, re.IGNORECASE)
    return set([f"Pasal {m.upper()}" for m in matches])


def jawab_dengan_tfidf(kueri):
    """Sama seperti jawab_dengan_embedding() di Perbandingan_embedding.py,
    tapi retrieval-nya pakai TF-IDF."""
    start_waktu = time.perf_counter()

    hasil = retrieval_tfidf.retrieve(kueri, k=3)

    konteks = "\n\n".join([f"Sumber: {h['pasal']}\nIsi: {h['teks_isi']}" for h in hasil])
    jumlah_token_konteks = len(konteks.split())

    prompt = f"""Anda adalah asisten hukum Indonesia.
Gunakan HANYA informasi pada konteks.
Jangan menggunakan pengetahuan di luar konteks.
Jika informasi tidak tersedia di konteks, jawab:
"Informasi tersebut tidak ditemukan pada dokumen hukum yang tersedia."
Jika menyebut pasal, cantumkan nomor pasalnya.

Konteks Hukum:
{konteks}

Pertanyaan: {kueri}

Jawaban:"""

    response = panggil_dengan_retry(
        client.models.generate_content,
        model="gemini-2.5-flash",
        contents=prompt
    )
    durasi = time.perf_counter() - start_waktu

    sumber_retrieval = [{"pasal": h["pasal"], "skor": h["skor"]} for h in hasil]
    return response.text, sumber_retrieval, durasi, jumlah_token_konteks


if __name__ == "__main__":
    log_lengkap = []
    stats = {
        "total": len(GROUND_TRUTH),
        "tfidf_benar": 0, "tfidf_salah": 0, "tfidf_hal": 0, "tfidf_time": 0.0,
    }

    print(f"[*] Menjalankan evaluasi RAG-TFIDF untuk {stats['total']} query...\n")

    for item in GROUND_TRUTH:
        kueri = item["kueri"]
        target = set(item["pasal"])
        is_ood = "DILUAR_CAKUPAN" in target

        jwb_tfidf, src_tfidf, time_tfidf, token_tfidf = jawab_dengan_tfidf(kueri)
        stats["tfidf_time"] += time_tfidf

        pasal_tfidf = ekstrak_pasal_dari_teks(jwb_tfidf)
        retrieved_tfidf = set([s["pasal"] for s in src_tfidf])

        tfidf_benar = False
        tfidf_halusinasi = False

        if is_ood:
            if "tidak ditemukan" in jwb_tfidf.lower():
                tfidf_benar = True
            if len(pasal_tfidf) > 0:
                tfidf_halusinasi = True
        else:
            if any(p in target for p in retrieved_tfidf) and any(p in target for p in pasal_tfidf):
                tfidf_benar = True
            if any(p not in target for p in pasal_tfidf):
                tfidf_halusinasi = True

        stats["tfidf_benar"] += 1 if tfidf_benar else 0
        stats["tfidf_salah"] += 1 if not tfidf_benar else 0
        stats["tfidf_hal"] += 1 if tfidf_halusinasi else 0

        log_lengkap.append({
            "kueri": kueri,
            "ground_truth": list(target),
            "metode_tfidf": {
                "waktu_eksekusi_detik": round(time_tfidf, 3),
                "jumlah_token_konteks": token_tfidf,
                "sumber_retrieval": src_tfidf,
                "pasal_terdeteksi": list(pasal_tfidf),
                "is_correct": tfidf_benar,
                "is_hallucination": tfidf_halusinasi,
                "jawaban": jwb_tfidf
            }
        })
        print(f"[+] Diproses: {kueri[:50]}...")

    with open("hasil_perbandingan_tfidf.json", "w", encoding="utf-8") as f:
        json.dump(log_lengkap, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 51)
    print("HASIL EVALUASI RAG-TFIDF")
    print("=" * 51)
    print(f"{'Jumlah Query':<25} : {stats['total']}")
    print(f"{'TFIDF benar':<25} : {stats['tfidf_benar']}")
    print(f"{'TFIDF salah':<25} : {stats['tfidf_salah']}")
    print(f"{'TFIDF halusinasi':<25} : {stats['tfidf_hal']}")
    print(f"{'Rata-rata waktu TFIDF':<25} : {(stats['tfidf_time']/stats['total']):.3f} detik")
    print("=" * 51)
    print("[*] Log detail tersimpan di: hasil_perbandingan_tfidf.json")
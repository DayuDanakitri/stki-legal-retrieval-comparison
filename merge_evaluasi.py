"""
merge_evaluasi.py
==================
Menggabungkan dua file log evaluasi:
  - hasil_perbandingan_embedding.json  (dihasilkan Perbandingan_embedding.py)
    -> berisi metode_direct (Gemini tanpa RAG) & metode_rag (RAG + Embedding)
  - hasil_perbandingan_tfidf.json      (dihasilkan fase4_perbandingan_tfidf.py)
    -> berisi metode_tfidf (RAG + TF-IDF)

menjadi SATU file ringkas: hasil_evaluasi.json, yang dibaca oleh halaman
/evaluasi di website (lewat endpoint /api/evaluasi). Halaman itu sendiri
TIDAK menghitung apa pun -- murni membaca hasil file ini.

Jalankan urutannya:
  1. python fase1_indexing.py            (kalau db belum ada)
  2. python Perbandingan_embedding.py    -> hasil_perbandingan_embedding.json
  3. python fase4_perbandingan_tfidf.py  -> hasil_perbandingan_tfidf.json
  4. python merge_evaluasi.py            -> hasil_evaluasi.json
  5. jalankan app.py, buka halaman Evaluasi
"""

import json
import os

FILE_EMBEDDING_LOG = "hasil_perbandingan_embedding.json"
FILE_TFIDF_LOG = "hasil_perbandingan_tfidf.json"
FILE_OUTPUT = "hasil_evaluasi.json"


def _persen(jumlah, total):
    return round(100 * jumlah / total, 1) if total else 0.0


def _rekap_dari_log(log, kunci_metode):
    total = len(log)
    benar = sum(1 for x in log if x[kunci_metode]["is_correct"])
    hal = sum(1 for x in log if x[kunci_metode]["is_hallucination"])
    waktu_total = sum(x[kunci_metode]["waktu_eksekusi_detik"] for x in log)
    return {
        "Accuracy": f"{_persen(benar, total)}%",
        "Hallucination": f"{_persen(hal, total)}%",
        "Average Time": f"{round(waktu_total / total, 3)} s" if total else "-"
    }


def main():
    if not os.path.exists(FILE_EMBEDDING_LOG):
        print(f"[!] {FILE_EMBEDDING_LOG} tidak ditemukan. Jalankan Perbandingan_embedding.py dulu.")
        return
    if not os.path.exists(FILE_TFIDF_LOG):
        print(f"[!] {FILE_TFIDF_LOG} tidak ditemukan. Jalankan fase4_perbandingan_tfidf.py dulu.")
        return

    with open(FILE_EMBEDDING_LOG, "r", encoding="utf-8") as f:
        log_embedding = json.load(f)
    with open(FILE_TFIDF_LOG, "r", encoding="utf-8") as f:
        log_tfidf = json.load(f)

    metode_list = [
        {"nama": "Embedding Gemini (RAG)", "metrik": _rekap_dari_log(log_embedding, "metode_rag")},
        {"nama": "TF-IDF (RAG)", "metrik": _rekap_dari_log(log_tfidf, "metode_tfidf")},
        {"nama": "Gemini Direct (Tanpa RAG)", "metrik": _rekap_dari_log(log_embedding, "metode_direct")},
    ]

    hasil = {"metode_list": metode_list}

    with open(FILE_OUTPUT, "w", encoding="utf-8") as f:
        json.dump(hasil, f, ensure_ascii=False, indent=2)

    print(f"[*] Berhasil menulis {FILE_OUTPUT}:")
    print(json.dumps(hasil, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
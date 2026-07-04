"""
retrieval_embedding.py
=======================
Modul retrieval menggunakan metode Dense Embedding (Gemini Embedding API).
Ini adalah ekstraksi dari logika yang sebelumnya menyatu di app.py, supaya
sejajar (polymorphic) dengan retrieval_tfidf.py.

retrieve() mengembalikan struktur data yang SAMA PERSIS dengan
retrieval_tfidf.retrieve() -> [{"pasal", "teks_isi", "skor"}, ...]
"""

import os
import json
import sqlite3
import time
import numpy as np

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY tidak ditemukan. Pastikan file .env sudah dikonfigurasi.")

client = genai.Client(api_key=GEMINI_API_KEY)
DB_NAME = "hukum_rag.db"


def _hitung_cosine_similarity(vec1, vec2):
    """Menghitung skor kemiripan antara dua vektor (kueri vs dokumen)."""
    dot_product = np.dot(vec1, vec2)
    norm_a = np.linalg.norm(vec1)
    norm_b = np.linalg.norm(vec2)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)


def _embed_query(query, max_retry=5, jeda=5):
    response_embed = None
    for i in range(max_retry):
        try:
            response_embed = client.models.embed_content(
                model="gemini-embedding-001",
                contents=query,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
            )
            break
        except Exception as e:
            print(f"[Embedding] Percobaan {i+1}/{max_retry} gagal: {e}")
            time.sleep(jeda)
    if response_embed is None:
        raise RuntimeError("Gagal mendapatkan embedding dari Gemini setelah beberapa percobaan.")
    return np.array(response_embed.embeddings[0].values)


def retrieve(query, k=3):
    """
    Retrieval Top-K pasal menggunakan Gemini Embedding + Cosine Similarity.

    Return format SAMA dengan retrieval_tfidf.retrieve():
        [{"pasal": ..., "teks_isi": ..., "skor": ...}, ...]
    """
    vektor_kueri = _embed_query(query)

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("SELECT pasal, teks_isi, vektor_embedding FROM dokumen_hukum")
    rows = cursor.fetchall()
    conn.close()

    hasil = []
    for pasal, teks_isi, vektor_json in rows:
        vektor_dokumen = np.array(json.loads(vektor_json))
        skor = _hitung_cosine_similarity(vektor_kueri, vektor_dokumen)
        hasil.append({"pasal": pasal, "teks_isi": teks_isi, "skor": float(skor)})

    hasil.sort(key=lambda x: x["skor"], reverse=True)
    return hasil[:k]
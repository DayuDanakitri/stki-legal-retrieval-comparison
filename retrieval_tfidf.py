"""
retrieval_tfidf.py
===================
Modul retrieval menggunakan metode TF-IDF (Term Frequency - Inverse Document Frequency).
Dipakai sebagai PEMBANDING terhadap retrieval_embedding.py (Gemini Dense Embedding).

Desain penting:
- Vectorizer di-fit SEKALI saat modul pertama dipakai (di-cache di memori proses Flask),
  BUKAN setiap request. Ini penting supaya perbandingan waktu (latency) terhadap
  Embedding adil: kalau vectorizer di-fit ulang tiap request, angka "TF-IDF sangat
  cepat" jadi tidak representatif.
- retrieve() mengembalikan struktur data yang SAMA PERSIS dengan
  retrieval_embedding.retrieve() -> [{"pasal", "teks_isi", "skor"}, ...]
  supaya app.py bisa memperlakukan kedua metode secara seragam (polymorphic).
- hitung_manual() menghitung TF, IDF, dan TF-IDF query SECARA MANUAL (murni Python),
  lalu membandingkannya dengan hasil TfidfVectorizer (sklearn) pada term yang sama.
  Ini untuk memenuhi permintaan dosen: "bandingkan hitungan manual vs library".
"""

import sqlite3
import math
import re
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DB_NAME = "hukum_rag.db"

# Cache singleton per-proses. Di-fit sekali saat pertama dipanggil.
_vectorizer = None
_tfidf_matrix = None
_daftar_pasal = None
_corpus_teks = None


def _load_corpus():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("SELECT pasal, teks_isi FROM dokumen_hukum")
    rows = cursor.fetchall()
    conn.close()
    if not rows:
        raise RuntimeError("Database kosong. Jalankan fase1_indexing.py terlebih dahulu.")
    daftar_pasal = [r[0] for r in rows]
    corpus_teks = [r[1] for r in rows]
    return daftar_pasal, corpus_teks


def _get_engine():
    """Lazy-load + cache vectorizer & matrix TF-IDF di memori."""
    global _vectorizer, _tfidf_matrix, _daftar_pasal, _corpus_teks
    if _vectorizer is None:
        _daftar_pasal, _corpus_teks = _load_corpus()
        # ngram_range=(1,2) supaya frasa dua kata seperti "berita bohong" ikut
        # tertangkap sebagai satu fitur -> konsisten dengan fase3_evaluasi.py
        _vectorizer = TfidfVectorizer(lowercase=True, stop_words=None, ngram_range=(1, 2))
        _tfidf_matrix = _vectorizer.fit_transform(_corpus_teks)
        print(f"[TF-IDF] Vectorizer siap: {len(_daftar_pasal)} dokumen, "
              f"{len(_vectorizer.vocabulary_)} fitur (vocab).")
    return _vectorizer, _tfidf_matrix, _daftar_pasal, _corpus_teks


def retrieve(query, k=3):
    """
    Retrieval Top-K pasal menggunakan TF-IDF + Cosine Similarity.

    Return format SAMA dengan retrieval_embedding.retrieve():
        [{"pasal": ..., "teks_isi": ..., "skor": ...}, ...]
    """
    vectorizer, tfidf_matrix, daftar_pasal, corpus_teks = _get_engine()

    query_vec = vectorizer.transform([query])
    skor = cosine_similarity(query_vec, tfidf_matrix).flatten()

    hasil = []
    for i, s in enumerate(skor):
        hasil.append({
            "pasal": daftar_pasal[i],
            "teks_isi": corpus_teks[i],
            "skor": float(s)
        })

    hasil.sort(key=lambda x: x["skor"], reverse=True)
    return hasil[:k]


# =====================================================================
# PERHITUNGAN MANUAL (untuk tombol "Lihat Perhitungan Manual" di website)
# =====================================================================

_TOKEN_RE = re.compile(r"[a-zA-Z]+")


def _tokenize(text):
    return _TOKEN_RE.findall(text.lower())


def hitung_manual(query):
    """
    Menghitung TF, DF, IDF, dan TF-IDF query SECARA MANUAL (murni Python + math),
    lalu membandingkan hasilnya dengan idf_ dari TfidfVectorizer (sklearn).

    CATATAN PENTING buat laporan/demo ke dosen:
    sklearn TIDAK memakai rumus buku teks klasik idf(t) = log(N / df(t)).
    Default sklearn memakai SMOOTH IDF:

        idf(t) = ln( (1 + N) / (1 + df(t)) ) + 1

    Supaya perhitungan manual "cocok" (match) dengan angka sklearn, fungsi di
    bawah ini SENGAJA memakai rumus smooth-idf yang identik. Ini justru bagian
    paling "menjual" untuk didemokan: membuktikan kamu paham rumus di balik
    library, bukan cuma memanggil .fit_transform() tanpa tahu isinya.

    Dibatasi ke UNIGRAM (kata tunggal) supaya panel-nya mudah dibaca manusia,
    walau vectorizer utama (retrieve()) pakai bigram juga.
    """
    vectorizer, tfidf_matrix, daftar_pasal, corpus_teks = _get_engine()

    n_dokumen = len(corpus_teks)
    corpus_tokenized = [set(_tokenize(doc)) for doc in corpus_teks]  # set -> hitung DF per dokumen

    query_tokens = _tokenize(query)
    tf_query = Counter(query_tokens)
    vocab = vectorizer.vocabulary_

    rincian = []
    for term, tf in tf_query.items():
        df = sum(1 for doc_terms in corpus_tokenized if term in doc_terms)

        # rumus smooth-idf, identik dengan default sklearn (smooth_idf=True)
        idf_manual = math.log((1 + n_dokumen) / (1 + df)) + 1
        tfidf_manual = tf * idf_manual

        # ambil angka pembanding langsung dari vectorizer sklearn (kalau term ada di vocab unigram)
        idf_sklearn = None
        if term in vocab:
            idx = vocab[term]
            idf_sklearn = float(vectorizer.idf_[idx])

        rincian.append({
            "term": term,
            "tf": tf,
            "df": df,
            "idf_manual": round(idf_manual, 4),
            "tfidf_manual": round(tfidf_manual, 4),
            "idf_sklearn": round(idf_sklearn, 4) if idf_sklearn is not None else None,
            "cocok": (idf_sklearn is not None and abs(idf_manual - idf_sklearn) < 1e-6)
        })

    return {
        "query": query,
        "n_dokumen": n_dokumen,
        "rumus": "idf(t) = ln((1+N)/(1+df(t))) + 1  (smooth-idf, sama seperti default sklearn)",
        "rincian": rincian
    }
// ============================================================
// script.js -- logika halaman Chat
// ============================================================

const kueriInput = document.getElementById("kueriInput");
const btnCari = document.getElementById("btnCari");
const btnManual = document.getElementById("btnManual");
const statusText = document.getElementById("statusText");
const hasilWrapper = document.getElementById("hasilWrapper");
const metodePilihan = document.getElementById("metodePilihan");

const modalOverlay = document.getElementById("modalOverlay");
const modalContent = document.getElementById("manualContent");
const btnTutupModal = document.getElementById("btnTutupModal");

// --- toggle highlight pilihan metode ---
metodePilihan.querySelectorAll("input[type=radio]").forEach((radio) => {
  radio.addEventListener("change", () => {
    metodePilihan.querySelectorAll("label").forEach((l) => l.classList.remove("selected"));
    radio.closest("label").classList.add("selected");
  });
});

function metodeTerpilih() {
  return metodePilihan.querySelector("input[name=metode]:checked").value;
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}

function topRetrievalListHtml(topRetrieval) {
  return `<ul class="top-retrieval-list">` +
    topRetrieval.map((d, i) =>
      `<li><span>${i + 1}. ${escapeHtml(d.pasal)}</span><span class="skor">${d.skor.toFixed(4)}</span></li>`
    ).join("") +
    `</ul>`;
}

function panelHtml(label, hasil, pipelineSteps) {
  return `
    <div class="hasil-panel">
      <h3>${label}</h3>
      <div class="pipeline">
        ${pipelineSteps.map((s, i) =>
          `<span class="step">${s}</span>` + (i < pipelineSteps.length - 1 ? `<span class="arrow">&rarr;</span>` : "")
        ).join("")}
      </div>
      <p style="font-size:0.85rem; color:#6b7268; margin:8px 0 4px;">Top Retrieval</p>
      ${topRetrievalListHtml(hasil.top_retrieval)}
      <p style="font-size:0.85rem; color:#6b7268; margin:8px 0 4px;">Jawaban AI</p>
      <div class="jawaban-ai">${escapeHtml(hasil.jawaban)}</div>
      <span class="waktu-badge">Waktu: ${hasil.waktu.toFixed(3)} detik</span>
    </div>
  `;
}

const PIPELINE = {
  embedding: ["Query", "Gemini Embedding", "Cosine Similarity", "Top-3 Pasal", "Gemini Flash", "Jawaban"],
  tfidf: ["Query", "TF-IDF Vectorizer", "Cosine Similarity", "Top-3 Pasal", "Gemini Flash", "Jawaban"]
};

function renderSingle(data) {
  const label = data.metode === "embedding" ? "Embedding Gemini" : "TF-IDF";
  hasilWrapper.innerHTML = `
    <div class="card">
      <div class="hasil-columns">
        ${panelHtml(label, data, PIPELINE[data.metode])}
      </div>
    </div>
  `;
}

function renderCompare(data) {
  hasilWrapper.innerHTML = `
    <div class="card">
      <div class="hasil-columns compare">
        ${panelHtml("Embedding Gemini", data.embedding, PIPELINE.embedding)}
        ${panelHtml("TF-IDF", data.tfidf, PIPELINE.tfidf)}
      </div>
    </div>
    <div class="card">
      <h3 style="color:#1c3327; margin-top:0;">Panel Analisis Perbandingan</h3>
      <div class="perbandingan-grid">
        <div>
          <strong>Embedding</strong>
          <ul>
            <li>&#10003; Semantic search &mdash; memahami makna, bukan hanya kata</li>
            <li>&#10003; Mengerti sinonim dan bahasa awam/parafrase</li>
            <li>&#10007; Lebih lambat (${data.embedding.waktu.toFixed(3)} detik)</li>
          </ul>
        </div>
        <div>
          <strong>TF-IDF</strong>
          <ul>
            <li>&#10003; Sangat cepat (${data.tfidf.waktu.toFixed(3)} detik)</li>
            <li>&#10003; Berdasarkan kecocokan kata kunci (lexical)</li>
            <li>&#10007; Tidak memahami makna/parafrase kalimat</li>
          </ul>
        </div>
      </div>
    </div>
  `;
}

async function cariJawaban() {
  const kueri = kueriInput.value.trim();
  if (!kueri) {
    alert("Tulis pertanyaan dulu ya.");
    return;
  }
  const metode = metodeTerpilih();

  statusText.style.display = "block";
  statusText.className = "loading-text";
  statusText.textContent = metode === "compare"
    ? "Menjalankan Embedding & TF-IDF secara paralel..."
    : "Mencari jawaban...";
  btnCari.disabled = true;
  hasilWrapper.innerHTML = "";

  try {
    const res = await fetch("/tanya", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kueri, metode })
    });
    const data = await res.json();

    if (!res.ok) {
      throw new Error(data.error || "Terjadi kesalahan pada server.");
    }

    if (data.mode === "compare") {
      renderCompare(data);
    } else {
      renderSingle(data);
    }
    statusText.style.display = "none";
  } catch (err) {
    statusText.className = "error-text";
    statusText.textContent = "Gagal: " + err.message;
  } finally {
    btnCari.disabled = false;
  }
}

btnCari.addEventListener("click", cariJawaban);
kueriInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") cariJawaban();
});

// ============================================================
// Modal Perhitungan Manual TF-IDF
// ============================================================

function manualTableHtml(data) {
  if (!data.rincian || data.rincian.length === 0) {
    return `<p class="loading-text">Tidak ada term yang cocok pada kueri ini.</p>`;
  }
  const rows = data.rincian.map((r) => `
    <tr>
      <td>${escapeHtml(r.term)}</td>
      <td>${r.tf}</td>
      <td>${r.df}</td>
      <td>${r.idf_manual}</td>
      <td>${r.tfidf_manual}</td>
      <td>${r.idf_sklearn !== null ? r.idf_sklearn : "-"}</td>
      <td class="${r.cocok ? "match" : "mismatch"}">${r.cocok ? "Cocok ✓" : "Tidak ada di vocab"}</td>
    </tr>
  `).join("");

  return `
    <p style="font-size:0.85rem; color:#6b7268;"><strong>Rumus:</strong> ${escapeHtml(data.rumus)}</p>
    <table class="manual-table">
      <thead>
        <tr>
          <th>Term</th><th>TF</th><th>DF</th><th>IDF (manual)</th>
          <th>TF&times;IDF (manual)</th><th>IDF (sklearn)</th><th>Status</th>
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

async function bukaPerhitunganManual() {
  const kueri = kueriInput.value.trim();
  if (!kueri) {
    alert("Tulis pertanyaan dulu di kotak pencarian.");
    return;
  }
  modalContent.innerHTML = `<p class="loading-text">Menghitung...</p>`;
  modalOverlay.classList.add("open");

  try {
    const res = await fetch("/manual_tfidf", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kueri })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Gagal menghitung.");
    modalContent.innerHTML = manualTableHtml(data);
  } catch (err) {
    modalContent.innerHTML = `<p class="error-text">Gagal: ${escapeHtml(err.message)}</p>`;
  }
}

btnManual.addEventListener("click", bukaPerhitunganManual);
btnTutupModal.addEventListener("click", () => modalOverlay.classList.remove("open"));
modalOverlay.addEventListener("click", (e) => {
  if (e.target === modalOverlay) modalOverlay.classList.remove("open");
});
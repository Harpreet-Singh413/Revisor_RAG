const DEFAULT_API_BASE = "https://revisor-rag.onrender.com";
const STORAGE_API_KEY = "revisor_api_base";
const STORAGE_HISTORY_KEY = "revisor_search_history";
const MAX_HISTORY = 10;

const els = {
  statusPill: document.getElementById("statusPill"),
  statusDot: document.getElementById("statusDot"),
  statusText: document.getElementById("statusText"),
  settingsBar: document.getElementById("settingsBar"),
  toggleSettingsBtn: document.getElementById("toggleSettingsBtn"),
  apiBaseInput: document.getElementById("apiBaseInput"),
  saveApiBtn: document.getElementById("saveApiBtn"),
  searchForm: document.getElementById("searchForm"),
  queryInput: document.getElementById("queryInput"),
  searchBtn: document.getElementById("searchBtn"),
  searchBtnLabel: document.getElementById("searchBtnLabel"),
  searchSpinner: document.getElementById("searchSpinner"),
  welcomeState: document.getElementById("welcomeState"),
  loadingState: document.getElementById("loadingState"),
  notFoundState: document.getElementById("notFoundState"),
  notFoundTitle: document.getElementById("notFoundTitle"),
  errorState: document.getElementById("errorState"),
  errorMessage: document.getElementById("errorMessage"),
  resultCard: document.getElementById("resultCard"),
  ytPlayer: document.getElementById("ytPlayer"),
  resTimestamp: document.getElementById("resTimestamp"),
  resScore: document.getElementById("resScore"),
  resQuery: document.getElementById("resQuery"),
  resTitle: document.getElementById("resTitle"),
  resDesc: document.getElementById("resDesc"),
  replayTimestampBtn: document.getElementById("replayTimestampBtn"),
  replayLabel: document.getElementById("replayLabel"),
  copyUrlBtn: document.getElementById("copyUrlBtn"),
  openYoutubeLink: document.getElementById("openYoutubeLink"),
  historyEmpty: document.getElementById("historyEmpty"),
  historyList: document.getElementById("historyList"),
  clearHistoryBtn: document.getElementById("clearHistoryBtn"),
  openCatalogBtn: document.getElementById("openCatalogBtn"),
  checkCoverageBtn: document.getElementById("checkCoverageBtn"),
  catalogBackdrop: document.getElementById("catalogBackdrop"),
  closeCatalogBtn: document.getElementById("closeCatalogBtn"),
  catalogSummary: document.getElementById("catalogSummary"),
  catalogFilterInput: document.getElementById("catalogFilterInput"),
  catalogList: document.getElementById("catalogList"),
};

let apiBase = (localStorage.getItem(STORAGE_API_KEY) || DEFAULT_API_BASE).replace(/\/+$/, "");
let currentResult = null;
let catalogVideos = [];
let activeFilter = "all";

els.apiBaseInput.value = apiBase;

function setViewState(viewName) {
  const views = {
    welcome: els.welcomeState,
    loading: els.loadingState,
    notFound: els.notFoundState,
    error: els.errorState,
    result: els.resultCard,
  };
  Object.entries(views).forEach(([name, node]) => {
    node.classList.toggle("hidden", name !== viewName);
  });
}

function setLoading(isLoading) {
  els.searchBtn.disabled = isLoading;
  els.searchSpinner.classList.toggle("hidden", !isLoading);
  els.searchBtnLabel.textContent = isLoading ? "Searching..." : "Find Timestamp";
  if (isLoading) {
    setViewState("loading");
  }
}

function extractVideoId(data) {
  if (data.video_id) return data.video_id;
  if (!data.video_url) return null;
  try {
    const url = new URL(data.video_url);
    return url.searchParams.get("v");
  } catch {
    return null;
  }
}

function loadYouTubeAt(videoId, seconds) {
  if (!videoId) {
    els.ytPlayer.removeAttribute("src");
    return;
  }
  const start = Math.max(0, Number(seconds) || 0);
  // Resetting src ensures the iframe jumps cleanly even when replaying the same video.
  els.ytPlayer.src = `https://www.youtube.com/embed/${encodeURIComponent(videoId)}?start=${start}&autoplay=1&rel=0`;
}

function renderResult(data) {
  currentResult = data;
  if (!data.found) {
    els.notFoundTitle.textContent = `No lecture found for "${data.query}"`;
    setViewState("notFound");
    return;
  }

  const videoId = extractVideoId(data);
  const ts = data.timestamp || "00:00";
  els.resTimestamp.textContent = ts;
  els.replayLabel.textContent = ts;
  els.resScore.textContent = `Score ${data.score ?? "—"}`;
  els.resQuery.textContent = data.query;
  els.resTitle.textContent = data.video_title || "Untitled Lecture";
  els.resDesc.textContent = data.description || "";
  els.openYoutubeLink.href = data.video_url || "#";
  els.copyUrlBtn.textContent = "Copy Timestamp Link";

  loadYouTubeAt(videoId, data.seconds || 0);
  setViewState("result");
}

function getHistory() {
  try {
    return JSON.parse(localStorage.getItem(STORAGE_HISTORY_KEY) || "[]");
  } catch {
    return [];
  }
}

function saveToHistory(result) {
  if (!result || !result.found) return;
  const existing = getHistory().filter(
    (item) => item.query.toLowerCase() !== result.query.toLowerCase()
  );
  existing.unshift(result);
  localStorage.setItem(
    STORAGE_HISTORY_KEY,
    JSON.stringify(existing.slice(0, MAX_HISTORY))
  );
  renderHistory();
}

function renderHistory() {
  const items = getHistory();
  els.historyList.innerHTML = "";
  els.historyEmpty.classList.toggle("hidden", items.length > 0);

  items.forEach((item) => {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "history-item";
    btn.innerHTML = `
      <div class="history-item-top">
        <span></span>
        <span class="history-time"></span>
      </div>
      <div class="history-video"></div>
    `;
    btn.querySelector(".history-item-top span:first-child").textContent = item.query;
    btn.querySelector(".history-time").textContent = item.timestamp || "00:00";
    btn.querySelector(".history-video").textContent = item.video_title || "";
    btn.addEventListener("click", () => {
      els.queryInput.value = item.query;
      renderResult(item);
    });
    li.appendChild(btn);
    els.historyList.appendChild(li);
  });
}

async function checkHealth() {
  els.statusDot.classList.remove("online", "offline");
  els.statusText.textContent = "Connecting...";
  try {
    const res = await fetch(`${apiBase}/health`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    els.statusDot.classList.add("online");
    els.statusText.textContent = `Online · ${data.indexed_videos}/${data.total_playlist_videos} videos · ${data.total_chunks} chunks`;
  } catch {
    els.statusDot.classList.add("offline");
    els.statusText.textContent = "API Offline";
  }
}

async function runSearch(query) {
  const trimmed = query.trim();
  if (!trimmed) return;

  els.queryInput.value = trimmed;
  setLoading(true);
  try {
    const res = await fetch(`${apiBase}/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: trimmed }),
    });
    if (!res.ok) {
      throw new Error(`Server returned HTTP ${res.status}`);
    }
    const data = await res.json();
    renderResult(data);
    saveToHistory(data);
  } catch (err) {
    els.errorMessage.textContent = `${err.message} (API: ${apiBase})`;
    setViewState("error");
  } finally {
    setLoading(false);
  }
}

function renderCatalog() {
  const filterText = els.catalogFilterInput.value.trim().toLowerCase();
  const filtered = catalogVideos.filter((v) => {
    if (activeFilter === "indexed" && !v.indexed) return false;
    if (activeFilter === "missing" && v.indexed) return false;
    if (filterText && !v.title.toLowerCase().includes(filterText)) return false;
    return true;
  });

  els.catalogList.innerHTML = "";
  if (filtered.length === 0) {
    const empty = document.createElement("li");
    empty.className = "history-empty";
    empty.textContent = "No matching lectures.";
    els.catalogList.appendChild(empty);
    return;
  }

  filtered.forEach((v) => {
    const li = document.createElement("li");
    li.className = `catalog-row${v.indexed ? " clickable" : ""}`;
    const titleWrap = document.createElement("div");
    titleWrap.className = "catalog-row-title";

    const orderSpan = document.createElement("span");
    orderSpan.className = "catalog-order";
    orderSpan.textContent = `#${v.video_order}`;

    const textNode = document.createTextNode(v.title);
    titleWrap.append(orderSpan, textNode);

    const pill = document.createElement("span");
    pill.className = `catalog-pill ${v.indexed ? "ok" : "missing"}`;
    pill.textContent = v.indexed ? `${v.chunks} chunks` : "Missing";

    li.append(titleWrap, pill);

    if (v.indexed) {
      li.title = "Click to search this lecture topic";
      li.addEventListener("click", () => {
        closeCatalog();
        runSearch(v.title);
      });
    }
    els.catalogList.appendChild(li);
  });
}

async function openCatalog() {
  els.catalogBackdrop.classList.remove("hidden");
  if (catalogVideos.length === 0) {
    els.catalogSummary.textContent = "Loading playlist status...";
    try {
      const res = await fetch(`${apiBase}/videos`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      catalogVideos = data.videos || [];
      const indexedCount = catalogVideos.filter((v) => v.indexed).length;
      els.catalogSummary.textContent = `${indexedCount} of ${catalogVideos.length} playlist videos indexed`;
      renderCatalog();
    } catch (err) {
      els.catalogSummary.textContent = `Could not load catalog (${err.message})`;
    }
  }
}

function closeCatalog() {
  els.catalogBackdrop.classList.add("hidden");
}

els.searchForm.addEventListener("submit", (e) => {
  e.preventDefault();
  runSearch(els.queryInput.value);
});

document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => runSearch(chip.dataset.query));
});

els.replayTimestampBtn.addEventListener("click", () => {
  if (!currentResult) return;
  loadYouTubeAt(extractVideoId(currentResult), currentResult.seconds || 0);
});

els.copyUrlBtn.addEventListener("click", async () => {
  if (!currentResult?.video_url) return;
  try {
    await navigator.clipboard.writeText(currentResult.video_url);
    els.copyUrlBtn.textContent = "Copied!";
    setTimeout(() => {
      els.copyUrlBtn.textContent = "Copy Timestamp Link";
    }, 1500);
  } catch {
    els.copyUrlBtn.textContent = "Copy failed";
  }
});

els.clearHistoryBtn.addEventListener("click", () => {
  localStorage.removeItem(STORAGE_HISTORY_KEY);
  renderHistory();
});

els.toggleSettingsBtn.addEventListener("click", () => {
  els.settingsBar.classList.toggle("hidden");
});

els.saveApiBtn.addEventListener("click", () => {
  apiBase = els.apiBaseInput.value.trim().replace(/\/+$/, "") || DEFAULT_API_BASE;
  localStorage.setItem(STORAGE_API_KEY, apiBase);
  catalogVideos = [];
  checkHealth();
});

els.openCatalogBtn.addEventListener("click", openCatalog);
els.checkCoverageBtn.addEventListener("click", openCatalog);
els.closeCatalogBtn.addEventListener("click", closeCatalog);
els.catalogBackdrop.addEventListener("click", (e) => {
  if (e.target === els.catalogBackdrop) closeCatalog();
});

els.catalogFilterInput.addEventListener("input", renderCatalog);
document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    tab.classList.add("active");
    activeFilter = tab.dataset.filter;
    renderCatalog();
  });
});

document.addEventListener("keydown", (e) => {
  if (e.key === "/" && document.activeElement !== els.queryInput && document.activeElement !== els.catalogFilterInput) {
    e.preventDefault();
    els.queryInput.focus();
  } else if (e.key === "Escape" && !els.catalogBackdrop.classList.contains("hidden")) {
    closeCatalog();
  }
});

renderHistory();
checkHealth();

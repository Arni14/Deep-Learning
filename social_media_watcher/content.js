const SEEN_ATTR = "data-mindful-watcher-seen";
const results = new Map(); // text-prefix key -> { flagged, reason }

function extractPostText(article) {
  const altTexts = Array.from(article.querySelectorAll("img[alt]"))
    .map((img) => img.alt)
    .filter(Boolean);
  const visibleText = article.innerText || "";
  return [visibleText, ...altTexts].join("\n").trim();
}

function postKey(text) {
  return text.slice(0, 200);
}

function applyFlagOverlay(article, reason) {
  if (article.querySelector(".mindful-watcher-overlay")) return;
  article.classList.add("mindful-watcher-flagged");
  article.style.position = article.style.position || "relative";

  const overlay = document.createElement("div");
  overlay.className = "mindful-watcher-overlay";

  const label = document.createElement("div");
  label.className = "mindful-watcher-label";
  label.textContent = `⚠️ ${reason}`;

  const button = document.createElement("button");
  button.className = "mindful-watcher-reveal";
  button.textContent = "Show anyway";
  button.addEventListener("click", (e) => {
    e.stopPropagation();
    article.classList.remove("mindful-watcher-flagged");
    overlay.remove();
  });

  overlay.appendChild(label);
  overlay.appendChild(button);
  article.appendChild(overlay);
}

function recordStats(flagged) {
  chrome.storage.local.get(["stats"], ({ stats }) => {
    const s = stats || { analyzed: 0, flagged: 0 };
    s.analyzed += 1;
    if (flagged) s.flagged += 1;
    chrome.storage.local.set({ stats: s });
  });
}

function analyzeArticle(article) {
  const text = extractPostText(article);
  if (!text || text.length < 5) return;
  const key = postKey(text);

  const cached = results.get(key);
  if (cached) {
    if (cached.flagged) applyFlagOverlay(article, cached.reason);
    return;
  }

  chrome.storage.local.get(["enabled"], ({ enabled }) => {
    if (enabled === false) return;
    chrome.runtime.sendMessage({ type: "ANALYZE_POST", text }, (result) => {
      if (!result || result.error) return;
      results.set(key, result);
      recordStats(result.flagged);
      if (result.flagged) applyFlagOverlay(article, result.reason || "Flagged by your goals");
    });
  });
}

const intersectionObserver = new IntersectionObserver(
  (entries) => {
    for (const entry of entries) {
      if (entry.isIntersecting) analyzeArticle(entry.target);
    }
  },
  { threshold: 0.3 }
);

function watchFeed() {
  document.querySelectorAll("article").forEach((article) => {
    if (!article.hasAttribute(SEEN_ATTR)) {
      article.setAttribute(SEEN_ATTR, "1");
      intersectionObserver.observe(article);
    }
  });
}

new MutationObserver(() => watchFeed()).observe(document.body, { childList: true, subtree: true });
watchFeed();

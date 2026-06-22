const SEEN_ATTR = "data-mindful-watcher-seen";
const results = new Map(); // text-prefix key -> { flagged, reason }

function extractContainerText(container) {
  const altTexts = Array.from(container.querySelectorAll("img[alt]"))
    .map((img) => img.alt)
    .filter(Boolean);
  const visibleText = container.innerText || "";
  return [visibleText, ...altTexts].join("\n").trim();
}

function postKey(text) {
  return text.slice(0, 200);
}

function applyFlagOverlay(container, reason) {
  if (container.querySelector(".mindful-watcher-overlay")) return;
  container.classList.add("mindful-watcher-flagged");
  container.style.position = container.style.position || "relative";

  container.querySelectorAll("video").forEach((video) => video.pause());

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
    container.classList.remove("mindful-watcher-flagged");
    overlay.remove();
    container.querySelectorAll("video").forEach((video) => video.play().catch(() => {}));
  });

  overlay.appendChild(label);
  overlay.appendChild(button);
  container.appendChild(overlay);
}

function recordStats(flagged) {
  chrome.storage.local.get(["stats"], ({ stats }) => {
    const s = stats || { analyzed: 0, flagged: 0 };
    s.analyzed += 1;
    if (flagged) s.flagged += 1;
    chrome.storage.local.set({ stats: s });
  });
}

function analyzeContainer(container) {
  const text = extractContainerText(container);
  if (!text || text.length < 5) return;
  const key = postKey(text);

  const cached = results.get(key);
  if (cached) {
    if (cached.flagged) applyFlagOverlay(container, cached.reason);
    return;
  }

  chrome.storage.local.get(["enabled"], ({ enabled }) => {
    if (enabled === false) return;
    chrome.runtime.sendMessage({ type: "ANALYZE_POST", text }, (result) => {
      if (!result || result.error) return;
      results.set(key, result);
      recordStats(result.flagged);
      if (result.flagged) applyFlagOverlay(container, result.reason || "Flagged by your goals");
    });
  });
}

const intersectionObserver = new IntersectionObserver(
  (entries) => {
    for (const entry of entries) {
      if (entry.isIntersecting) analyzeContainer(entry.target);
    }
  },
  { threshold: 0.3 }
);

function watchFeedPosts() {
  document.querySelectorAll("article").forEach((article) => {
    if (!article.hasAttribute(SEEN_ATTR)) {
      article.setAttribute(SEEN_ATTR, "1");
      intersectionObserver.observe(article);
    }
  });
}

// Reels (the standalone Reels viewer, and the Reels tab) don't use `article`
// tags — each reel is a full-viewport slide in a vertically scrolling list
// with obfuscated class names. We find the slide by walking up from each
// <video> until we hit an ancestor that's roughly full-viewport sized, which
// is stable regardless of Instagram's class name changes.
function findReelSlide(video) {
  let el = video.parentElement;
  while (el && el !== document.body) {
    if (el.offsetHeight >= window.innerHeight * 0.8) return el;
    el = el.parentElement;
  }
  return null;
}

function watchReels() {
  document.querySelectorAll("video").forEach((video) => {
    if (video.closest("article")) return; // already handled as a feed post
    const slide = findReelSlide(video);
    if (!slide || slide.hasAttribute(SEEN_ATTR)) return;
    slide.setAttribute(SEEN_ATTR, "1");
    intersectionObserver.observe(slide);
  });
}

function watchAll() {
  watchFeedPosts();
  watchReels();
}

new MutationObserver(() => watchAll()).observe(document.body, { childList: true, subtree: true });
watchAll();

const goalsEl = document.getElementById("goals");
const apiKeyEl = document.getElementById("apiKey");
const enabledEl = document.getElementById("enabled");
const statsEl = document.getElementById("stats");
const saveEl = document.getElementById("save");

function renderStats(stats) {
  const s = stats || { analyzed: 0, flagged: 0 };
  statsEl.textContent = `Analyzed ${s.analyzed} posts this session, flagged ${s.flagged}.`;
}

chrome.storage.local.get(["goals", "apiKey", "enabled", "stats"], (data) => {
  goalsEl.value = data.goals || "";
  apiKeyEl.value = data.apiKey || "";
  enabledEl.checked = data.enabled !== false;
  renderStats(data.stats);
});

saveEl.addEventListener("click", () => {
  chrome.storage.local.set(
    { goals: goalsEl.value, apiKey: apiKeyEl.value, enabled: enabledEl.checked },
    () => {
      saveEl.textContent = "Saved";
      setTimeout(() => (saveEl.textContent = "Save"), 1000);
    }
  );
});

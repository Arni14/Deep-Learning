const MODEL = "claude-haiku-4-5-20251001";
const DEFAULT_GOALS =
  "Avoid outrage-bait, manufactured controversy, and content designed to provoke anger or comparison rather than inform or connect.";

async function classifyPost(text) {
  const { apiKey, goals } = await chrome.storage.local.get(["apiKey", "goals"]);
  if (!apiKey) {
    return { flagged: false, reason: "No API key set", error: true };
  }

  const system = `You help someone scroll social media mindfully. They've described what they want less of and what they're trying to get out of their time on social media. Given the text content of a single post (caption, image alt text, visible comments), decide whether it is outrage-bait, manufactured engagement/controversy, or otherwise works against their stated goals below.

User's stated goals / things they want less of:
"""
${goals || DEFAULT_GOALS}
"""

Respond with ONLY a JSON object, no other text: {"flagged": boolean, "reason": "one short sentence (<=15 words) written directly to the user explaining why"}`;

  const res = await fetch("https://api.anthropic.com/v1/messages", {
    method: "POST",
    headers: {
      "content-type": "application/json",
      "x-api-key": apiKey,
      "anthropic-version": "2023-06-01",
      "anthropic-dangerous-direct-browser-access": "true",
    },
    body: JSON.stringify({
      model: MODEL,
      max_tokens: 200,
      system,
      messages: [
        { role: "user", content: `Post content:\n"""\n${text.slice(0, 4000)}\n"""` },
      ],
    }),
  });

  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`Claude API error ${res.status}: ${errText}`);
  }

  const data = await res.json();
  const raw = data.content?.[0]?.text ?? "{}";
  const jsonMatch = raw.match(/\{[\s\S]*\}/);
  return JSON.parse(jsonMatch ? jsonMatch[0] : raw);
}

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.type !== "ANALYZE_POST") return;
  classifyPost(message.text)
    .then((result) => sendResponse(result))
    .catch((err) => sendResponse({ flagged: false, reason: err.message, error: true }));
  return true;
});

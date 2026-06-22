# Mindful Scroll — Social Media Outrage-Bait Watcher

A Chrome extension that watches your Instagram feed as you scroll and flags
posts that look like outrage-bait, manufactured controversy, or anything
else that works against goals you've set for yourself — using Claude as a
live judge rather than a fixed classifier, so the criteria are whatever you
describe in plain language.

## How it works

- A content script watches the feed (`article` elements) as posts scroll
  into view, and pulls their visible text: caption, image alt text, and any
  comments rendered on screen.
- Reels are detected separately: each reel slide is a full-viewport `video`
  container rather than an `article`, so the content script walks up from
  every `<video>` to the nearest ancestor that's roughly viewport-sized and
  treats that as the post. This is more durable than chasing Instagram's
  obfuscated class names.
- That text, plus your stated goals, is sent to a background service worker,
  which asks Claude (`claude-haiku-4-5`) to decide whether the post is
  outrage-bait / against your goals, and why.
- Flagged posts get blurred in place with a one-line reason and a
  "Show anyway" button. Flagged reels also get paused so they don't keep
  autoplaying behind the blur; clicking "Show anyway" resumes them.

## Setup

1. Go to `chrome://extensions`, enable **Developer mode**, click
   **Load unpacked**, and select this `social_media_watcher/` folder.
2. Click the extension icon, paste an
   [Anthropic API key](https://console.anthropic.com/settings/keys) into the
   popup, and write a short description of what you want less of (e.g.
   "Less outrage-bait, comparison content, and comment arguments — I want to
   feel calm and just see friends' updates").
3. Check **Watching enabled** and click **Save**.
4. Browse `instagram.com` normally.

## Known limitations

- Instagram's DOM uses obfuscated, frequently-changing class names, so
  extraction relies on the stable `article` tag and raw `innerText` rather
  than precise field parsing — noisy UI text (like counts and timestamps)
  rides along with the actual content, which Claude is generally fine with.
- Home feed and Reels (standalone viewer and Reels tab) are covered; Explore
  grid and Stories aren't handled yet.
- The viewport-height heuristic used to find reel slides assumes each reel
  is rendered close to full-screen, which holds for Instagram's current
  Reels viewer but could need adjusting if their layout changes.
- Your API key is stored in `chrome.storage.local` (unencrypted, local to
  your browser profile) — don't use this on a shared machine.
- Each newly-seen post costs one Claude API call; re-renders of the same
  post (e.g. scrolling back up) are deduplicated by content, not DOM node,
  so they don't trigger duplicate calls.

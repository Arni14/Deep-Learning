import Anthropic from '@anthropic-ai/sdk';
import type { Log } from './db';

const client = new Anthropic({ apiKey: process.env.ANTHROPIC_API_KEY });

export async function generateInsight(
  goals: string | null,
  logs: Log[]
): Promise<string> {
  const logsText = logs
    .map((log) => {
      const parts: string[] = [`Date: ${log.date}`];
      if (log.workout?.trim())     parts.push(`Movement: ${log.workout}`);
      if (log.meals?.trim())       parts.push(`Nourishment: ${log.meals}`);
      if (log.sleep_hours != null) {
        const sleepLine = `Sleep: ${log.sleep_hours}h${log.sleep_notes?.trim() ? ` — ${log.sleep_notes}` : ''}`;
        parts.push(sleepLine);
      }
      if (log.journal?.trim())     parts.push(`Journal: ${log.journal}`);
      return parts.join('\n');
    })
    .join('\n\n---\n\n');

  const goalsSection = goals?.trim()
    ? `Their goals, in their own words:\n"${goals}"\n\n`
    : `They haven't shared specific goals yet — just focus on their patterns and offer gentle observations.\n\n`;

  const prompt = `You are a warm, thoughtful wellness companion. Someone has been tracking their daily life — movement, food, sleep, and inner thoughts — and they want to hear your honest, caring reflections.

${goalsSection}Their recent logs (past ${logs.length} days):
${logsText || '(No logs yet.)'}

Write a personal insight for them. Structure it like this:

1. Open with a genuine observation about the overall picture (2–3 sentences). Be specific to what they've shared — no generic fluff.

2. **What's going well** — name 2–3 specific things worth celebrating or building on.

3. **Worth exploring** — offer 2–3 gentle, actionable suggestions. Frame these as possibilities, not prescriptions.

4. Close with one warm, encouraging thought that feels personal to their situation.

Tone: like a thoughtful friend who happens to know a lot about wellbeing. Conversational, specific, non-preachy. Around 280–350 words total.`;

  const message = await client.messages.create({
    model: 'claude-opus-4-6',
    max_tokens: 1024,
    messages: [{ role: 'user', content: prompt }],
  });

  const block = message.content.find((b) => b.type === 'text');
  if (!block || block.type !== 'text') throw new Error('No text in response');
  return block.text;
}

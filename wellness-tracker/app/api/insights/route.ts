import { NextResponse } from 'next/server';
import { getInsights, saveInsight, getRecentLogs, getLatestGoal } from '@/lib/db';
import { generateInsight } from '@/lib/claude';

export async function GET() {
  try {
    const insights = getInsights();
    return NextResponse.json({ insights });
  } catch (err) {
    console.error(err);
    return NextResponse.json({ error: 'Failed to fetch insights' }, { status: 500 });
  }
}

export async function POST() {
  try {
    if (!process.env.ANTHROPIC_API_KEY) {
      return NextResponse.json(
        { error: 'ANTHROPIC_API_KEY is not set. Add it to .env.local to generate insights.' },
        { status: 503 }
      );
    }

    const goal = getLatestGoal();
    const logs = getRecentLogs(14);

    if (logs.length === 0) {
      return NextResponse.json(
        { error: 'Log at least a few days before generating an insight.' },
        { status: 400 }
      );
    }

    const content = await generateInsight(goal?.content ?? null, logs);
    const insight = saveInsight(content);
    return NextResponse.json({ insight });
  } catch (err) {
    console.error(err);
    return NextResponse.json({ error: 'Failed to generate insight' }, { status: 500 });
  }
}

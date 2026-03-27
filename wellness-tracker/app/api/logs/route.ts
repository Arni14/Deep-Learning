import { NextResponse } from 'next/server';
import { getRecentLogs, getAllLogDates, upsertLog } from '@/lib/db';

export async function GET(req: Request) {
  try {
    const { searchParams } = new URL(req.url);
    if (searchParams.get('dates') === 'all') {
      const dates = getAllLogDates();
      return NextResponse.json({ dates });
    }
    const days = parseInt(searchParams.get('days') ?? '14', 10);
    const logs = getRecentLogs(days);
    return NextResponse.json({ logs });
  } catch (err) {
    console.error(err);
    return NextResponse.json({ error: 'Failed to fetch logs' }, { status: 500 });
  }
}

export async function POST(req: Request) {
  try {
    const body = await req.json();
    const { date, workout, meals, sleep_hours, sleep_notes, journal } = body;

    if (!date || typeof date !== 'string') {
      return NextResponse.json({ error: 'date is required' }, { status: 400 });
    }

    const log = upsertLog(date, {
      workout: workout ?? undefined,
      meals: meals ?? undefined,
      sleep_hours: sleep_hours ?? undefined,
      sleep_notes: sleep_notes ?? undefined,
      journal: journal ?? undefined,
    });

    return NextResponse.json({ log });
  } catch (err) {
    console.error(err);
    return NextResponse.json({ error: 'Failed to save log' }, { status: 500 });
  }
}

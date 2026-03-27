import { NextResponse } from 'next/server';
import { getLogByDate, upsertLog } from '@/lib/db';

export async function GET(
  _req: Request,
  { params }: { params: { date: string } }
) {
  try {
    const log = getLogByDate(params.date);
    return NextResponse.json({ log });
  } catch (err) {
    console.error(err);
    return NextResponse.json({ error: 'Failed to fetch log' }, { status: 500 });
  }
}

export async function PUT(
  req: Request,
  { params }: { params: { date: string } }
) {
  try {
    const body = await req.json();
    const { workout, meals, sleep_hours, sleep_notes, journal } = body;
    const log = upsertLog(params.date, {
      workout,
      meals,
      sleep_hours,
      sleep_notes,
      journal,
    });
    return NextResponse.json({ log });
  } catch (err) {
    console.error(err);
    return NextResponse.json({ error: 'Failed to update log' }, { status: 500 });
  }
}

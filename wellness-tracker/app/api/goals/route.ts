import { NextResponse } from 'next/server';
import { getLatestGoal, upsertGoal } from '@/lib/db';

export async function GET() {
  try {
    const goal = getLatestGoal();
    return NextResponse.json({ goal });
  } catch (err) {
    console.error(err);
    return NextResponse.json({ error: 'Failed to fetch goals' }, { status: 500 });
  }
}

export async function POST(req: Request) {
  try {
    const { content } = await req.json();
    if (typeof content !== 'string' || !content.trim()) {
      return NextResponse.json({ error: 'content is required' }, { status: 400 });
    }
    const goal = upsertGoal(content.trim());
    return NextResponse.json({ goal });
  } catch (err) {
    console.error(err);
    return NextResponse.json({ error: 'Failed to save goals' }, { status: 500 });
  }
}

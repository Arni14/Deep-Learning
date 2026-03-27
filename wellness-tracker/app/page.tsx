'use client';

import { useEffect, useState } from 'react';
import Link from 'next/link';

interface Log {
  date: string;
  workout: string | null;
  meals: string | null;
  sleep_hours: number | null;
  journal: string | null;
}

interface Insight {
  id: number;
  content: string;
  created_at: string;
}

function todayISO() {
  return new Date().toISOString().split('T')[0];
}

function greeting() {
  const h = new Date().getHours();
  if (h < 12) return 'Good morning';
  if (h < 17) return 'Good afternoon';
  return 'Good evening';
}

function formatDate(iso: string) {
  return new Date(iso + 'T12:00:00').toLocaleDateString('en-US', {
    weekday: 'long', month: 'long', day: 'numeric',
  });
}

function last7Days() {
  return Array.from({ length: 7 }, (_, i) => {
    const d = new Date();
    d.setDate(d.getDate() - (6 - i));
    return d.toISOString().split('T')[0];
  });
}

function shortDay(iso: string) {
  return new Date(iso + 'T12:00:00').toLocaleDateString('en-US', { weekday: 'short' });
}

export default function Dashboard() {
  const [logs, setLogs] = useState<Log[]>([]);
  const [latestInsight, setLatestInsight] = useState<Insight | null>(null);
  const [loading, setLoading] = useState(true);

  const today = todayISO();
  const days = last7Days();

  useEffect(() => {
    Promise.all([
      fetch('/api/logs?days=7').then((r) => r.json()),
      fetch('/api/insights').then((r) => r.json()),
    ]).then(([logData, insightData]) => {
      setLogs(logData.logs ?? []);
      setLatestInsight(insightData.insights?.[0] ?? null);
      setLoading(false);
    });
  }, []);

  const loggedDates = new Set(logs.map((l) => l.date));
  const todayLog = logs.find((l) => l.date === today);
  const loggedCount = logs.length;

  return (
    <div className="space-y-10">
      {/* Header */}
      <div>
        <p className="section-label mb-1">{formatDate(today)}</p>
        <h1 className="font-serif text-4xl text-stone-800">{greeting()}</h1>
      </div>

      {/* Today CTA */}
      <div className="card p-6">
        {loading ? (
          <div className="h-8 bg-warm-100 rounded animate-pulse w-1/2" />
        ) : todayLog ? (
          <div className="flex items-center justify-between">
            <div>
              <p className="font-medium text-stone-700">You've checked in today.</p>
              <p className="text-sm text-stone-400 mt-0.5">
                {[
                  todayLog.workout && 'movement',
                  todayLog.meals && 'nourishment',
                  todayLog.sleep_hours && 'rest',
                  todayLog.journal && 'journal',
                ]
                  .filter(Boolean)
                  .join(' · ')}
              </p>
            </div>
            <Link
              href="/log"
              className="text-sm text-sage-600 hover:text-sage-700 font-medium"
            >
              Edit →
            </Link>
          </div>
        ) : (
          <div className="flex items-center justify-between">
            <p className="text-stone-500">Ready to check in for today?</p>
            <Link
              href="/log"
              className="bg-sage-500 hover:bg-sage-600 text-white text-sm font-medium px-5 py-2.5 rounded-xl transition-colors"
            >
              Log today
            </Link>
          </div>
        )}
      </div>

      {/* Week strip */}
      <div>
        <p className="section-label mb-3">This week</p>
        <div className="flex gap-2">
          {days.map((day) => {
            const hasLog = loggedDates.has(day);
            const isToday = day === today;
            return (
              <Link
                key={day}
                href={`/log?date=${day}`}
                className={`flex-1 flex flex-col items-center py-3 rounded-xl text-xs font-medium transition-colors ${
                  isToday
                    ? hasLog
                      ? 'bg-sage-500 text-white'
                      : 'bg-sage-100 text-sage-700 border-2 border-dashed border-sage-300'
                    : hasLog
                    ? 'bg-warm-200 text-stone-600'
                    : 'bg-warm-100 text-warm-400'
                }`}
              >
                <span>{shortDay(day)}</span>
                <span className="mt-1">{hasLog ? '·' : ''}</span>
              </Link>
            );
          })}
        </div>
      </div>

      {/* Latest insight */}
      <div>
        <p className="section-label mb-3">Latest insight</p>
        {loading ? (
          <div className="card p-6 space-y-2">
            {[1, 2, 3].map((i) => (
              <div key={i} className="h-4 bg-warm-100 rounded animate-pulse" style={{ width: `${80 - i * 10}%` }} />
            ))}
          </div>
        ) : latestInsight ? (
          <div className="card p-6">
            <p className="text-xs text-warm-400 mb-3">
              {new Date(latestInsight.created_at).toLocaleDateString('en-US', {
                month: 'long', day: 'numeric',
              })}
            </p>
            <p className="text-stone-600 leading-relaxed line-clamp-4">
              {latestInsight.content.split('\n')[0]}
            </p>
            <Link
              href="/insights"
              className="inline-block mt-4 text-sm text-sage-600 hover:text-sage-700 font-medium"
            >
              Read full insight →
            </Link>
          </div>
        ) : (
          <div className="card p-6 flex items-center justify-between">
            <p className="text-stone-400 text-sm">
              {loggedCount >= 2
                ? 'Ready to reflect on your progress?'
                : 'Log a few days, then get your first insight.'}
            </p>
            {loggedCount >= 2 && (
              <Link
                href="/insights"
                className="text-sm text-sage-600 hover:text-sage-700 font-medium"
              >
                Generate →
              </Link>
            )}
          </div>
        )}
      </div>

      {/* Quick links */}
      <div className="grid grid-cols-3 gap-3">
        {[
          { href: '/log',      emoji: '📋', label: 'Log entry'   },
          { href: '/goals',    emoji: '🎯', label: 'Your goals'  },
          { href: '/insights', emoji: '✨', label: 'Insights'    },
        ].map(({ href, emoji, label }) => (
          <Link
            key={href}
            href={href}
            className="card p-4 flex flex-col items-center gap-2 hover:border-sage-200 hover:shadow-md transition-all"
          >
            <span className="text-2xl">{emoji}</span>
            <span className="text-xs font-medium text-stone-500">{label}</span>
          </Link>
        ))}
      </div>
    </div>
  );
}

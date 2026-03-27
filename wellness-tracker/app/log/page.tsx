'use client';

import { useEffect, useState, useCallback } from 'react';
import { useSearchParams, useRouter } from 'next/navigation';
import { Suspense } from 'react';

function todayISO() {
  return new Date().toISOString().split('T')[0];
}

function formatDisplay(iso: string) {
  return new Date(iso + 'T12:00:00').toLocaleDateString('en-US', {
    weekday: 'long', month: 'long', day: 'numeric',
  });
}

interface FormState {
  workout: string;
  meals: string;
  sleep_hours: string;
  sleep_notes: string;
  journal: string;
}

function LogForm() {
  const searchParams = useSearchParams();
  const router = useRouter();

  const [date, setDate] = useState(searchParams?.get('date') ?? todayISO());
  const [form, setForm] = useState<FormState>({
    workout: '', meals: '', sleep_hours: '', sleep_notes: '', journal: '',
  });
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadLog = useCallback(async (d: string) => {
    setLoading(true);
    setSaved(false);
    try {
      const res = await fetch(`/api/logs/${d}`);
      const data = await res.json();
      if (data.log) {
        setForm({
          workout:     data.log.workout     ?? '',
          meals:       data.log.meals       ?? '',
          sleep_hours: data.log.sleep_hours != null ? String(data.log.sleep_hours) : '',
          sleep_notes: data.log.sleep_notes ?? '',
          journal:     data.log.journal     ?? '',
        });
      } else {
        setForm({ workout: '', meals: '', sleep_hours: '', sleep_notes: '', journal: '' });
      }
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { loadLog(date); }, [date, loadLog]);

  function set(field: keyof FormState, value: string) {
    setForm((prev) => ({ ...prev, [field]: value }));
    setSaved(false);
  }

  async function handleSave() {
    setSaving(true);
    setError(null);
    try {
      const payload = {
        date,
        workout:     form.workout     || null,
        meals:       form.meals       || null,
        sleep_hours: form.sleep_hours ? parseFloat(form.sleep_hours) : null,
        sleep_notes: form.sleep_notes || null,
        journal:     form.journal     || null,
      };
      const res = await fetch('/api/logs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const d = await res.json();
        throw new Error(d.error ?? 'Save failed');
      }
      setSaved(true);
      setTimeout(() => router.push('/'), 800);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Something went wrong');
    } finally {
      setSaving(false);
    }
  }

  const hasContent = Object.values(form).some((v) => v.trim() !== '');

  const sections = [
    {
      key: 'workout' as const,
      icon: '🏃',
      title: 'Movement',
      placeholder:
        "What did you do for your body today? A workout, a walk, stretching -- whatever it was. Or nothing, and that is okay too.",
      rows: 3,
    },
    {
      key: 'meals' as const,
      icon: '🥗',
      title: 'Nourishment',
      placeholder:
        "What did you eat and drink today? No need to be precise — just the general vibe. Good energy? Grabbed whatever was around?",
      rows: 3,
    },
    {
      key: 'journal' as const,
      icon: '✍️',
      title: 'Mind',
      placeholder:
        "How are you doing? What's on your mind? What was hard today? What felt good? This space is just for you.",
      rows: 5,
    },
  ];

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="flex items-start justify-between gap-4">
        <div>
          <h1 className="font-serif text-4xl text-stone-800">
            {formatDisplay(date)}
          </h1>
          <p className="text-stone-400 text-sm mt-1">
            {date === todayISO() ? 'Today' : ''}
          </p>
        </div>
        <input
          type="date"
          value={date}
          max={todayISO()}
          onChange={(e) => setDate(e.target.value)}
          className="text-sm text-stone-500 bg-warm-100 border border-warm-200 rounded-lg px-3 py-2 outline-none focus:ring-2 focus:ring-sage-200"
        />
      </div>

      {loading ? (
        <div className="space-y-4">
          {[160, 140, 200].map((h, i) => (
            <div key={i} className="card p-6 animate-pulse">
              <div className="h-4 bg-warm-100 rounded w-24 mb-3" />
              <div className="bg-warm-50 rounded-lg" style={{ height: h }} />
            </div>
          ))}
        </div>
      ) : (
        <div className="space-y-4">
          {/* Text sections */}
          {sections.map(({ key, icon, title, placeholder, rows }) => (
            <div key={key} className="card p-6">
              <div className="flex items-center gap-2 mb-3">
                <span>{icon}</span>
                <span className="font-medium text-stone-700">{title}</span>
              </div>
              <textarea
                value={form[key]}
                onChange={(e) => set(key, e.target.value)}
                placeholder={placeholder}
                rows={rows}
                className="w-full text-stone-700 placeholder:text-warm-300 bg-warm-50 rounded-xl p-4 resize-none outline-none focus:ring-2 focus:ring-sage-200 leading-relaxed text-sm"
              />
            </div>
          ))}

          {/* Sleep — special section */}
          <div className="card p-6">
            <div className="flex items-center gap-2 mb-4">
              <span>😴</span>
              <span className="font-medium text-stone-700">Rest</span>
            </div>
            <div className="flex items-center gap-3 mb-4">
              <label className="text-sm text-stone-500 whitespace-nowrap">Hours slept</label>
              <input
                type="number"
                value={form.sleep_hours}
                onChange={(e) => set('sleep_hours', e.target.value)}
                min={0}
                max={24}
                step={0.5}
                placeholder="7.5"
                className="w-24 text-center bg-warm-50 border border-warm-200 rounded-xl px-3 py-2 text-stone-700 outline-none focus:ring-2 focus:ring-sage-200 text-sm"
              />
            </div>
            <textarea
              value={form.sleep_notes}
              onChange={(e) => set('sleep_notes', e.target.value)}
              placeholder="How did you sleep? Quality, how rested you felt, anything notable."
              rows={2}
              className="w-full text-stone-700 placeholder:text-warm-300 bg-warm-50 rounded-xl p-4 resize-none outline-none focus:ring-2 focus:ring-sage-200 leading-relaxed text-sm"
            />
          </div>
        </div>
      )}

      {/* Save */}
      {!loading && (
        <div className="flex items-center gap-4">
          <button
            onClick={handleSave}
            disabled={saving || !hasContent}
            className="bg-sage-500 hover:bg-sage-600 disabled:opacity-40 disabled:cursor-not-allowed text-white font-medium px-6 py-2.5 rounded-xl transition-colors"
          >
            {saving ? 'Saving…' : saved ? 'Saved ✓' : 'Save entry'}
          </button>
          {error && <span className="text-sm text-red-400">{error}</span>}
          {!hasContent && (
            <span className="text-sm text-warm-400">
              Fill in at least one section to save.
            </span>
          )}
        </div>
      )}
    </div>
  );
}

export default function LogPage() {
  return (
    <Suspense fallback={<div className="text-stone-400">Loading…</div>}>
      <LogForm />
    </Suspense>
  );
}

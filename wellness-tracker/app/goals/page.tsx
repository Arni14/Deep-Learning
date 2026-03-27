'use client';

import { useEffect, useRef, useState } from 'react';

export default function GoalsPage() {
  const [content, setContent] = useState('');
  const [savedAt, setSavedAt] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [status, setStatus] = useState<'idle' | 'saved' | 'error'>('idle');
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    fetch('/api/goals')
      .then((r) => r.json())
      .then((data) => {
        if (data.goal) {
          setContent(data.goal.content);
          setSavedAt(data.goal.updated_at);
        }
      });
  }, []);

  async function save() {
    if (!content.trim()) return;
    setSaving(true);
    setStatus('idle');
    try {
      const res = await fetch('/api/goals', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ content }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error);
      setSavedAt(data.goal.updated_at);
      setStatus('saved');
      setTimeout(() => setStatus('idle'), 2500);
    } catch {
      setStatus('error');
    } finally {
      setSaving(false);
    }
  }

  function formatSaved(iso: string) {
    const d = new Date(iso);
    return d.toLocaleDateString('en-US', { month: 'long', day: 'numeric' }) +
      ' at ' + d.toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit' });
  }

  return (
    <div className="space-y-8">
      <div>
        <h1 className="font-serif text-4xl text-stone-800 mb-2">
          What are you working towards?
        </h1>
        <p className="text-stone-400 leading-relaxed">
          Write it however feels natural — vague feelings, specific targets,
          or anything in between. This isn't a form to fill out; it's just
          a place to think out loud.
        </p>
      </div>

      <div className="card p-6">
        <textarea
          ref={textareaRef}
          value={content}
          onChange={(e) => setContent(e.target.value)}
          placeholder={`e.g. "I want to have more energy during the day. I've been neglecting sleep and I know it. I also want to move my body more — not necessarily intense workouts, just not sitting all day. And I'd like to eat more real food. I keep telling myself I'll meal prep but I never do."`}
          className="w-full text-stone-700 placeholder:text-warm-300 bg-transparent resize-none outline-none leading-relaxed text-base"
          style={{ minHeight: '220px' }}
        />
      </div>

      <div className="flex items-center gap-4">
        <button
          onClick={save}
          disabled={saving || !content.trim()}
          className="bg-sage-500 hover:bg-sage-600 disabled:opacity-40 disabled:cursor-not-allowed text-white font-medium px-6 py-2.5 rounded-xl transition-colors"
        >
          {saving ? 'Saving…' : 'Save goals'}
        </button>

        <span
          className={`text-sm transition-opacity duration-300 ${
            status === 'saved'
              ? 'text-sage-500 opacity-100'
              : status === 'error'
              ? 'text-red-400 opacity-100'
              : 'opacity-0'
          }`}
        >
          {status === 'saved' ? 'Saved.' : 'Something went wrong.'}
        </span>

        {savedAt && status === 'idle' && (
          <span className="text-sm text-warm-400">
            Last saved {formatSaved(savedAt)}
          </span>
        )}
      </div>

      <div className="border-t border-warm-200 pt-6">
        <p className="text-sm text-stone-400 leading-relaxed">
          Your goals are used to give context to your insights — the AI will
          compare what you've been doing against what you said you want, and
          reflect that back to you honestly and kindly.
        </p>
      </div>
    </div>
  );
}

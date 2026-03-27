import Database from 'better-sqlite3';
import path from 'path';
import fs from 'fs';

const DATA_DIR = path.join(process.cwd(), 'data');

if (!fs.existsSync(DATA_DIR)) {
  fs.mkdirSync(DATA_DIR, { recursive: true });
}

let _db: Database.Database | null = null;

export function getDb(): Database.Database {
  if (!_db) {
    _db = new Database(path.join(DATA_DIR, 'wellness.db'));
    _db.pragma('journal_mode = WAL');
    migrate(_db);
  }
  return _db;
}

function migrate(db: Database.Database) {
  db.exec(`
    CREATE TABLE IF NOT EXISTS goals (
      id         INTEGER PRIMARY KEY AUTOINCREMENT,
      content    TEXT    NOT NULL,
      created_at TEXT    NOT NULL DEFAULT (datetime('now')),
      updated_at TEXT    NOT NULL DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS logs (
      id           INTEGER PRIMARY KEY AUTOINCREMENT,
      date         TEXT    NOT NULL UNIQUE,
      workout      TEXT,
      meals        TEXT,
      sleep_hours  REAL,
      sleep_notes  TEXT,
      journal      TEXT,
      created_at   TEXT    NOT NULL DEFAULT (datetime('now')),
      updated_at   TEXT    NOT NULL DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS insights (
      id         INTEGER PRIMARY KEY AUTOINCREMENT,
      content    TEXT    NOT NULL,
      created_at TEXT    NOT NULL DEFAULT (datetime('now'))
    );
  `);
}

// ── Goals ────────────────────────────────────────────────────────────────────

export interface Goal {
  id: number;
  content: string;
  created_at: string;
  updated_at: string;
}

export function getLatestGoal(): Goal | null {
  return getDb()
    .prepare('SELECT * FROM goals ORDER BY updated_at DESC LIMIT 1')
    .get() as Goal | null;
}

export function upsertGoal(content: string): Goal {
  const db = getDb();
  const existing = getLatestGoal();
  if (existing) {
    db.prepare(
      "UPDATE goals SET content = ?, updated_at = datetime('now') WHERE id = ?"
    ).run(content, existing.id);
    return getLatestGoal()!;
  }
  const result = db
    .prepare('INSERT INTO goals (content) VALUES (?)')
    .run(content);
  return db
    .prepare('SELECT * FROM goals WHERE id = ?')
    .get(result.lastInsertRowid) as Goal;
}

// ── Logs ─────────────────────────────────────────────────────────────────────

export interface Log {
  id: number;
  date: string;
  workout: string | null;
  meals: string | null;
  sleep_hours: number | null;
  sleep_notes: string | null;
  journal: string | null;
  created_at: string;
  updated_at: string;
}

export function getLogByDate(date: string): Log | null {
  return getDb()
    .prepare('SELECT * FROM logs WHERE date = ?')
    .get(date) as Log | null;
}

export function getRecentLogs(days = 14): Log[] {
  return getDb()
    .prepare(
      `SELECT * FROM logs
       WHERE date >= date('now', '-${days} days')
       ORDER BY date DESC`
    )
    .all() as Log[];
}

export function getAllLogDates(): string[] {
  return (
    getDb()
      .prepare('SELECT date FROM logs ORDER BY date DESC')
      .all() as { date: string }[]
  ).map((r) => r.date);
}

export interface LogInput {
  workout?: string;
  meals?: string;
  sleep_hours?: number | null;
  sleep_notes?: string;
  journal?: string;
}

export function upsertLog(date: string, input: LogInput): Log {
  const db = getDb();
  const existing = getLogByDate(date);
  if (existing) {
    db.prepare(
      `UPDATE logs SET
        workout     = ?,
        meals       = ?,
        sleep_hours = ?,
        sleep_notes = ?,
        journal     = ?,
        updated_at  = datetime('now')
       WHERE date = ?`
    ).run(
      input.workout ?? existing.workout,
      input.meals ?? existing.meals,
      input.sleep_hours !== undefined ? input.sleep_hours : existing.sleep_hours,
      input.sleep_notes ?? existing.sleep_notes,
      input.journal ?? existing.journal,
      date
    );
  } else {
    db.prepare(
      `INSERT INTO logs (date, workout, meals, sleep_hours, sleep_notes, journal)
       VALUES (?, ?, ?, ?, ?, ?)`
    ).run(
      date,
      input.workout ?? null,
      input.meals ?? null,
      input.sleep_hours ?? null,
      input.sleep_notes ?? null,
      input.journal ?? null
    );
  }
  return getLogByDate(date)!;
}

// ── Insights ──────────────────────────────────────────────────────────────────

export interface Insight {
  id: number;
  content: string;
  created_at: string;
}

export function saveInsight(content: string): Insight {
  const db = getDb();
  const result = db
    .prepare('INSERT INTO insights (content) VALUES (?)')
    .run(content);
  return db
    .prepare('SELECT * FROM insights WHERE id = ?')
    .get(result.lastInsertRowid) as Insight;
}

export function getInsights(limit = 10): Insight[] {
  return getDb()
    .prepare('SELECT * FROM insights ORDER BY created_at DESC LIMIT ?')
    .all(limit) as Insight[];
}

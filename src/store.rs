//! History: every dictation, its parts, and the exact audio each part sent.
//!
//! ```text
//! <root>/history.db
//! <root>/dictations/2026-11-30/20261130-153012-a1b2/001.flac …   (what each request sent)
//! <root>/dictations/2026-11-30/20261130-153012-a1b2/live.pcm      (only while recording)
//! ```
//!
//! A dictation reaches the database with its first part; one that ends
//! without any leaves nothing behind.

use std::hash::BuildHasher;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

use anyhow::{Context, Result};
use jiff::{Timestamp, ZonedDateTime};
use rusqlite::{Connection, OptionalExtension, params};

use crate::stt::Transcript;

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS dictations (
    id         TEXT PRIMARY KEY,
    dir        TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at   TEXT,
    -- recording | done | cancelled | recovered
    status     TEXT NOT NULL DEFAULT 'recording'
);
CREATE TABLE IF NOT EXISTS parts (
    dictation_id      TEXT NOT NULL REFERENCES dictations(id),
    seq               INTEGER NOT NULL,
    start_ms          INTEGER NOT NULL,
    end_ms            INTEGER NOT NULL,
    -- what was asked for; NULL is auto-detect
    language          TEXT,
    -- file name in the dictation's dir; NULL once retention removed it
    audio             TEXT,
    bytes             INTEGER NOT NULL,
    -- pending | done | failed
    status            TEXT NOT NULL DEFAULT 'pending',
    attempts          INTEGER NOT NULL DEFAULT 0,
    error             TEXT,
    provider          TEXT,
    model             TEXT,
    raw_text          TEXT,
    text              TEXT,
    detected_language TEXT,
    avg_logprob       REAL,
    no_speech_prob    REAL,
    latency_ms        INTEGER,
    PRIMARY KEY (dictation_id, seq)
);
";

/// A dictation in progress.
#[derive(Debug, Clone)]
pub struct Dictation {
    pub id: String,
    pub dir: PathBuf,
    started_at: Timestamp,
}

impl Dictation {
    /// Raw 16 kHz mono s16le, appended while recording. No header, so a
    /// crash at any point leaves a readable file.
    pub fn live_audio(&self) -> PathBuf {
        self.dir.join("live.pcm")
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PartRow {
    pub seq: u32,
    pub start: Duration,
    pub end: Duration,
    pub language: Option<String>,
    pub audio: Option<PathBuf>,
    pub status: String,
    pub attempts: u32,
    pub error: Option<String>,
    pub raw_text: Option<String>,
    pub text: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DictationRow {
    pub id: String,
    pub started_at: String,
    pub status: String,
    pub parts: u32,
    pub failed: u32,
    pub text: String,
}

/// How a part was transcribed.
pub struct Done<'a> {
    pub provider: &'a str,
    pub model: &'a str,
    pub transcript: &'a Transcript,
    /// Final cleaned/polished text (may be empty if filtered out).
    pub text: &'a str,
    pub attempts: u32,
    pub latency: Duration,
}

pub struct Store {
    db: Mutex<Connection>,
    root: PathBuf,
}

impl Store {
    pub fn open(root: &Path) -> Result<Self> {
        std::fs::create_dir_all(root).with_context(|| format!("creating {}", root.display()))?;
        let db = Connection::open(root.join("history.db"))?;
        db.pragma_update(None, "journal_mode", "WAL")?;
        db.execute_batch(SCHEMA)?;
        ensure_column(&db, "parts", "raw_text", "TEXT")?;
        Ok(Self {
            db: Mutex::new(db),
            root: root.to_owned(),
        })
    }

    fn db(&self) -> std::sync::MutexGuard<'_, Connection> {
        self.db.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Starts a dictation: picks its id and makes its directory.
    pub fn begin(&self) -> Result<Dictation> {
        let now = ZonedDateTime::now();
        let salt = std::collections::hash_map::RandomState::new().hash_one(now.timestamp());
        let id = format!("{}-{:04x}", now.strftime("%Y%m%d-%H%M%S"), salt & 0xffff);
        let dir = self
            .root
            .join("dictations")
            .join(now.strftime("%Y-%m-%d").to_string())
            .join(&id);
        std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
        Ok(Dictation {
            id,
            dir,
            started_at: now.timestamp(),
        })
    }

    /// Saves a part's audio and records it as pending; the first part also
    /// records the dictation. Returns the audio's path.
    pub fn add_part(
        &self,
        d: &Dictation,
        seq: u32,
        start: Duration,
        end: Duration,
        language: Option<&str>,
        flac: &[u8],
    ) -> Result<PathBuf> {
        let name = format!("{seq:03}.flac");
        let path = d.dir.join(&name);
        let mut file = std::fs::File::create(&path)?;
        file.write_all(flac)?;
        file.sync_data()?;

        let db = self.db();
        db.execute(
            "INSERT OR IGNORE INTO dictations (id, dir, started_at) VALUES (?1, ?2, ?3)",
            params![d.id, d.dir.to_string_lossy(), d.started_at.to_string()],
        )?;
        db.execute(
            "INSERT INTO parts (dictation_id, seq, start_ms, end_ms, language, audio, bytes)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                d.id,
                seq,
                start.as_millis() as i64,
                end.as_millis() as i64,
                language,
                name,
                flac.len() as i64
            ],
        )?;
        Ok(path)
    }

    pub fn part_done(&self, id: &str, seq: u32, done: &Done) -> Result<()> {
        let t = done.transcript;
        self.db().execute(
            "UPDATE parts SET status = 'done', error = NULL, provider = ?3, model = ?4,
                 raw_text = ?5, text = ?6, detected_language = ?7, avg_logprob = ?8,
                 no_speech_prob = ?9, attempts = attempts + ?10, latency_ms = ?11
             WHERE dictation_id = ?1 AND seq = ?2",
            params![
                id,
                seq,
                done.provider,
                done.model,
                t.text,
                done.text,
                t.language,
                t.avg_logprob,
                t.no_speech_prob,
                done.attempts,
                done.latency.as_millis() as i64
            ],
        )?;
        Ok(())
    }

    pub fn part_failed(&self, id: &str, seq: u32, error: &str, attempts: u32) -> Result<()> {
        self.db().execute(
            "UPDATE parts SET status = 'failed', error = ?3, attempts = attempts + ?4
             WHERE dictation_id = ?1 AND seq = ?2",
            params![id, seq, error, attempts],
        )?;
        Ok(())
    }

    /// Ends a dictation. One without parts is removed without a trace.
    pub fn finish(&self, d: &Dictation, status: &str) -> Result<()> {
        let _ = std::fs::remove_file(d.live_audio());
        let recorded = self.db().execute(
            "UPDATE dictations SET status = ?2, ended_at = ?3 WHERE id = ?1",
            params![d.id, status, Timestamp::now().to_string()],
        )?;
        if recorded == 0 {
            remove_dir_and_empty_parents(&d.dir, &self.root);
        }
        Ok(())
    }

    /// Dictations a crash interrupted (their `live.pcm` is still there), each
    /// with where its saved parts end. Their unfinished parts are marked
    /// failed, so `imla retry` can pick them up.
    pub fn interrupted(&self) -> Result<Vec<(Dictation, Duration)>> {
        let mut found = Vec::new();
        let days = self.root.join("dictations");
        for day in std::fs::read_dir(&days).into_iter().flatten().flatten() {
            for dir in std::fs::read_dir(day.path())
                .into_iter()
                .flatten()
                .flatten()
            {
                let live = dir.path().join("live.pcm");
                let Ok(meta) = std::fs::metadata(&live) else {
                    continue;
                };
                let id = dir.file_name().to_string_lossy().into_owned();
                let db = self.db();
                db.execute(
                    "UPDATE parts SET status = 'failed', error = 'interrupted'
                     WHERE dictation_id = ?1 AND status = 'pending'",
                    [&id],
                )?;
                let end_ms: Option<i64> = db.query_row(
                    "SELECT max(end_ms) FROM parts WHERE dictation_id = ?1",
                    [&id],
                    |r| r.get(0),
                )?;
                let started_at = meta
                    .created()
                    .or_else(|_| meta.modified())
                    .ok()
                    .and_then(|t| Timestamp::try_from(t).ok())
                    .unwrap_or_else(Timestamp::now);
                found.push((
                    Dictation {
                        id,
                        dir: dir.path(),
                        started_at,
                    },
                    Duration::from_millis(end_ms.unwrap_or(0) as u64),
                ));
            }
        }
        Ok(found)
    }

    /// Most recent first.
    pub fn list(&self, limit: u32) -> Result<Vec<DictationRow>> {
        let db = self.db();
        let mut stmt = db.prepare(
            "SELECT d.id, d.started_at, d.status, count(p.seq),
                    sum(p.status = 'failed'),
                    coalesce(group_concat(nullif(p.text, ''), ' '), '')
             FROM dictations d LEFT JOIN parts p ON p.dictation_id = d.id
             GROUP BY d.id ORDER BY d.started_at DESC, d.id DESC LIMIT ?1",
        )?;
        let rows = stmt.query_map([limit], |r| {
            Ok(DictationRow {
                id: r.get(0)?,
                started_at: r.get(1)?,
                status: r.get(2)?,
                parts: r.get(3)?,
                failed: r.get::<_, Option<u32>>(4)?.unwrap_or(0),
                text: r.get(5)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn parts(&self, id: &str) -> Result<Vec<PartRow>> {
        let db = self.db();
        let dir: Option<String> = db
            .query_row("SELECT dir FROM dictations WHERE id = ?1", [id], |r| {
                r.get(0)
            })
            .optional()?;
        let Some(dir) = dir else {
            anyhow::bail!("no dictation {id}");
        };
        let mut stmt = db.prepare(
            "SELECT seq, start_ms, end_ms, language, audio, status, attempts, error, raw_text, text
             FROM parts WHERE dictation_id = ?1 ORDER BY seq",
        )?;
        let rows = stmt.query_map([id], |r| {
            Ok(PartRow {
                seq: r.get(0)?,
                start: Duration::from_millis(r.get::<_, i64>(1)? as u64),
                end: Duration::from_millis(r.get::<_, i64>(2)? as u64),
                language: r.get(3)?,
                audio: r
                    .get::<_, Option<String>>(4)?
                    .map(|a| Path::new(&dir).join(a)),
                status: r.get(5)?,
                attempts: r.get(6)?,
                error: r.get(7)?,
                raw_text: r.get(8)?,
                text: r.get(9)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Deletes audio older than `keep` and then, oldest first, until the rest
    /// fits in `max_bytes`. Text is kept. Returns the bytes freed.
    pub fn apply_retention(&self, keep: Duration, max_bytes: u64) -> Result<u64> {
        let cutoff = Timestamp::now() - jiff::SignedDuration::try_from(keep)?;
        let db = self.db();
        let mut stmt = db.prepare(
            "SELECT d.id, d.dir, d.started_at, sum(p.bytes)
             FROM dictations d JOIN parts p ON p.dictation_id = d.id
             WHERE p.audio IS NOT NULL AND d.status != 'recording'
             GROUP BY d.id ORDER BY d.started_at",
        )?;
        let dictations: Vec<(String, String, String, i64)> = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?
            .collect::<rusqlite::Result<_>>()?;
        drop(stmt);

        let mut total: u64 = dictations.iter().map(|d| d.3 as u64).sum();
        let mut freed = 0;
        for (id, dir, started_at, bytes) in dictations {
            let old = started_at.parse::<Timestamp>().is_ok_and(|t| t < cutoff);
            if !old && total <= max_bytes {
                break;
            }
            let mut stmt = db
                .prepare("SELECT audio FROM parts WHERE dictation_id = ?1 AND audio IS NOT NULL")?;
            let files: Vec<String> = stmt
                .query_map([&id], |r| r.get(0))?
                .collect::<rusqlite::Result<_>>()?;
            for file in files {
                let _ = std::fs::remove_file(Path::new(&dir).join(file));
            }
            db.execute(
                "UPDATE parts SET audio = NULL WHERE dictation_id = ?1",
                [&id],
            )?;
            remove_dir_and_empty_parents(Path::new(&dir), &self.root);
            total -= bytes as u64;
            freed += bytes as u64;
        }
        Ok(freed)
    }
}

/// Adds `column` to `table` if an existing database was created before it existed.
fn ensure_column(db: &Connection, table: &str, column: &str, sql_type: &str) -> Result<()> {
    let mut stmt = db.prepare(&format!("PRAGMA table_info({table})"))?;
    let has = stmt
        .query_map([], |r| r.get::<_, String>(1))?
        .any(|name| name.as_deref() == Ok(column));
    if !has {
        db.execute(
            &format!("ALTER TABLE {table} ADD COLUMN {column} {sql_type}"),
            [],
        )?;
    }
    Ok(())
}

/// Removes `dir` if empty, then its parents up to (not including) `root`.
fn remove_dir_and_empty_parents(dir: &Path, root: &Path) {
    let mut dir = dir.to_path_buf();
    while dir.starts_with(root) && dir != root && std::fs::remove_dir(&dir).is_ok() {
        if !dir.pop() {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(name: &str) -> Self {
            let path =
                std::env::temp_dir().join(format!("imla-store-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            Self(path)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn transcript(text: &str) -> Transcript {
        Transcript {
            text: text.into(),
            language: Some("english".into()),
            avg_logprob: Some(-0.2),
            no_speech_prob: Some(0.01),
        }
    }

    fn done(t: &Transcript) -> Done<'_> {
        Done {
            provider: "groq",
            model: "turbo",
            transcript: t,
            text: &t.text,
            attempts: 1,
            latency: Duration::from_millis(300),
        }
    }

    const S: fn(u64) -> Duration = Duration::from_secs;

    #[test]
    fn a_dictation_without_parts_leaves_nothing() {
        let tmp = TempDir::new("empty");
        let store = Store::open(&tmp.0).unwrap();
        let d = store.begin().unwrap();
        std::fs::write(d.live_audio(), [0u8; 64]).unwrap();
        store.finish(&d, "done").unwrap();
        assert!(store.list(10).unwrap().is_empty());
        assert!(!tmp.0.join("dictations").exists());
    }

    #[test]
    fn parts_are_saved_and_grouped_under_their_dictation() {
        let tmp = TempDir::new("parts");
        let store = Store::open(&tmp.0).unwrap();
        let d = store.begin().unwrap();
        let audio = store
            .add_part(&d, 1, S(0), S(4), Some("en"), b"fLaC1")
            .unwrap();
        store
            .add_part(&d, 2, S(6), S(10), Some("ar"), b"fLaC2")
            .unwrap();
        assert_eq!(std::fs::read(&audio).unwrap(), b"fLaC1");
        let first = transcript("first");
        store.part_done(&d.id, 1, &done(&first)).unwrap();
        store.part_failed(&d.id, 2, "503: busy", 3).unwrap();
        store.finish(&d, "done").unwrap();

        let list = store.list(10).unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(
            (list[0].parts, list[0].failed, list[0].text.as_str()),
            (2, 1, "first")
        );
        let parts = store.parts(&d.id).unwrap();
        assert_eq!(parts[0].text.as_deref(), Some("first"));
        assert_eq!(parts[0].audio.as_deref(), Some(audio.as_path()));
        assert_eq!((parts[1].status.as_str(), parts[1].attempts), ("failed", 3));
        assert_eq!(parts[1].language.as_deref(), Some("ar"));
        assert!(!d.live_audio().exists());
    }

    #[test]
    fn retention_frees_audio_oldest_first_and_keeps_text() {
        let tmp = TempDir::new("retention");
        let store = Store::open(&tmp.0).unwrap();
        let mut ids = Vec::new();
        for i in 0..3 {
            let d = store.begin().unwrap();
            store.add_part(&d, 1, S(0), S(1), None, &[i; 100]).unwrap();
            let t = transcript(&format!("t{i}"));
            store.part_done(&d.id, 1, &done(&t)).unwrap();
            store.finish(&d, "done").unwrap();
            // Distinct, ordered start times without sleeping.
            store
                .db()
                .execute(
                    "UPDATE dictations SET started_at = ?2 WHERE id = ?1",
                    params![d.id, format!("2026-01-0{}T00:00:00Z", i + 1)],
                )
                .unwrap();
            ids.push(d.id);
        }
        // Nothing is old enough; 300 bytes must come down to 150: the two oldest go.
        let freed = store.apply_retention(S(1_000_000_000), 150).unwrap();
        assert_eq!(freed, 200);
        let audio: Vec<bool> = ids
            .iter()
            .map(|id| store.parts(id).unwrap()[0].audio.is_some())
            .collect();
        assert_eq!(audio, [false, false, true]);
        assert_eq!(store.parts(&ids[0]).unwrap()[0].text.as_deref(), Some("t0"));
        // And by age: everything is older than a day.
        assert_eq!(store.apply_retention(S(86_400), u64::MAX).unwrap(), 100);
    }
}

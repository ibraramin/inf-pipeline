//! Core-owned app SQLite (ADR 0005): conversations, messages, settings.
//! The RAG document store lives in `inf-rag`; this database owns only the
//! desktop app's own state, opened exclusively by the Tauri core.

use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConversationSummary {
    pub id: String,
    pub title: String,
    pub updated_at: i64,
    pub message_count: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MessageRow {
    pub id: i64,
    pub role: String,
    pub content: String,
    /// JSON array of citation DTOs, or `[]`.
    pub citations_json: String,
    pub abstained: bool,
    pub created_at: i64,
}

pub struct AppDb {
    conn: Connection,
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

impl AppDb {
    pub fn open(path: &Path) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let conn = Connection::open(path).map_err(|e| e.to_string())?;
        Self::init(conn)
    }

    #[cfg(test)]
    pub fn open_in_memory() -> Result<Self, String> {
        Self::init(Connection::open_in_memory().map_err(|e| e.to_string())?)
    }

    fn init(conn: Connection) -> Result<Self, String> {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS conversations (
                 id TEXT PRIMARY KEY, title TEXT NOT NULL, updated_at INTEGER NOT NULL);
             CREATE TABLE IF NOT EXISTS messages (
                 id INTEGER PRIMARY KEY,
                 conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                 role TEXT NOT NULL, content TEXT NOT NULL,
                 citations_json TEXT NOT NULL DEFAULT '[]',
                 abstained INTEGER NOT NULL DEFAULT 0,
                 created_at INTEGER NOT NULL);
             CREATE TABLE IF NOT EXISTS settings (
                 key TEXT PRIMARY KEY, value TEXT NOT NULL);",
        )
        .map_err(|e| e.to_string())?;
        // P8 migration: per-conversation config overrides (JSON, nullable).
        // Existing databases lack the column; add it when missing.
        let mut stmt = conn
            .prepare("PRAGMA table_info(conversations)")
            .map_err(|e| e.to_string())?;
        let mut rows = stmt.query([]).map_err(|e| e.to_string())?;
        let mut has_overrides = false;
        while let Some(row) = rows.next().map_err(|e| e.to_string())? {
            let name: String = row.get(1).map_err(|e| e.to_string())?;
            if name == "overrides" {
                has_overrides = true;
            }
        }
        drop(rows);
        drop(stmt);
        if !has_overrides {
            conn.execute_batch("ALTER TABLE conversations ADD COLUMN overrides TEXT;")
                .map_err(|e| e.to_string())?;
        }
        conn.execute_batch("PRAGMA foreign_keys = ON;")
            .map_err(|e| e.to_string())?;
        Ok(Self { conn })
    }

    pub fn create_conversation(&self, title: &str) -> Result<String, String> {
        let id = format!("c{}-{:x}", now_ms(), std::process::id());
        // Collision guard: same-ms creates get a suffix until unique.
        let mut candidate = id.clone();
        let mut n = 0;
        while self.conversation_exists(&candidate)? {
            n += 1;
            candidate = format!("{id}-{n}");
        }
        self.conn
            .execute(
                "INSERT INTO conversations(id, title, updated_at) VALUES (?1, ?2, ?3)",
                params![candidate, title, now_ms()],
            )
            .map_err(|e| e.to_string())?;
        Ok(candidate)
    }

    fn conversation_exists(&self, id: &str) -> Result<bool, String> {
        let n: i64 = self
            .conn
            .query_row(
                "SELECT COUNT(*) FROM conversations WHERE id = ?1",
                params![id],
                |r| r.get(0),
            )
            .map_err(|e| e.to_string())?;
        Ok(n > 0)
    }

    pub fn list_conversations(&self) -> Result<Vec<ConversationSummary>, String> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT c.id, c.title, c.updated_at, \
                 (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) \
                 FROM conversations c ORDER BY c.updated_at DESC, c.id ASC",
            )
            .map_err(|e| e.to_string())?;
        let mut rows = stmt.query([]).map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        while let Some(row) = rows.next().map_err(|e| e.to_string())? {
            out.push(ConversationSummary {
                id: row.get(0).map_err(|e| e.to_string())?,
                title: row.get(1).map_err(|e| e.to_string())?,
                updated_at: row.get(2).map_err(|e| e.to_string())?,
                message_count: row.get(3).map_err(|e| e.to_string())?,
            });
        }
        Ok(out)
    }

    pub fn load_messages(&self, conversation_id: &str) -> Result<Vec<MessageRow>, String> {
        if !self.conversation_exists(conversation_id)? {
            return Err(format!("unknown conversation {conversation_id:?}"));
        }
        let mut stmt = self
            .conn
            .prepare(
                "SELECT id, role, content, citations_json, abstained, created_at \
                 FROM messages WHERE conversation_id = ?1 ORDER BY id ASC",
            )
            .map_err(|e| e.to_string())?;
        let mut rows = stmt
            .query(params![conversation_id])
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        while let Some(row) = rows.next().map_err(|e| e.to_string())? {
            out.push(MessageRow {
                id: row.get(0).map_err(|e| e.to_string())?,
                role: row.get(1).map_err(|e| e.to_string())?,
                content: row.get(2).map_err(|e| e.to_string())?,
                citations_json: row.get(3).map_err(|e| e.to_string())?,
                abstained: row.get::<_, i64>(4).map_err(|e| e.to_string())? != 0,
                created_at: row.get(5).map_err(|e| e.to_string())?,
            });
        }
        Ok(out)
    }

    pub fn append_message(
        &self,
        conversation_id: &str,
        role: &str,
        content: &str,
        citations_json: &str,
        abstained: bool,
    ) -> Result<i64, String> {
        if !self.conversation_exists(conversation_id)? {
            return Err(format!("unknown conversation {conversation_id:?}"));
        }
        let ts = now_ms();
        self.conn
            .execute(
                "UPDATE conversations SET updated_at = ?1 WHERE id = ?2",
                params![ts, conversation_id],
            )
            .map_err(|e| e.to_string())?;
        self.conn
            .execute(
                "INSERT INTO messages(conversation_id, role, content, citations_json, abstained, created_at) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![conversation_id, role, content, citations_json, i64::from(abstained), ts],
            )
            .map_err(|e| e.to_string())?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Keep only the first `keep_count` messages (persisted order:
    /// `messages.id ASC`, the same ordering `load_messages` uses) and
    /// delete the rest. Returns the number of rows deleted.
    pub fn truncate_messages(
        &self,
        conversation_id: &str,
        keep_count: i64,
    ) -> Result<usize, String> {
        if keep_count < 0 {
            return Err(format!("keep_count must be >= 0, got {keep_count}"));
        }
        if !self.conversation_exists(conversation_id)? {
            return Err(format!("unknown conversation {conversation_id:?}"));
        }
        let deleted = self
            .conn
            .execute(
                "DELETE FROM messages WHERE conversation_id = ?1 \
                 AND id NOT IN (\
                     SELECT id FROM messages WHERE conversation_id = ?1 \
                     ORDER BY id ASC LIMIT ?2\
                 )",
                params![conversation_id, keep_count],
            )
            .map_err(|e| e.to_string())?;
        Ok(deleted)
    }

    pub fn get_conversation_override(
        &self,
        conversation_id: &str,
    ) -> Result<Option<String>, String> {
        if !self.conversation_exists(conversation_id)? {
            return Err(format!("unknown conversation {conversation_id:?}"));
        }
        let mut out: Option<Option<String>> = None;
        {
            let mut stmt = self
                .conn
                .prepare("SELECT overrides FROM conversations WHERE id = ?1")
                .map_err(|e| e.to_string())?;
            let mut rows = stmt
                .query(params![conversation_id])
                .map_err(|e| e.to_string())?;
            if let Some(row) = rows.next().map_err(|e| e.to_string())? {
                out = Some(row.get(0).map_err(|e| e.to_string())?);
            }
        }
        Ok(out.flatten())
    }

    pub fn set_conversation_override(
        &self,
        conversation_id: &str,
        override_json: Option<&str>,
    ) -> Result<(), String> {
        if !self.conversation_exists(conversation_id)? {
            return Err(format!("unknown conversation {conversation_id:?}"));
        }
        self.conn
            .execute(
                "UPDATE conversations SET overrides = ?1 WHERE id = ?2",
                params![override_json, conversation_id],
            )
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn get_setting(&self, key: &str) -> Result<Option<String>, String> {
        let mut stmt = self
            .conn
            .prepare("SELECT value FROM settings WHERE key = ?1")
            .map_err(|e| e.to_string())?;
        let mut rows = stmt.query(params![key]).map_err(|e| e.to_string())?;
        match rows.next().map_err(|e| e.to_string())? {
            Some(row) => Ok(Some(row.get(0).map_err(|e| e.to_string())?)),
            None => Ok(None),
        }
    }

    pub fn set_setting(&self, key: &str, value: &str) -> Result<(), String> {
        self.conn
            .execute(
                "INSERT INTO settings(key, value) VALUES (?1, ?2) \
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                params![key, value],
            )
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn all_settings(&self) -> Result<Vec<(String, String)>, String> {
        let mut stmt = self
            .conn
            .prepare("SELECT key, value FROM settings ORDER BY key ASC")
            .map_err(|e| e.to_string())?;
        let mut rows = stmt.query([]).map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        while let Some(row) = rows.next().map_err(|e| e.to_string())? {
            out.push((
                row.get(0).map_err(|e| e.to_string())?,
                row.get(1).map_err(|e| e.to_string())?,
            ));
        }
        Ok(out)
    }

    /// Delete-all (spec §3.1): clears conversations/messages/settings.
    pub fn delete_all(&self) -> Result<(), String> {
        self.conn
            .execute_batch("DELETE FROM messages; DELETE FROM conversations; DELETE FROM settings;")
            .map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversation_crud_and_settings_roundtrip() {
        let db = AppDb::open_in_memory().unwrap();
        let id = db.create_conversation("First").unwrap();
        let id2 = db.create_conversation("Second").unwrap();
        assert_ne!(id, id2);
        db.append_message(&id, "user", "hello", "[]", false)
            .unwrap();
        db.append_message(&id, "assistant", "hi", "[{\"chunk_id\":1}]", false)
            .unwrap();
        let msgs = db.load_messages(&id).unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[1].role, "assistant");
        assert!(msgs[1].citations_json.contains("chunk_id"));
        let list = db.list_conversations().unwrap();
        assert_eq!(list.len(), 2);
        assert_eq!(list.iter().find(|c| c.id == id).unwrap().message_count, 2);
        db.set_setting("theme", "dark").unwrap();
        db.set_setting("theme", "light").unwrap();
        assert_eq!(
            db.all_settings().unwrap(),
            vec![("theme".into(), "light".into())]
        );
        // P8 conversation override roundtrip
        assert_eq!(db.get_conversation_override(&id).unwrap(), None);
        db.set_conversation_override(&id, Some(r#"{"temperature":0.5}"#))
            .unwrap();
        assert_eq!(
            db.get_conversation_override(&id).unwrap().as_deref(),
            Some(r#"{"temperature":0.5}"#)
        );
        db.set_conversation_override(&id, None).unwrap();
        assert_eq!(db.get_conversation_override(&id).unwrap(), None);
        assert!(db.get_conversation_override("nope").is_err());
        assert!(db.load_messages("nope").is_err());
        assert!(db.append_message("nope", "user", "x", "[]", false).is_err());
        db.delete_all().unwrap();
        assert!(db.list_conversations().unwrap().is_empty());
        assert!(db.all_settings().unwrap().is_empty());
    }

    #[test]
    fn truncate_messages_keeps_first_in_persisted_order() {
        let db = AppDb::open_in_memory().unwrap();
        let id = db.create_conversation("Truncate").unwrap();
        db.append_message(&id, "user", "first", "[]", false)
            .unwrap();
        db.append_message(&id, "assistant", "second", "[]", false)
            .unwrap();
        db.append_message(&id, "user", "third", "[]", false)
            .unwrap();
        // keep=1: deletes the newer two, first message unchanged.
        assert_eq!(db.truncate_messages(&id, 1).unwrap(), 2);
        let msgs = db.load_messages(&id).unwrap();
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].content, "first");
        // keep beyond current count deletes nothing.
        assert_eq!(db.truncate_messages(&id, 5).unwrap(), 0);
        assert_eq!(db.load_messages(&id).unwrap().len(), 1);
        // keep=0 empties the conversation (but it still exists).
        assert_eq!(db.truncate_messages(&id, 0).unwrap(), 1);
        assert!(db.load_messages(&id).unwrap().is_empty());
        // Unknown conversation and negative keep_count are errors.
        assert!(db.truncate_messages("nope", 1).is_err());
        assert!(db.truncate_messages(&id, -1).is_err());
    }
}

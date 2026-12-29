use std::ops::ControlFlow;
use std::path::Path;

use rusqlite::{Connection, OpenFlags};

use crate::{BagFile, RawMessage, Result};

/// A `.db3` file: an SQLite database whose `messages` table holds the serialized messages.
pub(crate) struct Sqlite(Connection);

impl Sqlite {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let flags = OpenFlags::SQLITE_OPEN_READ_ONLY;
        Ok(Self(Connection::open_with_flags(path, flags)?))
    }
}

impl BagFile for Sqlite {
    fn start_time(&self) -> Result<Option<i64>> {
        let sql = "SELECT min(timestamp) FROM messages";
        Ok(self.0.query_row(sql, [], |row| row.get(0))?)
    }

    fn read(
        &mut self,
        topics: [&str; 2],
        visit: &mut dyn FnMut(RawMessage) -> Result<ControlFlow<()>>,
    ) -> Result<ControlFlow<()>> {
        let mut statement = self.0.prepare(
            "SELECT messages.timestamp, topics.name, topics.type, messages.data
             FROM messages JOIN topics ON messages.topic_id = topics.id
             WHERE topics.name IN (?1, ?2) ORDER BY messages.timestamp, messages.id",
        )?;
        let mut rows = statement.query(topics)?;
        while let Some(row) = rows.next()? {
            let message = RawMessage {
                received: row.get(0)?,
                topic: row.get_ref(1)?.as_str()?,
                type_name: row.get_ref(2)?.as_str()?,
                data: row.get_ref(3)?.as_blob()?,
            };
            if visit(message)?.is_break() {
                return Ok(ControlFlow::Break(()));
            }
        }
        Ok(ControlFlow::Continue(()))
    }
}

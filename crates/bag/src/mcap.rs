use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::ControlFlow;
use std::path::Path;

use mcap::Summary;
use mcap::sans_io::indexed_reader::{IndexedReadEvent, IndexedReader, IndexedReaderOptions};
use mcap::sans_io::summary_reader::{SummaryReadEvent, SummaryReader};

use crate::{BagFile, RawMessage, Result};

/// An `.mcap` file: chunks of messages, which can be compressed, and a summary at the end that says
/// where each chunk is and which topics and times it holds.
///
/// Only the chunks in use are in memory. Bags can be larger than the RAM of a robot.
pub(crate) struct Mcap {
    file: File,
    summary: Summary,
}

impl Mcap {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let mut reader = SummaryReader::new();
        while let Some(event) = reader.next_event() {
            match event? {
                SummaryReadEvent::ReadRequest(length) => {
                    let read = file.read(reader.insert(length))?;
                    reader.notify_read(read);
                }
                SummaryReadEvent::SeekRequest(to) => reader.notify_seeked(file.seek(to)?),
            }
        }
        // Without this check such a file would look empty.
        let summary = reader.finish().filter(|s| !s.chunk_indexes.is_empty());
        let summary = summary.ok_or("no chunk index, try `mcap recover`")?;
        Ok(Self { file, summary })
    }
}

impl BagFile for Mcap {
    fn start_time(&self) -> Result<Option<i64>> {
        let chunks = self.summary.chunk_indexes.iter();
        Ok(chunks.map(|chunk| chunk.message_start_time as i64).min())
    }

    fn read(
        &mut self,
        topics: [&str; 2],
        visit: &mut dyn FnMut(RawMessage) -> Result<ControlFlow<()>>,
    ) -> Result<ControlFlow<()>> {
        // The default order is by receive time.
        let options = IndexedReaderOptions::new().include_topics(topics);
        let mut reader = IndexedReader::new_with_options(&self.summary, options)?;
        let mut chunk = Vec::new();
        while let Some(event) = reader.next_event() {
            match event? {
                IndexedReadEvent::ReadChunkRequest { offset, length } => {
                    self.file.seek(SeekFrom::Start(offset))?;
                    chunk.resize(length, 0);
                    self.file.read_exact(&mut chunk)?;
                    reader.insert_chunk_record_data(offset, &chunk)?;
                }
                IndexedReadEvent::Message { header, data } => {
                    let channel = &self.summary.channels[&header.channel_id];
                    // The reader ignores the filter if the file has none of the topics.
                    if !topics.contains(&channel.topic.as_str()) {
                        continue;
                    }
                    let message = RawMessage {
                        received: header.log_time as i64,
                        topic: &channel.topic,
                        type_name: channel.schema.as_ref().map_or("", |schema| &schema.name),
                        data,
                    };
                    if visit(message)?.is_break() {
                        return Ok(ControlFlow::Break(()));
                    }
                }
            }
        }
        Ok(ControlFlow::Continue(()))
    }
}

// SPDX-License-Identifier: Apache-2.0

use std::io::Write;

use anyhow::{Result, anyhow};

const REPLACEMENT_CHARACTER: char = '\u{FFFD}';

pub(crate) struct StreamingTextPrinter {
    eos_token_ids: Vec<u32>,
    committed: Vec<u32>,
    pending_eos: Vec<u32>,
    printed: String,
    last_decoded: String,
}

impl StreamingTextPrinter {
    pub(crate) fn new(eos_token_ids: Vec<u32>) -> Self {
        Self {
            eos_token_ids,
            committed: Vec::new(),
            pending_eos: Vec::new(),
            printed: String::new(),
            last_decoded: String::new(),
        }
    }

    pub(crate) fn push_token<D, W>(&mut self, token: u32, decode: &D, sink: &mut W) -> Result<()>
    where
        D: Fn(&[u32]) -> Result<String>,
        W: Write,
    {
        if self.eos_token_ids.contains(&token) {
            self.pending_eos.push(token);
            return Ok(());
        }
        if !self.pending_eos.is_empty() {
            self.committed.append(&mut self.pending_eos);
        }
        self.committed.push(token);
        let decoded = decode(&self.committed)?;
        self.emit_safe_prefix(&decoded, sink)
    }

    pub(crate) fn finish<W: Write>(&mut self, sink: &mut W) -> Result<()> {
        self.pending_eos.clear();
        let last_decoded = std::mem::take(&mut self.last_decoded);
        if !last_decoded.starts_with(self.printed.as_str()) {
            return Err(anyhow!("tokenizer decode changed already printed output"));
        }
        let remainder = &last_decoded[self.printed.len()..];
        if !remainder.is_empty() {
            write_chunk(sink, remainder)?;
            self.printed.push_str(remainder);
        }
        write_chunk(sink, "\n")
    }

    fn emit_safe_prefix<W: Write>(&mut self, decoded: &str, sink: &mut W) -> Result<()> {
        self.last_decoded = decoded.to_string();
        let safe_text = &decoded[..safe_text_len(decoded)];
        if !safe_text.starts_with(self.printed.as_str()) {
            return Err(anyhow!("tokenizer decode changed already printed output"));
        }
        let remainder = &safe_text[self.printed.len()..];
        if remainder.is_empty() {
            return Ok(());
        }
        write_chunk(sink, remainder)?;
        self.printed.push_str(remainder);
        Ok(())
    }
}

pub(crate) struct StreamingTokenIdPrinter<W: Write> {
    sink: W,
}

impl<W: Write> StreamingTokenIdPrinter<W> {
    pub(crate) fn new(sink: W) -> Self {
        Self { sink }
    }

    pub(crate) fn push_token(&mut self, token: u32) -> Result<()> {
        writeln!(self.sink, "{token}")?;
        self.sink.flush()?;
        Ok(())
    }
}

fn safe_text_len(text: &str) -> usize {
    let mut end = text.len();
    while let Some(prefix) = text[..end].strip_suffix(REPLACEMENT_CHARACTER) {
        end = prefix.len();
    }
    end
}

fn write_chunk<W: Write>(sink: &mut W, chunk: &str) -> Result<()> {
    sink.write_all(chunk.as_bytes())?;
    sink.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::{self, Write};

    use anyhow::{Result, anyhow, bail};

    use super::{
        REPLACEMENT_CHARACTER, StreamingTextPrinter, StreamingTokenIdPrinter, safe_text_len,
    };

    const EOS_ID: u32 = 2;
    const HELLO_ID: u32 = 4;
    const WORLD_ID: u32 = 5;

    #[derive(Default)]
    struct RecordingSink {
        pending: Vec<u8>,
        chunks: Vec<String>,
        fail_writes: bool,
    }

    impl Write for RecordingSink {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            if self.fail_writes {
                return Err(io::Error::other("sink write failed"));
            }
            self.pending.extend_from_slice(buffer);
            Ok(buffer.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            let chunk = String::from_utf8(std::mem::take(&mut self.pending))
                .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
            if !chunk.is_empty() {
                self.chunks.push(chunk);
            }
            Ok(())
        }
    }

    impl RecordingSink {
        fn joined(&self) -> String {
            self.chunks.concat()
        }
    }

    fn fixture_decode(tokens: &[u32]) -> Result<String> {
        let mut text = String::new();
        for token in tokens {
            match *token {
                HELLO_ID => text.push_str("hello"),
                WORLD_ID => text.push_str(" world"),
                other => bail!("unexpected token {other}"),
            }
        }
        Ok(text)
    }

    #[test]
    fn streams_incremental_text_and_drops_trailing_eos() {
        let decode = fixture_decode;
        let mut printer = StreamingTextPrinter::new(vec![EOS_ID]);
        let mut sink = RecordingSink::default();

        for token in [HELLO_ID, WORLD_ID, EOS_ID, EOS_ID] {
            printer
                .push_token(token, &decode, &mut sink)
                .expect("push token");
        }
        printer.finish(&mut sink).expect("finish stream");

        assert_eq!(sink.chunks, vec!["hello", " world", "\n"]);
        assert_eq!(sink.joined(), "hello world\n");
    }

    #[test]
    fn commits_interior_eos_before_later_tokens() {
        let decode = |tokens: &[u32]| -> Result<String> {
            let mut text = String::new();
            for token in tokens {
                match *token {
                    EOS_ID => {}
                    HELLO_ID => text.push_str("hello"),
                    WORLD_ID => text.push_str(" world"),
                    other => bail!("unexpected token {other}"),
                }
            }
            Ok(text)
        };
        let mut printer = StreamingTextPrinter::new(vec![EOS_ID]);
        let mut sink = RecordingSink::default();

        for token in [HELLO_ID, EOS_ID, WORLD_ID, EOS_ID, EOS_ID] {
            printer
                .push_token(token, &decode, &mut sink)
                .expect("push token");
        }
        printer.finish(&mut sink).expect("finish stream");

        assert_eq!(sink.joined(), "hello world\n");
    }

    #[test]
    fn defers_incomplete_utf8_markers_and_flushes_char_boundaries() {
        let decode = |tokens: &[u32]| -> Result<String> {
            match tokens {
                [10] => Ok(format!("a{REPLACEMENT_CHARACTER}")),
                [10, 11] => Ok("aé".to_string()),
                other => Err(anyhow!("unexpected tokens {other:?}")),
            }
        };
        let mut printer = StreamingTextPrinter::new(Vec::new());
        let mut sink = RecordingSink::default();

        printer
            .push_token(10, &decode, &mut sink)
            .expect("incomplete token");
        printer
            .push_token(11, &decode, &mut sink)
            .expect("completing token");
        printer.finish(&mut sink).expect("finish stream");

        assert_eq!(sink.chunks, vec!["a", "é", "\n"]);
        assert_eq!(sink.joined(), "aé\n");
    }

    #[test]
    fn streams_multibyte_characters_without_splitting_codepoints() {
        let decode = |tokens: &[u32]| -> Result<String> {
            match tokens {
                [20] => Ok("你".to_string()),
                [20, 21] => Ok("你好".to_string()),
                [20, 21, 22] => Ok("你好!".to_string()),
                other => Err(anyhow!("unexpected tokens {other:?}")),
            }
        };
        let mut printer = StreamingTextPrinter::new(Vec::new());
        let mut sink = RecordingSink::default();

        for token in [20, 21, 22] {
            printer
                .push_token(token, &decode, &mut sink)
                .expect("push token");
        }
        printer.finish(&mut sink).expect("finish stream");

        assert_eq!(sink.chunks, vec!["你", "好", "!", "\n"]);
        assert_eq!(sink.joined(), "你好!\n");
    }

    #[test]
    fn finish_flushes_trailing_incomplete_marker_and_empty_output_newline() {
        let decode = |_: &[u32]| -> Result<String> { Ok(format!("a{REPLACEMENT_CHARACTER}")) };
        let mut printer = StreamingTextPrinter::new(Vec::new());
        let mut sink = RecordingSink::default();
        printer
            .push_token(10, &decode, &mut sink)
            .expect("push token");
        printer.finish(&mut sink).expect("finish stream");
        assert_eq!(sink.joined(), "a\u{FFFD}\n");

        let mut empty = StreamingTextPrinter::new(Vec::new());
        let mut empty_sink = RecordingSink::default();
        empty.finish(&mut empty_sink).expect("finish empty stream");
        assert_eq!(empty_sink.chunks, vec!["\n"]);
    }

    #[test]
    fn propagates_decode_and_sink_errors() {
        let decode = |_: &[u32]| -> Result<String> { Err(anyhow!("decode failed")) };
        let mut printer = StreamingTextPrinter::new(Vec::new());
        let mut sink = RecordingSink::default();
        let error = printer
            .push_token(1, &decode, &mut sink)
            .expect_err("decode error must propagate");
        assert!(error.to_string().contains("decode failed"));
        assert!(sink.chunks.is_empty());

        let decode = |_: &[u32]| -> Result<String> { Ok("text".to_string()) };
        let mut failing_sink = RecordingSink {
            fail_writes: true,
            ..RecordingSink::default()
        };
        let error = printer
            .push_token(1, &decode, &mut failing_sink)
            .expect_err("sink write error must propagate");
        assert!(error.to_string().contains("sink write failed"));
    }

    #[test]
    fn rejects_non_monotonic_decoder_output() {
        let decode = |tokens: &[u32]| -> Result<String> {
            match tokens {
                [1] => Ok("ab".to_string()),
                _ => Ok("ac".to_string()),
            }
        };
        let mut printer = StreamingTextPrinter::new(Vec::new());
        let mut sink = RecordingSink::default();
        printer
            .push_token(1, &decode, &mut sink)
            .expect("first token");
        let error = printer
            .push_token(2, &decode, &mut sink)
            .expect_err("rewriting printed text must fail");
        assert!(error.to_string().contains("changed already printed output"));
    }

    #[test]
    fn token_id_printer_writes_one_id_per_line() {
        let mut output = Vec::new();
        {
            let mut printer = StreamingTokenIdPrinter::new(&mut output);
            for token in [4, 5, 2] {
                printer.push_token(token).expect("write token id");
            }
        }
        assert_eq!(output, b"4\n5\n2\n");

        let mut empty = Vec::new();
        {
            let mut printer = StreamingTokenIdPrinter::new(&mut empty);
            printer.push_token(0).expect("write zero id");
        }
        assert_eq!(empty, b"0\n");
    }

    #[test]
    fn safe_text_len_keeps_text_before_trailing_replacement_markers() {
        assert_eq!(safe_text_len(""), 0);
        assert_eq!(safe_text_len("hello"), 5);
        assert_eq!(safe_text_len("a\u{FFFD}"), 1);
        assert_eq!(safe_text_len("a\u{FFFD}\u{FFFD}"), 1);
        assert_eq!(safe_text_len("é"), "é".len());
    }
}

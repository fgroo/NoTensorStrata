// Zero-dependency BPE tokenizer over the pack's own files (vocab.json + merges.txt +
// tokenizer.json descriptor) — replaces the python `strata_tokenizer` PromptEncoder.
// Pipeline mirrors llama.cpp's LLAMA_VOCAB_PRE_TYPE_QWEN35 + HF byte-level BPE:
//   text -> special-token split -> pre-split (hand-coded Qwen35 alternation) -> byte-map
//   each piece -> BPE merges -> ids.  Decode: O(1) id -> raw bytes -> UTF-8.
// Coverage note: \p{L} ~= char::is_alphabetic, \p{N} ~= char::is_numeric, \s ~=
// char::is_whitespace, \p{M} ~= a common combining-mark range check. Exotic scripts may
// split differently from the reference regex; ASCII/Latin/code (the pack's target use) is exact.
use std::collections::HashMap;
use std::path::Path;

#[allow(dead_code)] // eos/pad/vocab_size are part of the pack descriptor surface
pub struct Bpe {
    /// piece (byte-mapped form, as written in vocab.json/merges.txt) -> id
    vocab: HashMap<String, u32>,
    /// merge pair "L\0R" (byte-mapped) -> rank
    ranks: HashMap<String, usize>,
    /// O(1) decode table: token id -> raw UTF-8 bytes
    id_to_bytes: Vec<Vec<u8>>,
    /// Literal special/control tokens matched before pre-splitting (longest first)
    special_tokens: Vec<(String, u32)>,
    pub eos_id: u32,
    pub pad_id: u32,
    pub vocab_size: u32,
}

/// GPT-2 byte <-> unicode mapping table (bytes_to_unicode), built from the standard rule:
/// printable/latin-1 bytes map to themselves, the rest are shifted up by 256.
fn byte_to_unicode_table() -> [char; 256] {
    let mut t = ['\0'; 256];
    let mut n: u32 = 0;
    for (b, slot) in t.iter_mut().enumerate() {
        let keep = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        *slot = if keep {
            char::from_u32(b as u32).unwrap()
        } else {
            n += 1;
            char::from_u32(256 + n - 1).unwrap()
        };
    }
    t
}

fn unicode_to_byte_map(table: &[char; 256]) -> HashMap<char, u8> {
    let mut m = HashMap::with_capacity(256);
    for (b, &c) in table.iter().enumerate() {
        m.insert(c, b as u8);
    }
    m
}

fn is_special_piece(tok: &str) -> bool {
    (tok.len() >= 5 && tok.starts_with("<|") && tok.ends_with("|>"))
        || matches!(
            tok,
            "<think>"
                | "</think>"
                | "<tool_call>"
                | "</tool_call>"
                | "<tool_response>"
                | "</tool_response>"
        )
}

fn is_mark(c: char) -> bool {
    // common combining ranges (Mn/Mc subset): diacritics, hebrew/arabic marks, Indic, kana marks
    matches!(
        c as u32,
        0x0300..=0x036F
            | 0x0483..=0x0489
            | 0x0591..=0x05BD
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06DC
            | 0x0900..=0x0903
            | 0x093A..=0x094F
            | 0x0951..=0x0957
            | 0x0E31
            | 0x0E34..=0x0E3A
            | 0x0E47..=0x0E4E
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20F0
            | 0xFE00..=0xFE0F
            | 0xFE20..=0xFE2F
    )
}

fn is_letter_like(c: char) -> bool {
    c.is_alphabetic() || is_mark(c)
}

fn is_digit_like(c: char) -> bool {
    c.is_numeric()
}

/// Hand-coded LLAMA_VOCAB_PRE_TYPE_QWEN35 pre-splitter. Leftmost-first alternation,
/// unmatched characters dropped (the reference regex behaves the same).
pub fn pre_split(text: &str) -> Vec<String> {
    let cs: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0usize;
    let contractions = [
        "'s", "'S", "'t", "'T", "'re", "'RE", "'Re", "'rE", "'ve", "'VE", "'Ve", "'vE", "'m", "'M",
        "'ll", "'LL", "'Ll", "'lL", "'d", "'D",
    ];
    while i < cs.len() {
        let c = cs[i];
        // 1) contractions: 's/'t/'re/'ve/'m/'ll/'d (case variants of the suffix)
        if c == '\'' {
            let rest: String = cs[i..(i + 4).min(cs.len())].iter().collect();
            if let Some(m) = contractions.iter().find(|k| rest.starts_with(&k[..])) {
                let n = m.chars().count();
                out.push(cs[i..i + n].iter().collect());
                i += n;
                continue;
            }
        }
        // 2) [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if is_letter_like(c) {
            let mut j = i + 1;
            while j < cs.len() && is_letter_like(cs[j]) {
                j += 1;
            }
            out.push(cs[i..j].iter().collect());
            i = j;
            continue;
        }
        if c != '\r'
            && c != '\n'
            && !is_letter_like(c)
            && !is_digit_like(c)
            && i + 1 < cs.len()
            && is_letter_like(cs[i + 1])
        {
            let mut j = i + 2;
            while j < cs.len() && is_letter_like(cs[j]) {
                j += 1;
            }
            out.push(cs[i..j].iter().collect());
            i = j;
            continue;
        }
        // 3) \p{N} (one digit per piece)
        if is_digit_like(c) {
            out.push(c.to_string());
            i += 1;
            continue;
        }
        // 4) ' '?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        let sp = c == ' ';
        let k = if sp { i + 1 } else { i };
        if k < cs.len()
            && !cs[k].is_whitespace()
            && !is_letter_like(cs[k])
            && !is_digit_like(cs[k])
        {
            let mut j = k;
            while j < cs.len()
                && !cs[j].is_whitespace()
                && !is_letter_like(cs[j])
                && !is_digit_like(cs[j])
            {
                j += 1;
            }
            let mut e = j;
            while e < cs.len() && (cs[e] == '\r' || cs[e] == '\n') {
                e += 1;
            }
            out.push(cs[i..e].iter().collect());
            i = e;
            continue;
        }
        // 5) \s*[\r\n]+
        if c.is_whitespace() {
            let mut j = i;
            while j < cs.len() && cs[j].is_whitespace() && cs[j] != '\r' && cs[j] != '\n' {
                j += 1;
            }
            let nl = j;
            if nl < cs.len() && (cs[nl] == '\r' || cs[nl] == '\n') {
                let mut e = nl;
                while e < cs.len() && (cs[e] == '\r' || cs[e] == '\n') {
                    e += 1;
                }
                out.push(cs[i..e].iter().collect());
                i = e;
                continue;
            }
            // 6) \s+(?!\S): a whitespace run with no non-space after it (end of text)
            let e = j;
            if e >= cs.len() {
                out.push(cs[i..e].iter().collect());
                i = e;
                continue;
            }
            // 7) \s+ fallback: one whitespace char (the next word grabs the last space via alt 4/2)
            out.push(cs[i..i + 1].iter().collect());
            i += 1;
            continue;
        }
        // unmatched: dropped (reference regex behaviour)
        i += 1;
    }
    out
}

/// Byte-map a piece (raw bytes -> GPT-2 unicode-mapped chars).
fn map_piece(piece: &str, table: &[char; 256]) -> String {
    let mut out = String::new();
    for b in piece.as_bytes() {
        out.push(table[*b as usize]);
    }
    out
}

fn bpe(piece_mapped: &str, ranks: &HashMap<String, usize>) -> Vec<String> {
    let mut syms: Vec<String> = piece_mapped.chars().map(String::from).collect();
    while syms.len() > 1 {
        let mut best: Option<(usize, usize)> = None; // (rank, index)
        for i in 0..syms.len() - 1 {
            let key = format!("{}\u{0}{}", syms[i], syms[i + 1]);
            if let Some(&r) = ranks.get(&key) {
                if best.map(|(br, _)| r < br).unwrap_or(true) {
                    best = Some((r, i));
                }
            }
        }
        let Some((_, i)) = best else { break };
        let merged = format!("{}{}", syms[i], syms[i + 1]);
        syms[i] = merged;
        syms.remove(i + 1);
    }
    syms
}

/// Incremental UTF-8 decoder for token-by-token SSE streaming: buffers trailing incomplete
/// multi-byte UTF-8 sequences across tokens so emojis / CJK / accented chars never split
/// into replacement U+FFFD characters.
#[derive(Default)]
pub struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let good = e.valid_up_to();
                    if good > 0 {
                        if let Ok(s) = std::str::from_utf8(&self.pending[..good]) {
                            out.push_str(s);
                        }
                        self.pending.drain(..good);
                    }
                    match e.error_len() {
                        None => break, // incomplete UTF-8 sequence at end; wait for next token
                        Some(bad_len) => {
                            out.push('\u{FFFD}');
                            let n = bad_len.min(self.pending.len());
                            self.pending.drain(..n);
                        }
                    }
                }
            }
        }
        out
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

impl Bpe {
    pub fn load(tokenizer_dir: &Path) -> Result<Self, String> {
        let vtext = std::fs::read_to_string(tokenizer_dir.join("vocab.json"))
            .map_err(|e| format!("read vocab.json: {}", e))?;
        let vjson = crate::json::parse(&vtext).map_err(|e| format!("parse vocab.json: {}", e))?;
        let vobj = vjson.as_obj().ok_or("vocab.json must be an object")?;
        let mut vocab = HashMap::with_capacity(vobj.len());
        let mut max_id: usize = 0;
        let mut special_tokens: Vec<(String, u32)> = Vec::new();
        for (k, v) in vobj {
            if let Some(id) = v.as_u64() {
                let id_u32 = id as u32;
                if (id as usize) > max_id {
                    max_id = id as usize;
                }
                if is_special_piece(k) {
                    special_tokens.push((k.clone(), id_u32));
                }
                vocab.insert(k.clone(), id_u32);
            }
        }
        // Longest-first matching ensures prefixes never shadow longer special tokens.
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));

        // Precompute O(1) decode table (token id -> raw bytes) once at load time.
        let table = byte_to_unicode_table();
        let rev_char = unicode_to_byte_map(&table);
        let mut id_to_bytes = vec![Vec::new(); max_id.saturating_add(1)];
        for (piece, &id) in &vocab {
            let mut raw = Vec::with_capacity(piece.len());
            if is_special_piece(piece) {
                raw.extend_from_slice(piece.as_bytes());
            } else {
                for c in piece.chars() {
                    if let Some(&b) = rev_char.get(&c) {
                        raw.push(b);
                    }
                }
            }
            if (id as usize) < id_to_bytes.len() {
                id_to_bytes[id as usize] = raw;
            }
        }

        let mtext = std::fs::read_to_string(tokenizer_dir.join("merges.txt"))
            .map_err(|e| format!("read merges.txt: {}", e))?;
        let mut ranks = HashMap::new();
        for line in mtext.lines() {
            if line.is_empty() || line.starts_with("#version:") {
                continue;
            }
            if let Some((a, b)) = line.split_once(' ') {
                let idx = ranks.len();
                ranks.insert(format!("{}\u{0}{}", a, b), idx);
            }
        }
        let dtext = std::fs::read_to_string(tokenizer_dir.join("tokenizer.json"))
            .map_err(|e| format!("read tokenizer.json: {}", e))?;
        let d = crate::json::parse(&dtext).map_err(|e| format!("parse tokenizer.json: {}", e))?;
        let vocab_len = vocab.len();
        let dobj = d.as_obj().ok_or("tokenizer.json must be an object")?;
        let sid = |k: &str| {
            dobj.get("special_ids")
                .and_then(|s| s.as_obj())
                .and_then(|s| s.get(k))
                .and_then(crate::json::Json::as_u64)
        };
        Ok(Bpe {
            vocab,
            ranks,
            id_to_bytes,
            special_tokens,
            eos_id: sid("tokenizer.ggml.eos_token_id").unwrap_or(248046) as u32,
            pad_id: sid("tokenizer.ggml.padding_token_id").unwrap_or(248044) as u32,
            vocab_size: dobj
                .get("vocab_size")
                .and_then(crate::json::Json::as_u64)
                .unwrap_or(vocab_len as u64) as u32,
        })
    }

    fn encode_ordinary(&self, text: &str, table: &[char; 256], ids: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        for piece in pre_split(text) {
            let mapped = map_piece(&piece, table);
            // ignore_merges=true: a whole piece already in the vocab encodes directly.
            if let Some(&id) = self.vocab.get(&mapped) {
                ids.push(id);
                continue;
            }
            for sym in bpe(&mapped, &self.ranks) {
                if let Some(&id) = self.vocab.get(&sym) {
                    ids.push(id);
                }
            }
        }
    }

    /// text -> token ids (special tokens matched verbatim first, then Qwen35 pre-split + BPE).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let table = byte_to_unicode_table();
        let mut ids = Vec::new();
        if self.special_tokens.is_empty() || !text.contains('<') {
            self.encode_ordinary(text, &table, &mut ids);
            return ids;
        }
        let mut cursor = 0usize;
        while cursor < text.len() {
            // Find the earliest special token occurrence at or after `cursor`.
            let rest = &text[cursor..];
            let mut next_hit: Option<(usize, usize, u32)> = None; // (rel_pos, len, id)
            for (tok, id) in &self.special_tokens {
                if let Some(pos) = rest.find(tok.as_str()) {
                    let better = match next_hit {
                        None => true,
                        Some((bp, bl, _)) => pos < bp || (pos == bp && tok.len() > bl),
                    };
                    if better {
                        next_hit = Some((pos, tok.len(), *id));
                    }
                }
            }
            match next_hit {
                Some((rel, len, id)) => {
                    if rel > 0 {
                        self.encode_ordinary(&rest[..rel], &table, &mut ids);
                    }
                    ids.push(id);
                    cursor += rel + len;
                }
                None => {
                    self.encode_ordinary(rest, &table, &mut ids);
                    break;
                }
            }
        }
        ids
    }

    /// The id of a literal special piece (e.g. "<|im_end|>"), if present in the vocab.
    pub fn id_of(&self, piece: &str) -> Option<u32> {
        self.vocab.get(piece).copied()
    }

    /// O(1) raw bytes lookup for one token id.
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.id_to_bytes
            .get(id as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// ids -> text (O(1) per token; unknown ids skipped).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(self.token_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Self-contained tiny GPT-2/Qwen35-style BPE pack in a temp dir (no host path dependency).
    fn synthetic_bpe() -> Bpe {
        let dir = std::env::temp_dir().join(format!("notstrata_bpe_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let table = byte_to_unicode_table();
        let mut vocab_entries = Vec::new();
        for (b, &ch) in table.iter().enumerate() {
            let escaped = serde_escape_char(ch);
            vocab_entries.push(format!("\"{}\": {}", escaped, b));
        }
        // Add a few merged tokens + ChatML special tokens.
        vocab_entries.push("\"He\": 256".into());
        vocab_entries.push("\"Hel\": 257".into());
        vocab_entries.push("\"Hell\": 258".into());
        vocab_entries.push("\"Hello\": 259".into());
        vocab_entries.push("\"\\u0120world\": 260".into()); // Ġworld
        vocab_entries.push("\"<|im_start|>\": 261".into());
        vocab_entries.push("\"<|im_end|>\": 262".into());
        let vocab_json = format!("{{\n{}\n}}\n", vocab_entries.join(",\n"));
        let merges_txt = "#version: 0.2\nH e\nHe l\nHel l\nHell o\n";
        let tok_json = r#"{
  "model": "gpt2",
  "vocab_size": 263,
  "special_ids": {
    "tokenizer.ggml.eos_token_id": 262,
    "tokenizer.ggml.padding_token_id": 261
  }
}"#;
        std::fs::write(dir.join("vocab.json"), vocab_json).unwrap();
        std::fs::write(dir.join("merges.txt"), merges_txt).unwrap();
        std::fs::write(dir.join("tokenizer.json"), tok_json).unwrap();
        let bpe = Bpe::load(&dir).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        bpe
    }

    fn serde_escape_char(c: char) -> String {
        match c {
            '"' => "\\\"".into(),
            '\\' => "\\\\".into(),
            c if (c as u32) < 0x20 => format!("\\u{:04x}", c as u32),
            c => c.to_string(),
        }
    }

    #[test]
    fn byte_table_roundtrip_ascii() {
        let t = byte_to_unicode_table();
        for (b, &ch) in t.iter().enumerate().take(127).skip(33) {
            assert_eq!(ch, char::from_u32(b as u32).unwrap());
        }
        assert_eq!(t[32], char::from_u32(288).unwrap()); // space -> Ġ
    }

    #[test]
    fn presplit_matches_qwen35_semantics() {
        let p = pre_split("Hello world, it's 2026!\n\nok  space");
        assert_eq!(p[0], "Hello");
        assert_eq!(p[1], " world");
        assert!(p.contains(&",".to_string()));
        assert!(p.contains(&"'s".to_string()));
        // digits split one-per-piece
        let d = pre_split("a1b22");
        assert!(d.contains(&"1".to_string()) && d.contains(&"2".to_string()));
        assert!(p.iter().any(|x| x.starts_with('2')));
    }

    #[test]
    fn encodes_special_tokens_verbatim_and_roundtrips() {
        let b = synthetic_bpe();
        let prompt = "<|im_start|>Hello world<|im_end|>\n";
        let ids = b.encode(prompt);
        assert_eq!(ids[0], 261, "<|im_start|> must map to its single special token id");
        assert_eq!(ids[1], 259, "Hello merges cleanly");
        assert_eq!(ids[2], 260, " world matches whole-piece vocab");
        assert_eq!(ids[3], 262, "<|im_end|> must map to its single special token id");
        assert_eq!(b.decode(&ids), prompt);
    }

    #[test]
    fn utf8_stream_decoder_buffers_split_multibyte_sequences() {
        // "🚀" is 4 UTF-8 bytes: [0xF0, 0x9F, 0x9A, 0x80]
        let mut dec = Utf8StreamDecoder::default();
        assert_eq!(dec.push(&[0xF0, 0x9F]), "");
        assert_eq!(dec.push(&[0x9A]), "");
        assert_eq!(dec.push(&[0x80, b'!']), "🚀!");
        assert_eq!(dec.flush(), "");
    }

    #[test]
    fn optional_real_pack_roundtrip() {
        let Ok(dir_str) = std::env::var("NOTSTRATA_TEST_TOKENIZER_DIR") else {
            return;
        };
        let dir = Path::new(&dir_str);
        if !dir.is_dir() {
            return;
        }
        let b = Bpe::load(dir).unwrap();
        let text = "The quick brown fox jumps over 12345 lazy dogs; it's simple.\nNewlines  survive?";
        let ids = b.encode(text);
        assert!(!ids.is_empty());
        assert_eq!(b.decode(&ids), text);
        assert_eq!(ids, b.encode(text), "deterministic");
        let chat = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n";
        let cids = b.encode(chat);
        assert_eq!(cids.first().copied(), b.id_of("<|im_start|>"));
        assert!(cids.contains(&b.id_of("<|im_end|>").unwrap()));
    }
}

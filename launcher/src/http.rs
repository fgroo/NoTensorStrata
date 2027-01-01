// Minimal zero-dependency HTTP/1.1 supervisor: the Rust replacement for serve.server's
// HTTP layer. One thread per connection; read-only health/models/props/telemetry routes
// never block on the engine mutex, while generation routes serialize cleanly on the engine.
// Routes: GET /health, GET /v1/models, GET /props, GET /v1/telemetry,
//         POST /v1/completions {tokens|prompt_ids|prompt|messages, max_tokens, temperature, seed},
//         POST /v1/chat/completions {messages, max_tokens, temperature, seed, stream},
//         POST /v1/messages (Anthropic shape incl. top-level system & content parts).
use crate::bpe::Utf8StreamDecoder;
use crate::json::Json;
use crate::wire::Engine;
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub struct ServeState {
    pub root: std::path::PathBuf,
    pub engine: Mutex<Engine>,
    pub alive: Arc<AtomicBool>,
    pub ready_line: String,
    pub bpe: crate::bpe::Bpe,
    pub model_name: String,
    pub family_id: String,
    pub max_context: u32,
}

fn jobj(pairs: Vec<(&str, Json)>) -> Json {
    Json::Obj(
        pairs
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect::<BTreeMap<_, _>>(),
    )
}

fn respond(stream: &mut TcpStream, code: &str, body: &Json) {
    let text = body.to_pretty();
    let resp = format!(
        "HTTP/1.1 {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        code,
        text.len(),
        text
    );
    let _ = stream.write_all(resp.as_bytes());
}

fn respond_err(stream: &mut TcpStream, code: &str, msg: &str) {
    respond(
        stream,
        code,
        &jobj(vec![("error", Json::Str(msg.to_string()))]),
    );
}

fn find_subslice(h: &[u8], n: &[u8]) -> Option<usize> {
    h.windows(n.len()).position(|w| w == n)
}

/// Parse one HTTP/1.1 request: (method, path, body).
fn parse_request(stream: &mut TcpStream) -> Option<(String, String, String)> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end = b"\r\n\r\n";
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if find_subslice(&buf, header_end).is_some() {
                    break;
                }
            }
            Err(_) => return None,
        }
        if buf.len() > 1 << 20 {
            return None; // header flood guard
        }
    }
    let pos = find_subslice(&buf, header_end)?;
    let head = String::from_utf8_lossy(&buf[..pos]).to_string();
    let mut lines = head.lines();
    let req = lines.next()?.to_string();
    let mut parts = req.split_whitespace();
    let method = parts.next()?.to_string();
    let path_q = parts.next()?.to_string();
    let path = path_q.split('?').next().unwrap_or("").to_string();
    let clen = head
        .lines()
        .find(|l| l.to_ascii_lowercase().starts_with("content-length:"))
        .and_then(|l| l.split(':').nth(1)?.trim().parse::<usize>().ok())
        .unwrap_or(0);
    let body_start = pos + 4;
    let mut body = buf[body_start.min(buf.len())..].to_vec();
    while body.len() < clen {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => body.extend_from_slice(&chunk[..n]),
            Err(_) => return None,
        }
    }
    body.truncate(clen);
    Some((method, path, String::from_utf8_lossy(&body).to_string()))
}

fn num_field(o: &BTreeMap<String, Json>, key: &str, default: f64) -> f64 {
    o.get(key)
        .and_then(|x| match x {
            Json::Num(n) => Some(*n),
            _ => None,
        })
        .unwrap_or(default)
}

fn extract_content_text(v: Option<&Json>) -> String {
    match v {
        Some(Json::Str(t)) => t.clone(),
        Some(Json::Arr(parts)) => parts
            .iter()
            .filter_map(|p| {
                p.as_obj()
                    .and_then(|po| po.get("text"))
                    .and_then(Json::as_str)
                    .map(ToString::to_string)
            })
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

/// Format ChatML prompt for single- and multi-turn histories.
/// Consolidates any `system` messages at the front, emits every non-system turn verbatim,
/// and appends `<|im_start|>assistant\n` once at the end.
pub fn chat_ml(messages: &[(String, String)]) -> String {
    let mut out = String::new();
    let mut system = String::new();
    for (role, content) in messages {
        if role == "system" {
            if !system.is_empty() {
                system.push('\n');
            }
            system.push_str(content);
        }
    }
    if !system.is_empty() {
        out.push_str(&format!("<|im_start|>system\n{}<|im_end|>\n", system));
    }
    for (role, content) in messages {
        if role == "system" {
            continue;
        }
        out.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", role, content));
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

fn sse_data_line(payload: &Json) -> String {
    // SSE requires single-line JSON after `data: `; never pretty-print with raw newlines.
    format!("data: {}\n\n", payload.to_compact())
}

fn sse_emit_text(stream: &mut TcpStream, model_name: &str, text: &str, finish: Option<&str>) {
    let mut piece = text.to_string();
    if let Some(pos) = piece.find("<|im_end|>") {
        piece.truncate(pos);
    }
    if piece.is_empty() && finish.is_none() {
        return;
    }
    let mut delta = BTreeMap::new();
    if !piece.is_empty() {
        delta.insert("content".to_string(), Json::Str(piece));
    }
    let mut ch = BTreeMap::new();
    ch.insert("index".to_string(), Json::Num(0.0));
    ch.insert("delta".to_string(), Json::Obj(delta));
    ch.insert(
        "finish_reason".to_string(),
        finish
            .map(|f| Json::Str(f.to_string()))
            .unwrap_or(Json::Null),
    );
    let chunk = jobj(vec![
        ("object", Json::Str("chat.completion.chunk".into())),
        ("model", Json::Str(model_name.to_string())),
        ("choices", Json::Arr(vec![Json::Obj(ch)])),
    ]);
    let _ = stream.write_all(sse_data_line(&chunk).as_bytes());
    let _ = stream.flush();
}

pub fn serve(state: Arc<ServeState>, port: u16) -> Result<(), String> {
    let listener = TcpListener::bind(("127.0.0.1", port))
        .map_err(|e| format!("bind 127.0.0.1:{}: {}", port, e))?;
    for conn in listener.incoming() {
        let Ok(mut stream) = conn else { continue };
        let st = state.clone();
        std::thread::spawn(move || {
            let Some((method, path, body)) = parse_request(&mut stream) else {
                respond_err(&mut stream, "400 Bad Request", "bad request");
                return;
            };
            eprintln!("[http] {} {} begin", method, path);
            match (method.as_str(), path.as_str()) {
                // Non-blocking status/metadata routes: never wait on an active generation.
                ("GET", "/health") => {
                    let alive = match st.engine.try_lock() {
                        Ok(mut eng) => eng.is_alive(),
                        Err(_) => st.alive.load(Ordering::Acquire),
                    };
                    respond(
                        &mut stream,
                        if alive { "200 OK" } else { "503 Service Unavailable" },
                        &jobj(vec![
                            (
                                "status",
                                Json::Str(if alive { "ok".into() } else { "engine dead".into() }),
                            ),
                            ("max_context", Json::Num(st.max_context as f64)),
                            ("model", Json::Str(st.model_name.clone())),
                            ("supervisor", Json::Str("rust".into())),
                        ]),
                    );
                }
                ("GET", "/v1/models") => {
                    let model = jobj(vec![
                        ("id", Json::Str(st.model_name.clone())),
                        ("object", Json::Str("model".into())),
                    ]);
                    respond(
                        &mut stream,
                        "200 OK",
                        &jobj(vec![("data", Json::Arr(vec![model]))]),
                    );
                }
                ("GET", "/props") => {
                    respond(
                        &mut stream,
                        "200 OK",
                        &jobj(vec![
                            ("model", Json::Str(st.model_name.clone())),
                            ("family", Json::Str(st.family_id.clone())),
                            ("ready_line", Json::Str(st.ready_line.clone())),
                        ]),
                    );
                }
                ("GET", "/v1/telemetry") => {
                    let snap = crate::sensors::collect(&st.root);
                    respond(
                        &mut stream,
                        "200 OK",
                        &crate::sensors::snapshot_to_json(&snap),
                    );
                }
                ("POST", "/v1/messages") => {
                    let Ok(v) = crate::json::parse(&body) else {
                        respond_err(&mut stream, "400 Bad Request", "bad json");
                        return;
                    };
                    let Some(o) = v.as_obj() else {
                        respond_err(&mut stream, "400 Bad Request", "body must be an object");
                        return;
                    };
                    if o.get("stream")
                        .map(|x| matches!(x, Json::Bool(true)))
                        .unwrap_or(false)
                    {
                        respond_err(
                            &mut stream,
                            "400 Bad Request",
                            "streaming not implemented for /v1/messages yet (use the openai route)",
                        );
                        return;
                    }
                    let max_new = num_field(o, "max_tokens", 64.0).clamp(1.0, 8192.0) as u32;
                    let temperature = num_field(o, "temperature", 0.0);
                    let seed = num_field(o, "seed", 42.0) as u32;
                    let mut msgs: Vec<(String, String)> = Vec::new();
                    let top_system = extract_content_text(o.get("system"));
                    if !top_system.is_empty() {
                        msgs.push(("system".into(), top_system));
                    }
                    if let Some(arr) = o.get("messages").and_then(Json::as_arr) {
                        for m in arr {
                            if let Some(mo) = m.as_obj() {
                                let role = mo
                                    .get("role")
                                    .and_then(Json::as_str)
                                    .unwrap_or("user")
                                    .to_string();
                                let content = extract_content_text(mo.get("content"));
                                msgs.push((role, content));
                            }
                        }
                    }
                    if msgs.is_empty() {
                        respond_err(&mut stream, "400 Bad Request", "no messages");
                        return;
                    }
                    let prompt = chat_ml(&msgs);
                    let ids = st.bpe.encode(&prompt);
                    let prompt_n = ids.len();
                    let stop_id = st.bpe.id_of("<|im_end|>");
                    let mut eng = match st.engine.lock() {
                        Ok(g) => g,
                        Err(_) => {
                            respond_err(&mut stream, "500 Internal Server Error", "engine lock poisoned");
                            return;
                        }
                    };
                    if !eng.is_alive() {
                        respond_err(&mut stream, "503 Service Unavailable", "engine dead");
                        return;
                    }
                    let (out_ids, wire_finish) =
                        match eng.gen(max_new, temperature, seed, &ids, stop_id) {
                            Ok(r) => r,
                            Err(e) => {
                                respond_err(&mut stream, "502 Bad Gateway", &e.replace('"', "'"));
                                return;
                            }
                        };
                    drop(eng);
                    let mut text = st.bpe.decode(&out_ids);
                    let stop_hit = wire_finish == "stop"
                        || stop_id.is_some_and(|s| out_ids.contains(&s))
                        || text.contains("<|im_end|>");
                    if let Some(pos) = text.find("<|im_end|>") {
                        text.truncate(pos);
                    }
                    let stop_reason = if stop_hit { "end_turn" } else { "max_tokens" };
                    let text_block = jobj(vec![
                        ("type", Json::Str("text".into())),
                        ("text", Json::Str(text)),
                    ]);
                    respond(
                        &mut stream,
                        "200 OK",
                        &jobj(vec![
                            ("id", Json::Str(format!("msg_{}", std::process::id()))),
                            ("type", Json::Str("message".into())),
                            ("role", Json::Str("assistant".into())),
                            ("model", Json::Str(st.model_name.clone())),
                            ("content", Json::Arr(vec![text_block])),
                            ("stop_reason", Json::Str(stop_reason.into())),
                            (
                                "usage",
                                jobj(vec![
                                    ("input_tokens", Json::Num(prompt_n as f64)),
                                    ("output_tokens", Json::Num(out_ids.len() as f64)),
                                ]),
                            ),
                        ]),
                    );
                }
                ("POST", "/v1/completions") | ("POST", "/v1/chat/completions") => {
                    let Ok(v) = crate::json::parse(&body) else {
                        respond_err(&mut stream, "400 Bad Request", "bad json");
                        return;
                    };
                    let Some(o) = v.as_obj() else {
                        respond_err(&mut stream, "400 Bad Request", "body must be an object");
                        return;
                    };
                    let max_new = num_field(o, "max_tokens", 64.0).clamp(1.0, 8192.0) as u32;
                    let temperature = num_field(o, "temperature", 0.0);
                    let seed = num_field(o, "seed", 42.0) as u32;
                    let ids: Vec<u32> = if let Some(arr) = o.get("tokens").and_then(Json::as_arr) {
                        arr.iter()
                            .filter_map(|x| x.as_u64().map(|n| n as u32))
                            .collect()
                    } else if let Some(arr) = o.get("prompt_ids").and_then(Json::as_arr) {
                        arr.iter()
                            .filter_map(|x| x.as_u64().map(|n| n as u32))
                            .collect()
                    } else if let Some(prompt) = o.get("prompt").and_then(Json::as_str) {
                        st.bpe.encode(prompt)
                    } else {
                        let mut msgs: Vec<(String, String)> = Vec::new();
                        if let Some(arr) = o.get("messages").and_then(Json::as_arr) {
                            for m in arr {
                                if let Some(mo) = m.as_obj() {
                                    let role = mo
                                        .get("role")
                                        .and_then(Json::as_str)
                                        .unwrap_or("user")
                                        .to_string();
                                    let content = extract_content_text(mo.get("content"));
                                    msgs.push((role, content));
                                }
                            }
                        }
                        if msgs.is_empty() {
                            respond_err(&mut stream, "400 Bad Request", "no messages or prompt");
                            return;
                        }
                        st.bpe.encode(&chat_ml(&msgs))
                    };
                    if ids.is_empty() {
                        respond_err(&mut stream, "400 Bad Request", "empty prompt");
                        return;
                    }
                    let prompt_n = ids.len();
                    let stop_id = st.bpe.id_of("<|im_end|>");
                    let streaming = o
                        .get("stream")
                        .map(|x| matches!(x, Json::Bool(true)))
                        .unwrap_or(false);

                    let mut eng = match st.engine.lock() {
                        Ok(g) => g,
                        Err(_) => {
                            respond_err(&mut stream, "500 Internal Server Error", "engine lock poisoned");
                            return;
                        }
                    };
                    if !eng.is_alive() {
                        respond_err(&mut stream, "503 Service Unavailable", "engine dead");
                        return;
                    }
                    let t0 = std::time::Instant::now();
                    if streaming {
                        let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                        if stream.write_all(head.as_bytes()).is_err() {
                            return;
                        }
                        let _ = stream.flush();
                        let mut utf8 = Utf8StreamDecoder::default();
                        let mut finish = "length".to_string();
                        let out = match eng.gen_stream(
                            max_new,
                            temperature,
                            seed,
                            &ids,
                            stop_id,
                            &mut |id| {
                                if stop_id == Some(id) {
                                    let tail = utf8.flush();
                                    if !tail.is_empty() {
                                        sse_emit_text(&mut stream, &st.model_name, &tail, None);
                                    }
                                    finish = "stop".to_string();
                                } else {
                                    let piece = utf8.push(st.bpe.token_bytes(id));
                                    if !piece.is_empty() {
                                        sse_emit_text(&mut stream, &st.model_name, &piece, None);
                                    }
                                }
                            },
                        ) {
                            Ok((ids, f)) => {
                                finish = f;
                                ids
                            }
                            Err(_) => Vec::new(),
                        };
                        drop(eng);
                        let tail = utf8.flush();
                        if !tail.is_empty() {
                            sse_emit_text(&mut stream, &st.model_name, &tail, None);
                        }
                        let final_choice = jobj(vec![
                            ("index", Json::Num(0.0)),
                            ("delta", Json::Obj(BTreeMap::new())),
                            ("finish_reason", Json::Str(finish)),
                        ]);
                        let final_chunk = jobj(vec![
                            ("object", Json::Str("chat.completion.chunk".into())),
                            ("model", Json::Str(st.model_name.clone())),
                            ("choices", Json::Arr(vec![final_choice])),
                            (
                                "timings",
                                jobj(vec![
                                    ("prompt_n", Json::Num(prompt_n as f64)),
                                    ("predicted_n", Json::Num(out.len() as f64)),
                                ]),
                            ),
                        ]);
                        let _ = stream.write_all(sse_data_line(&final_chunk).as_bytes());
                        let _ = stream.write_all(b"data: [DONE]\n\n");
                        let _ = stream.flush();
                        return;
                    }
                    let (out_ids, finish) = match eng.gen(max_new, temperature, seed, &ids, stop_id)
                    {
                        Ok((ids, finish)) => (ids, finish),
                        Err(e) => {
                            respond_err(&mut stream, "502 Bad Gateway", &e.replace('"', "'"));
                            return;
                        }
                    };
                    drop(eng);
                    let gen_ms = t0.elapsed().as_millis() as f64;
                    eprintln!("[http] gen done ({} out, {})", out_ids.len(), finish);
                    let text = {
                        let mut t = st.bpe.decode(&out_ids);
                        if let Some(pos) = t.find("<|im_end|>") {
                            t.truncate(pos);
                        }
                        t
                    };
                    eprintln!("[http] decoded {} chars, responding", text.chars().count());
                    let ms_per_tok = if out_ids.is_empty() {
                        0.0
                    } else {
                        gen_ms / out_ids.len() as f64
                    };
                    let mut message = BTreeMap::new();
                    message.insert("role".to_string(), Json::Str("assistant".into()));
                    message.insert("content".to_string(), Json::Str(text.clone()));
                    let choice = jobj(vec![
                        ("index", Json::Num(0.0)),
                        ("message", Json::Obj(message)),
                        ("finish_reason", Json::Str(finish)),
                    ]);
                    let mut timings = BTreeMap::new();
                    timings.insert("prompt_n".to_string(), Json::Num(prompt_n as f64));
                    timings.insert("predicted_n".to_string(), Json::Num(out_ids.len() as f64));
                    timings.insert("predicted_per_token_ms".to_string(), Json::Num(ms_per_tok));
                    timings.insert(
                        "predicted_per_second".to_string(),
                        Json::Num(if gen_ms > 0.0 {
                            out_ids.len() as f64 / (gen_ms / 1000.0)
                        } else {
                            0.0
                        }),
                    );
                    respond(
                        &mut stream,
                        "200 OK",
                        &jobj(vec![
                            ("object", Json::Str("chat.completion".into())),
                            ("model", Json::Str(st.model_name.clone())),
                            ("content", Json::Str(text)),
                            ("timings", Json::Obj(timings)),
                            ("choices", Json::Arr(vec![choice])),
                        ]),
                    );
                }
                _ => {
                    respond_err(&mut stream, "404 Not Found", "not found");
                }
            }
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_ml_handles_multi_turn_conversations() {
        let msgs = vec![
            ("system".into(), "Be concise.".into()),
            ("user".into(), "Hi".into()),
            ("assistant".into(), "Hello!".into()),
            ("user".into(), "2+2?".into()),
        ];
        let prompt = chat_ml(&msgs);
        assert_eq!(
            prompt,
            "<|im_start|>system\nBe concise.<|im_end|>\n\
             <|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\nHello!<|im_end|>\n\
             <|im_start|>user\n2+2?<|im_end|>\n\
             <|im_start|>assistant\n"
        );
    }

    #[test]
    fn sse_data_line_is_single_line_valid_sse() {
        let payload = jobj(vec![
            ("object", Json::Str("chat.completion.chunk".into())),
            ("choices", Json::Arr(vec![jobj(vec![("index", Json::Num(0.0))])])),
        ]);
        let line = sse_data_line(&payload);
        assert!(line.starts_with("data: {"));
        assert!(line.ends_with("}\n\n"));
        assert_eq!(
            line.trim_end().lines().count(),
            1,
            "SSE data payload must not contain embedded raw newlines"
        );
    }
}

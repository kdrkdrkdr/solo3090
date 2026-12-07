"""OpenAI 호환 HTTP 서버 — vLLM 0.32 서버 (serve31_vllm.sh) 대신 같은 클라이언트가 그대로 쓸 수 있게 맞춤.
구조: 이 프로세스 = HTTP·chat template·토큰화·디코딩, 엔진 프로세스 (engine.engine_main) = 스케줄러·GPU. 큐로 토큰 id 만 주고받음.
사용: python -m solo3090.server [--port 8000] [--served-model-name gemma4-31b] [--max-model-len 8192]
엔드포인트: GET /v1/models, GET /health, POST /v1/chat/completions (스트리밍 없음). 자세한 차이는 docs/api_compat.md.

vLLM (serve31_vllm.sh: --reasoning-parser gemma4 --default-chat-template-kwargs '{"enable_thinking": false}') 와 같게 한 것:
- 프롬프트: 문자열 content 를 [{"type":"text","text":...}] 로 바꿔서 chat template 적용 (vLLM 이 이 템플릿을 'openai' 형식으로
  감지하기 때문. 시스템 메시지 뒤에 공백이 하나 붙는 것까지 같음). tokenize 는 add_special_tokens=False (BOS 는 템플릿이 1번).
- 정지 토큰: generation_config 의 eos [1, 106, 50]. 정지 토큰 글자는 출력에 넣지 않음. 106·50 으로 멈추면 stop_reason 에 그 id.
- 출력: skip_special_tokens=False 로 디코드 → <|channel>…<channel|> 안은 message.reasoning, 나머지는 content (비면 null).
- max_tokens (또는 max_completion_tokens): 없으면 max_model_len - 프롬프트 길이. 프롬프트+max_tokens 가 넘치면 줄임 (400 아님).
  400: max_tokens > max_model_len, 프롬프트 > max_model_len, 줄인 결과 0. 모델 이름이 다르면 404 (vLLM 과 같은 메시지).
엔진은 greedy 전용·고정 설정이라 temperature/top_p/top_k/min_p/seed/penalty 류는 받기만 하고 무시 (항상 greedy).
  n>1 은 같은 결과를 n 번 복사 (greedy 이므로 temperature 0 의 vLLM 과 같음).
  stop 문자열: 생성 중에 엔진이 보내는 진행 토큰으로 확인하고, 나오면 그 요청을 엔진에서 중단 (결과 글자는 처음 나온 곳에서 자름).
요청 정리: 클라이언트 연결이 끊기면 그 요청을 엔진에서 중단 (슬롯·KV 반환). 엔진 프로세스가 죽으면 대기 중인 요청과
  새 요청에 503, /health 도 503.
  결과를 바꾸는데 지원 못 하는 옵션 (stream, logprobs, response_format json, tools, ignore_eos, min_tokens 등) 은 400 으로 거절.
"""
import argparse
import json
import os
import select
import socket
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .config import EOS, KV_BLOCKS, MAX_MODEL_LEN, MODEL_DIR, MODEL_NAME

TOKENIZER_EOS = 1                       # EOS 중 토크나이저 eos (이걸로 멈추면 stop_reason null)
DEFAULT_CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}
CHANNEL_START, CHANNEL_END = "<|channel>", "<channel|>"
THOUGHT_PREFIX = "thought\n"


class APIError(Exception):
    def __init__(self, message, status=400, err_type="BadRequestError", param=None):
        super().__init__(message)
        self.status, self.err_type, self.param = status, err_type, param


def error_body(message, status=400, err_type="BadRequestError", param=None):
    """vLLM ErrorResponse 형식: {"error": {"message", "type", "param", "code"}}."""
    return {"error": {"message": str(message), "type": err_type, "param": param, "code": status}}


def _int_field(req, name):
    v = req.get(name)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v:
        raise APIError(f"{name} must be an integer, got {v!r}.", param=name)
    return int(v)


def to_conversation(messages):
    """vLLM parse_chat_messages (content format 'openai') 와 같은 변환. 이미지·오디오는 거절 (--language-model-only)."""
    if not isinstance(messages, list) or not messages:
        raise APIError("messages must be a non-empty list.", param="messages")
    conv = []
    for m in messages:
        if not isinstance(m, dict) or "role" not in m:
            raise APIError("each message must be an object with a 'role'.", param="messages")
        content = m.get("content")
        if content is None:
            content = []
        elif isinstance(content, str):
            content = [content]
        elif not isinstance(content, list):
            raise APIError("message content must be a string or a list of parts.", param="messages")
        parts = []
        for p in content:
            if isinstance(p, str):
                parts.append({"type": "text", "text": p})
            elif isinstance(p, dict) and p.get("type") in ("text", "input_text", "output_text"):
                if p.get("text") is None:       # vLLM 은 내용 없는 부분을 경고 후 건너뜀
                    continue
                parts.append({"type": "text", "text": p["text"]})
            elif isinstance(p, dict) and p.get("type") == "refusal" and p.get("refusal") is not None:
                parts.append({"type": "text", "text": p["refusal"]})
            else:
                t = p.get("type") if isinstance(p, dict) else type(p).__name__
                raise APIError(f"content part type {t!r} is not supported (text only).", param="messages")
        msg = {"role": m["role"], "content": parts}
        if m["role"] == "tool":                 # vLLM: tool 메시지는 텍스트를 줄바꿈으로 이어 문자열로
            msg["content"] = "\n".join(x["text"] for x in parts)
            if "tool_call_id" in m:
                msg["tool_call_id"] = m["tool_call_id"]
        if m["role"] == "assistant":
            if m.get("tool_calls"):
                msg["tool_calls"] = m["tool_calls"]
            if m.get("reasoning") is not None:
                msg["reasoning"] = msg["reasoning_content"] = m["reasoning"]
        if isinstance(m.get("name"), str):
            msg["name"] = m["name"]
        conv.append(msg)
    return conv


def render_prompt(tok, req, default_kwargs=None):
    """chat template 적용 → 토큰 id. 기본 kwargs ({"enable_thinking": False}) 위에 요청의 chat_template_kwargs 를 덮음."""
    kw = dict(DEFAULT_CHAT_TEMPLATE_KWARGS if default_kwargs is None else default_kwargs)
    ctk = req.get("chat_template_kwargs") or {}
    if not isinstance(ctk, dict):
        raise APIError("chat_template_kwargs must be an object.", param="chat_template_kwargs")
    kw.update(ctk)
    for k in ("tokenize", "conversation", "messages", "tools", "chat_template", "return_dict"):
        kw.pop(k, None)
    add_gen = req.get("add_generation_prompt", True)
    cont = bool(req.get("continue_final_message", False))
    if add_gen and cont:
        raise APIError("Cannot set both `continue_final_message` and `add_generation_prompt` to True.")
    conv = to_conversation(req.get("messages"))
    kw.setdefault("add_generation_prompt", bool(add_gen))
    kw.setdefault("continue_final_message", cont)
    try:
        text = tok.apply_chat_template(conv, tokenize=False, **kw)
    except Exception as e:  # noqa: BLE001  (템플릿이 거절한 입력 → vLLM 도 400)
        raise APIError(f"Chat template rejected the request: {e}")
    return tok.encode(text, add_special_tokens=bool(req.get("add_special_tokens", False)))


def split_reasoning(text):
    """vLLM gemma4 파서 (non-streaming) 근사: <|channel>…<channel|> → reasoning, 나머지 → content.
    첫 출력이 'thought\\n' 으로 시작하거나 여는 표시 없이 <channel|> 가 나오면 앞에 <|channel> 이 있던 것으로 봄."""
    if CHANNEL_START not in text and (CHANNEL_END in text or text.startswith(THOUGHT_PREFIX) or text == "thought"):
        text = CHANNEL_START + text
    content, reasoning, i, inside = [], [], 0, False
    while i < len(text):
        if not inside:
            a, b = text.find(CHANNEL_START, i), text.find(CHANNEL_END, i)
            nxt = min(x for x in (a, b, len(text)) if x >= 0)
            content.append(text[i:nxt])
            if nxt == len(text):
                break
            if nxt == a:
                inside, i = True, a + len(CHANNEL_START)
            else:                                   # 내용 상태의 <channel|> 는 버림
                i = b + len(CHANNEL_END)
        else:
            b = text.find(CHANNEL_END, i)
            a = text.find(CHANNEL_START, i)
            if 0 <= a < (b if b >= 0 else len(text)):  # 추론 안의 <|channel> 는 버림
                reasoning.append(text[i:a]); i = a + len(CHANNEL_START); continue
            if b < 0:
                reasoning.append(text[i:]); break
            reasoning.append(text[i:b]); inside, i = False, b + len(CHANNEL_END)
    r = "".join(reasoning)
    if r.startswith(THOUGHT_PREFIX):
        r = r[len(THOUGHT_PREFIX):]
    elif r == "thought":
        r = ""
    r = r.rstrip()
    c = "".join(content)
    return (r or None), (c or None)


def parse_request(req, model_name, max_model_len):
    """요청 확인 + 엔진 설정 추출 (프롬프트 렌더링 전 단계, vLLM 의 검사 순서를 따름)."""
    if not isinstance(req, dict):
        raise APIError("request body must be a JSON object.")
    model = req.get("model")
    if model and model != model_name:
        raise APIError(f"The model `{model}` does not exist. Valid aliases: {model_name}.",
                       status=404, err_type="NotFoundError", param="model")
    if req.get("stream"):
        raise APIError("stream=true is not supported by this server.", param="stream")
    if req.get("logprobs") or (req.get("top_logprobs") or 0) or req.get("prompt_logprobs") is not None:
        raise APIError("logprobs are not supported by this server.", param="logprobs")
    rf = req.get("response_format")
    if rf is not None and not (isinstance(rf, dict) and rf.get("type") == "text"):
        raise APIError("response_format (structured output) is not supported by this server.",
                       param="response_format")
    if req.get("structured_outputs") or req.get("guided_json") or req.get("guided_regex") or req.get("guided_choice"):
        raise APIError("structured outputs are not supported by this server.", param="structured_outputs")
    if req.get("tools"):
        raise APIError("tools are not supported by this server.", param="tools")
    if req.get("ignore_eos"):
        raise APIError("ignore_eos is not supported by this server.", param="ignore_eos")
    if (req.get("min_tokens") or 0) > 0:
        raise APIError("min_tokens is not supported by this server.", param="min_tokens")
    if req.get("use_beam_search") or req.get("echo"):
        raise APIError("use_beam_search / echo are not supported by this server.")
    if req.get("include_stop_str_in_output"):
        raise APIError("include_stop_str_in_output is not supported by this server.",
                       param="include_stop_str_in_output")
    n = _int_field(req, "n")
    n = 1 if n is None else n
    if n < 1:
        raise APIError(f"n must be at least 1, got {n}.", param="n")
    mct = _int_field(req, "max_completion_tokens")
    mt = mct if mct is not None else _int_field(req, "max_tokens")
    pname = "max_completion_tokens" if mct is not None else "max_tokens"
    if mt is not None and mt > max_model_len:
        raise APIError(f"{pname}={mt} cannot be greater than max_model_len={max_model_len}. "
                       f"Please request fewer output tokens.", param=pname)
    stop = req.get("stop") or []
    if isinstance(stop, str):
        stop = [stop]
    if not isinstance(stop, list) or not all(isinstance(s, str) for s in stop):
        raise APIError("stop must be a string or a list of strings.", param="stop")
    stop_ids = req.get("stop_token_ids") or []
    if not isinstance(stop_ids, list) or not all(isinstance(x, int) for x in stop_ids):
        raise APIError("stop_token_ids must be a list of integers.", param="stop_token_ids")
    return {"n": n, "max_tokens": mt, "stop": [s for s in stop if s], "stop_token_ids": stop_ids}


def clamp_max_tokens(max_tokens, prompt_len, max_model_len):
    """vLLM get_max_tokens + SamplingParams 검사."""
    if prompt_len > max_model_len:
        raise APIError(f"This model's maximum context length is {max_model_len} tokens. However, your prompt "
                       f"contains {prompt_len} input tokens, which exceeds this limit even without any output "
                       f"tokens. Please reduce the length of the input prompt.", param="input_tokens")
    room = max_model_len - prompt_len
    mt = room if max_tokens is None else min(room, max_tokens)
    if mt < 1:
        raise APIError(f"max_tokens must be at least 1, got {mt}.")
    return mt


def finish_output(tok, out, eos, stop):
    """엔진 출력 토큰 → (text, finish_reason, stop_reason). 정지 토큰 글자는 빼고, stop 문자열은 처음 나온 곳에서 자름."""
    finish, stop_reason, ids = "length", None, list(out)
    if ids and ids[-1] in eos:
        finish = "stop"
        stop_reason = None if ids[-1] == TOKENIZER_EOS else ids[-1]
        ids = ids[:-1]
    text = tok.decode(ids, skip_special_tokens=False)
    hits = [(text.find(s), s) for s in stop if s in text]
    if hits:
        pos, s = min(hits)
        text, finish, stop_reason = text[:pos], "stop", s
    return text, finish, stop_reason


def stop_hit(tok, toks, stop, n_new):
    """진행 중 확인: 출력 토큰 toks 의 끝부분 (새 토큰 n_new 개 + stop 문자열 길이만큼 앞) 에 stop 문자열이 있는가.
    마지막 결과는 finish_output 이 전체를 디코드해 처음 나온 곳에서 자르므로, 여기서는 '나왔는지' 만 보면 됨."""
    back = n_new + max(len(x) for x in stop) + 4
    tail = tok.decode(toks[-back:], skip_special_tokens=False)
    return any(x in tail for x in stop)


def make_handler(tok, sched, *, model_name=MODEL_NAME, max_model_len=MAX_MODEL_LEN, eos=EOS,
                 default_chat_template_kwargs=None, root=MODEL_DIR):
    created = int(time.time())

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *x):
            pass

        def _send(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                self.close_connection = True                # 클라이언트가 먼저 끊음

        def _client_gone(self):
            """기다리는 동안 클라이언트가 연결을 끊었는가 (읽을 수 있는데 0 바이트 = 상대가 닫음)."""
            try:
                r, _, _ = select.select([self.connection], [], [], 0)
                if not r:
                    return False
                return self.connection.recv(1, socket.MSG_PEEK) == b""
            except (OSError, ValueError):
                return True

        def _err(self, e):
            self._send(e.status, error_body(str(e), e.status, e.err_type, e.param))

        def do_GET(self):
            p = self.path.split("?")[0].rstrip("/")
            if p == "/v1/models":
                self._send(200, {"object": "list", "data": [{
                    "id": model_name, "object": "model", "created": created, "owned_by": "vllm",
                    "root": root, "parent": None, "max_model_len": max_model_len, "permission": []}]})
            elif p in ("/health", "/ping"):
                self.send_response(503 if getattr(sched, "dead", False) else 200)
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self._send(404, error_body("Not Found", 404, "NotFoundError"))

        def do_POST(self):
            p = self.path.split("?")[0].rstrip("/")
            try:
                n_bytes = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n_bytes) if n_bytes else b""
                if p != "/v1/chat/completions":
                    raise APIError("Not Found", status=404, err_type="NotFoundError")
                try:
                    req = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as e:
                    raise APIError(f"Invalid JSON body: {e}")
                cfg = parse_request(req, model_name, max_model_len)
                ids = render_prompt(tok, req, default_chat_template_kwargs)
                max_tokens = clamp_max_tokens(cfg["max_tokens"], len(ids), max_model_len)
            except APIError as e:
                return self._err(e)
            except (TypeError, ValueError, AttributeError) as e:  # 필드 형식이 틀린 요청 (예: min_tokens 가 문자열)
                return self._err(APIError(f"Invalid request: {e}"))
            stop_eos = tuple(eos) + tuple(x for x in cfg["stop_token_ids"] if x not in eos)
            r = {"prompt_ids": ids, "eos": stop_eos, "max_tokens": max_tokens, "event": threading.Event()}
            if cfg["stop"]:
                # 엔진이 단계마다 보내는 새 토큰으로 stop 문자열을 확인 → 나오면 엔진에서 중단하고 지금까지의 출력으로 끝냄
                stop = cfg["stop"]

                def on_progress(toks, n_new, r=r):
                    if stop_hit(tok, toks, stop, n_new):
                        r["out"] = list(toks)
                        return True                        # 클라이언트가 중단을 보내고 event 를 세움
                    return False
                r["on_progress"] = on_progress
            try:
                sched.submit(r)
                while not r["event"].wait(0.5):
                    if self._client_gone():                 # 끊긴 클라이언트의 요청은 엔진에서 중단 (슬롯·KV 반환)
                        if hasattr(sched, "abort"):
                            sched.abort(r)
                        self.close_connection = True
                        return
                if r.get("error"):
                    return self._send(503, error_body(r["error"], 503, "ServiceUnavailableError"))
                text, finish, stop_reason = finish_output(tok, r["out"], stop_eos, cfg["stop"])
            except EngineDead as e:
                return self._send(503, error_body(str(e), 503, "ServiceUnavailableError"))
            except Exception as e:  # noqa: BLE001
                return self._send(500, error_body(f"{type(e).__name__}: {e}", 500, "InternalServerError"))
            reasoning, content = split_reasoning(text)
            choice = {"message": {"role": "assistant", "content": content, "refusal": None, "annotations": None,
                                  "audio": None, "function_call": None, "reasoning": reasoning},
                      "logprobs": None, "finish_reason": finish, "stop_reason": stop_reason,
                      "token_ids": None}
            ntok = len(r["out"])
            self._send(200, {
                "id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion", "created": int(time.time()),
                "model": model_name,
                "choices": [{"index": i, **choice} for i in range(cfg["n"])],
                "service_tier": None, "system_fingerprint": None,
                "usage": {"prompt_tokens": len(ids), "total_tokens": len(ids) + ntok * cfg["n"],
                          "completion_tokens": ntok * cfg["n"], "prompt_tokens_details": None},
                "prompt_logprobs": None, "prompt_token_ids": None, "kv_transfer_params": None})

    return H


class EngineDead(Exception):
    pass


class EngineClient:
    """프론트엔드 쪽 대리자 (vLLM 의 API 서버 ↔ EngineCore 분리와 같은 구조).
    HTTP·chat template·토큰화·디코딩은 이 프로세스, 스케줄러·GPU 는 엔진 프로세스. 큐로 토큰 ID 만 주고받음.
    엔진으로: ("add", id, 프롬프트, eos, max_tokens, 진행 토큰 필요 여부) / ("abort", id).
    엔진에서: ("done", id, 출력) / ("p", id, 새 토큰). proc 를 주면 엔진 프로세스가 죽었는지 지켜봄."""

    def __init__(self, req_q, res_q, proc=None):
        self.req_q, self.res_q, self.proc = req_q, res_q, proc
        self.pending = {}
        self.lock = threading.Lock()
        self.next_id = 0
        self.dead = False
        threading.Thread(target=self._recv, daemon=True).start()
        if proc is not None:
            threading.Thread(target=self._watch, daemon=True).start()

    def submit(self, r):
        with self.lock:
            if self.dead:
                raise EngineDead("engine process is not running")
            rid = self.next_id
            self.next_id += 1
            r["rid"] = rid
            r["toks"] = []
            self.pending[rid] = r
        self.req_q.put(("add", rid, list(r["prompt_ids"]), tuple(r["eos"]), int(r["max_tokens"]), "on_progress" in r))

    def abort(self, r):
        with self.lock:
            live = self.pending.pop(r.get("rid"), None) is not None
        if live:
            self.req_q.put(("abort", r["rid"]))

    def _recv(self):
        while True:
            msg = self.res_q.get()
            kind, rid = msg[0], msg[1]
            with self.lock:
                r = self.pending.get(rid)
                if r is not None and kind == "done":
                    del self.pending[rid]
            if r is None:
                continue
            if kind == "done":
                r["out"] = msg[2]
                r["finished"] = True
                r["event"].set()
            else:                                   # 진행 토큰: stop 문자열 확인
                r["toks"].extend(msg[2])
                if r["on_progress"](r["toks"], len(msg[2])):
                    self.abort(r)
                    r["finished"] = True
                    r["event"].set()

    def _watch(self):
        self.proc.join()
        with self.lock:
            self.dead = True
            waiting = list(self.pending.values())
            self.pending.clear()
        print(f"engine process exited (code {self.proc.exitcode}); failing {len(waiting)} pending request(s)", flush=True)
        for r in waiting:
            r["error"] = f"engine process exited (code {self.proc.exitcode})"
            r["event"].set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--kv-blocks", type=int, default=KV_BLOCKS)
    ap.add_argument("--served-model-name", default=MODEL_NAME)
    ap.add_argument("--max-model-len", type=int, default=MAX_MODEL_LEN)
    ap.add_argument("--default-chat-template-kwargs", default=json.dumps(DEFAULT_CHAT_TEMPLATE_KWARGS))
    a = ap.parse_args()
    if a.max_model_len > MAX_MODEL_LEN:     # 엔진 (KV 블록표·RoPE 표·스케줄러) 은 config.MAX_MODEL_LEN 으로 고정
        raise SystemExit(f"--max-model-len {a.max_model_len} > engine limit {MAX_MODEL_LEN} (solo3090/config.py)")
    import multiprocessing as mp
    from transformers import AutoTokenizer
    ctx = mp.get_context("spawn")
    req_q, res_q, ready_q = ctx.Queue(), ctx.Queue(), ctx.Queue()
    env = {k: v for k, v in os.environ.items() if k.startswith(("SOLO_", "VLLM_", "CUDA", "PYTHON", "TRITON"))}
    from .engine import engine_main
    proc = ctx.Process(target=engine_main, args=(req_q, res_q, ready_q, a.kv_blocks, env), daemon=True)
    proc.start()
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    import queue as _queue
    while True:                                 # 엔진 준비 대기 (로드 중에 죽으면 멈추지 않고 끝냄)
        try:
            secs = ready_q.get(timeout=5)
            break
        except _queue.Empty:
            if not proc.is_alive():
                raise SystemExit(f"engine process exited during startup (code {proc.exitcode})")
    print(f"ready in {secs:.0f}s (engine process pid {proc.pid})", flush=True)
    client = EngineClient(req_q, res_q, proc)
    H = make_handler(tok, client, model_name=a.served_model_name, max_model_len=a.max_model_len,
                     default_chat_template_kwargs=json.loads(a.default_chat_template_kwargs))
    srv = ThreadingHTTPServer((a.host, a.port), H)
    try:
        srv.serve_forever()
    finally:
        proc.terminate()


if __name__ == "__main__":
    main()

"""server.py 의 HTTP 층이 vLLM 0.32 클라이언트 (scripts/distill) 와 맞는지 확인 — CPU 전용, 모델·GPU 없음.
가짜 스케줄러가 정해진 토큰을 돌려줌. 토크나이저 (models/gemma4-31b-w4a8) 만 읽음.
클라이언트의 실제 함수 (novel_speed31.call, backtranslate.call/translate — bt_test31 이 쓰는 경로) 를 그대로 호출.
실행: python tests/test_server_api.py
"""
import json
import os
import sys
import threading
import types
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # 혹시 torch 가 import 돼도 GPU 를 못 보게
SOLO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(SOLO)
sys.path.insert(0, SOLO)
sys.path.insert(0, REPO)

from transformers import AutoTokenizer  # noqa: E402

from solo3090 import server as S  # noqa: E402

# 클라이언트 모듈은 데이터 읽기용으로 pyarrow 를 import 하지만 HTTP 호출에는 안 씀 → 빈 모듈로 대신 (vllm 환경엔 pyarrow 없음)
for name in ("pyarrow", "pyarrow.dataset", "pyarrow.parquet"):
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules["pyarrow"].dataset = sys.modules["pyarrow.dataset"]
sys.modules["pyarrow"].parquet = sys.modules["pyarrow.parquet"]
try:
    import psutil
    _aff = psutil.Process().cpu_affinity()
except Exception:  # noqa: BLE001
    psutil = None
from scripts.distill import backtranslate as bt  # noqa: E402
from scripts.distill import novel_speed31 as ns  # noqa: E402
if psutil is not None:
    psutil.Process().cpu_affinity(_aff)          # 클라이언트 import 가 바꾼 코어 고정 되돌림

tok = AutoTokenizer.from_pretrained(S.MODEL_DIR)


class FakeSched:
    """sched.submit(r) 와 같은 계약: r 에 prompt_ids/eos/max_tokens/event, 끝나면 r["out"] 채우고 event.set().
    reply 문자열을 토큰으로 바꿔 max_tokens 까지 내고, 다 내면 stop_tok (기본 106 = <turn|>) 을 붙임."""

    def __init__(self):
        self.reply, self.stop_tok, self.reqs = "", 106, []
        self.lock = threading.Lock()

    def submit(self, r):
        with self.lock:
            self.reqs.append(r)
            reply = self.reply(r) if callable(self.reply) else self.reply
            stop_tok = self.stop_tok
        out = tok.encode(reply, add_special_tokens=False)
        if stop_tok is not None:
            out = out + [stop_tok]
        r["out"] = out[:r["max_tokens"]]
        threading.Thread(target=r["event"].set).start()   # 다른 스레드에서 끝남 (실제 엔진처럼)


class ServerAPITest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sched = FakeSched()
        H = S.make_handler(tok, cls.sched)
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        cls.url = cls.base + "/v1/chat/completions"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        self.sched.reply, self.sched.stop_tok = "", 106
        self.sched.reqs.clear()

    def post(self, body, path="/v1/chat/completions", raw=None):
        data = raw if raw is not None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.base + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))

    def chat(self, user="こんにちは", system=None, **kw):
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        return self.post({"model": "gemma4-31b", "messages": msgs, "temperature": 0.0, "max_tokens": 64,
                          "chat_template_kwargs": {"enable_thinking": False}, **kw})

    def assert_error(self, code, body, status, err_type="BadRequestError"):
        self.assertEqual(code, status, body)
        self.assertEqual(set(body["error"]), {"message", "type", "param", "code"})
        self.assertEqual(body["error"]["code"], status)
        self.assertEqual(body["error"]["type"], err_type)

    # ---- 엔드포인트 ----
    def test_models(self):
        with urllib.request.urlopen(self.base + "/v1/models") as r:
            j = json.loads(r.read())
        self.assertEqual(j["object"], "list")
        self.assertEqual(j["data"][0]["id"], "gemma4-31b")
        self.assertEqual(j["data"][0]["object"], "model")
        self.assertEqual(j["data"][0]["max_model_len"], 8192)
        with urllib.request.urlopen(self.base + "/health") as r:
            self.assertEqual(r.status, 200)

    def test_unknown_path(self):
        code, j = self.post({}, path="/v1/completions")
        self.assert_error(code, j, 404, "NotFoundError")

    # ---- 프롬프트 (vLLM 과 같은 렌더링) ----
    def test_prompt_rendering(self):
        self.sched.reply = "x"
        self.chat(user=" hello\nworld ", system="SYS line")
        ids = self.sched.reqs[-1]["prompt_ids"]
        self.assertEqual(ids[0], 2)
        self.assertEqual(ids.count(2), 1, "BOS 는 템플릿이 1번만")
        # vLLM 은 이 템플릿을 'openai' 형식으로 감지 → 문자열이 [{"type":"text"}] 로 바뀌어 시스템 뒤에 공백 1개
        self.assertEqual(tok.decode(ids, skip_special_tokens=False),
                         "<bos><|turn>system\nSYS line <turn|>\n<|turn>user\nhello\nworld<turn|>\n"
                         "<|turn>model\n<|channel>thought\n<channel|>")
        # chat_template_kwargs 없이 보내도 기본 enable_thinking=false
        self.post({"model": "gemma4-31b", "messages": [{"role": "user", "content": "a"}], "max_tokens": 8})
        self.assertTrue(tok.decode(self.sched.reqs[-1]["prompt_ids"], skip_special_tokens=False)
                        .endswith("<|turn>model\n<|channel>thought\n<channel|>"))
        self.assertEqual(self.sched.reqs[-1]["eos"], (1, 106, 50))

    def test_vllm_detects_openai_format(self):
        try:
            from vllm.renderers.hf import _detect_content_format
        except Exception as e:  # noqa: BLE001
            self.skipTest(f"vllm import failed: {e}")
        with open(os.path.join(S.MODEL_DIR, "chat_template.jinja"), encoding="utf-8") as f:
            t = f.read()
        self.assertEqual(_detect_content_format(t, default="string"), "openai")

    # ---- 클라이언트: novel_speed31.call ----
    def test_novel_speed31(self):
        ns.URL = self.url
        self.sched.reply = "1: 안녕하세요.\n2: 나는 사라다."
        hyp, p, c, dt = ns.call(["こんにちは。", "私はサラです。"], [("サラ", "사라")], "gemma4-31b")
        self.assertEqual(hyp, ["안녕하세요.", "나는 사라다."])
        r = self.sched.reqs[-1]
        self.assertEqual(p, len(r["prompt_ids"]))
        self.assertEqual(c, len(r["out"]))                    # 정지 토큰 포함 (vLLM 과 같음)
        self.assertEqual(r["max_tokens"], max(256, (6 + 7) * 3 + 64))

    # ---- 클라이언트: backtranslate (bt_test31 이 쓰는 경로, USE_SCHEMA=False) ----
    def test_backtranslate_ok(self):
        bt.USE_SCHEMA = False
        self.sched.reply = '{"1": "こんにちは。", "2": "ありがとう。"}'
        out, toks, mode = bt.translate(self.url, "gemma4-31b", ["안녕하세요.", "고마워요."], "")
        self.assertEqual((out, mode), (["こんにちは。", "ありがとう。"], "ok"))
        self.assertEqual(toks, len(self.sched.reqs[-1]["out"]))

    def test_backtranslate_retry_single(self):
        bt.USE_SCHEMA = False

        def reply(r):          # 2줄 묶음엔 틀린 JSON, 1줄 요청엔 맞는 JSON
            text = tok.decode(r["prompt_ids"])
            return '{"1": "ひとつ"}' if "고마워요" not in text or "안녕" not in text else "not json"
        self.sched.reply = reply
        out, toks, mode = bt.translate(self.url, "gemma4-31b", ["안녕하세요.", "고마워요."], "")
        self.assertEqual(mode, "single")                 # temperature 0.3 재시도도 greedy 라 같은 결과 → 한 줄씩
        self.assertEqual(out, ["ひとつ", "ひとつ"])
        self.assertEqual(len(self.sched.reqs), 4)

    def test_backtranslate_schema_rejected(self):
        bt.USE_SCHEMA = True
        try:
            with self.assertRaises(urllib.error.HTTPError) as cm:
                bt.call(self.url, "gemma4-31b", ["안녕"], "", 0.0)
            self.assertEqual(cm.exception.code, 400)
            j = json.loads(cm.exception.read())
            self.assertEqual(j["error"]["param"], "response_format")
        finally:
            bt.USE_SCHEMA = False
        self.assertEqual(self.sched.reqs, [])

    # ---- 응답 필드 ----
    def test_response_shape_and_finish(self):
        self.sched.reply = "안녕"
        code, j = self.chat()
        self.assertEqual(code, 200)
        self.assertEqual(j["object"], "chat.completion")
        self.assertTrue(j["id"].startswith("chatcmpl-"))
        self.assertEqual(j["model"], "gemma4-31b")
        ch = j["choices"][0]
        self.assertEqual((ch["index"], ch["message"]["role"], ch["message"]["content"]), (0, "assistant", "안녕"))
        self.assertEqual((ch["finish_reason"], ch["stop_reason"]), ("stop", 106))
        self.assertIsNone(ch["message"]["reasoning"])
        u = j["usage"]
        self.assertEqual(u["total_tokens"], u["prompt_tokens"] + u["completion_tokens"])
        # <eos>(1) 로 멈추면 stop_reason null
        self.sched.stop_tok = 1
        _, j = self.chat()
        self.assertEqual((j["choices"][0]["finish_reason"], j["choices"][0]["stop_reason"]), ("stop", None))
        # 길이 제한
        self.sched.reply, self.sched.stop_tok = "가 " * 200, None
        _, j = self.chat(max_tokens=5)
        self.assertEqual(j["choices"][0]["finish_reason"], "length")
        self.assertEqual(j["usage"]["completion_tokens"], 5)
        # 빈 출력 → content null (vLLM 파서와 같음)
        self.sched.reply, self.sched.stop_tok = "", 106
        _, j = self.chat()
        self.assertIsNone(j["choices"][0]["message"]["content"])

    def test_reasoning_split(self):
        self.sched.reply = "<|channel>thought\n생각<channel|>번역문"
        _, j = self.chat()
        m = j["choices"][0]["message"]
        self.assertEqual((m["content"], m["reasoning"]), ("번역문", "생각"))
        self.sched.reply = "<|channel>thought\n<channel|>번역문"
        _, j = self.chat()
        self.assertEqual((j["choices"][0]["message"]["content"], j["choices"][0]["message"]["reasoning"]),
                         ("번역문", None))

    def test_stop_string_and_n(self):
        self.sched.reply = "하나\n둘\n셋"
        _, j = self.chat(stop=["\n둘"], n=2, top_p=0.9, seed=3)
        self.assertEqual(len(j["choices"]), 2)
        self.assertEqual(j["choices"][1]["message"]["content"], "하나")
        self.assertEqual((j["choices"][0]["finish_reason"], j["choices"][0]["stop_reason"]), ("stop", "\n둘"))

    # ---- 길이·오류 (vLLM 0.32 규칙) ----
    def test_max_tokens_default_and_clamp(self):
        self.sched.reply = "x"
        self.post({"model": "gemma4-31b", "messages": [{"role": "user", "content": "a"}]})
        r = self.sched.reqs[-1]
        self.assertEqual(r["max_tokens"], 8192 - len(r["prompt_ids"]))
        code, _ = self.chat(max_tokens=8192)                     # 프롬프트+max_tokens > 8192 → 줄여서 200
        self.assertEqual(code, 200)
        r = self.sched.reqs[-1]
        self.assertEqual(r["max_tokens"], 8192 - len(r["prompt_ids"]))
        self.chat(max_completion_tokens=7, max_tokens=100)        # max_completion_tokens 우선
        self.assertEqual(self.sched.reqs[-1]["max_tokens"], 7)

    def test_errors_400(self):
        code, j = self.chat(max_tokens=9000)
        self.assert_error(code, j, 400)
        self.assertIn("cannot be greater than max_model_len=8192", j["error"]["message"])
        long_text = "猫が好きです。" * 3000
        self.assertGreater(len(tok.encode(long_text)), 8192)
        code, j = self.chat(user=long_text, max_tokens=10)
        self.assert_error(code, j, 400)
        self.assertIn("maximum context length is 8192 tokens", j["error"]["message"])
        code, j = self.chat(max_tokens=0)
        self.assert_error(code, j, 400)
        code, j = self.chat(stream=True)
        self.assert_error(code, j, 400)
        code, j = self.chat(logprobs=True)
        self.assert_error(code, j, 400)
        code, j = self.post(None, raw=b"{not json")
        self.assert_error(code, j, 400)
        code, j = self.post({"model": "gemma4-31b", "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "x"}}]}]})
        self.assert_error(code, j, 400)
        self.assertEqual(self.sched.reqs, [], "오류 요청은 엔진에 가면 안 됨")

    def test_wrong_model_404(self):
        code, j = self.chat()
        self.assertEqual(code, 200)
        code, j = self.post({"model": "gemma4-31b-qat", "messages": [{"role": "user", "content": "a"}]})
        self.assert_error(code, j, 404, "NotFoundError")
        self.assertEqual(j["error"]["param"], "model")
        code, _ = self.post({"messages": [{"role": "user", "content": "a"}], "max_tokens": 4})  # model 생략은 허용
        self.assertEqual(code, 200)


if __name__ == "__main__":
    res = unittest.main(exit=False, verbosity=2).result
    t = sys.modules.get("torch")
    assert t is None or not t.cuda.is_initialized(), "CUDA 가 초기화됨"
    sys.exit(0 if res.wasSuccessful() else 1)

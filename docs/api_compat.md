# solo3090 서버 ↔ vLLM 0.32 API 호환 (2026-12-04)

목표: `scripts/distill` 클라이언트가 URL·포트 그대로 (`http://127.0.0.1:8000/v1/chat/completions`) vLLM 대신 `python -m solo3090.server` 를 쓰게 함.
확인: `tests/test_server_api.py` (CPU 전용, 가짜 스케줄러, 클라이언트 함수를 실제로 호출) — 14개 통과.

## 클라이언트 × 필드

모든 클라이언트: `urllib.request`, POST `/v1/chat/completions`, 스트리밍 없음, `/v1/completions`·`/v1/models`·`/health` 호출 없음.

| 클라이언트 | 보내는 필드 | 읽는 응답 필드 | 우리 서버 |
|---|---|---|---|
| novel_speed31.py | model(기본 gemma4-31b), messages(system+user), temperature 0.0, max_tokens, chat_template_kwargs{enable_thinking:false} | choices[0].message.content, usage.prompt_tokens, usage.completion_tokens | 그대로 됨 |
| backtranslate.py (USE_SCHEMA=False 기본) | 위와 같음 + temperature 0.3 재시도 | choices[0].message.content, usage.completion_tokens | 됨. 0.3 재시도도 greedy 라 같은 결과 → 바로 한 줄씩 모드로 넘어감 |
| backtranslate.py (USE_SCHEMA=True) | + response_format json_schema | 〃 | **400** (구조화 출력 없음) |
| bt_test31.py | backtranslate.translate 사용 (USE_SCHEMA=False). model 기본 `gemma4-31b-qat` | 〃 | 됨. 단 모델 이름이 다르면 vLLM 처럼 404 → 인자로 `gemma4-31b` |
| flores_llm.py | backtranslate.translate 사용 | 〃 | 됨 |
| llm_translate.py, review.py | model, messages, temperature, max_tokens, chat_template_kwargs | content, usage.prompt/completion_tokens | 됨 |
| bt_review.py | + response_format json_schema (항상) | content | **400** |
| aozora_translate.py (사용 안 함) | + n, top_p, top_k, (response_format) | choices[*] | n 은 같은 답 n 개 복사, top_p/top_k 무시 |

finish_reason, reasoning, logprobs 를 읽는 클라이언트는 없음.

## vLLM 서버 설정이 뜻하는 것 (serve31_vllm.sh → serve_gemma.sh)
- `--served-model-name gemma4-31b`, `--max-model-len 8192`, `--reasoning-parser gemma4`, `--default-chat-template-kwargs '{"enable_thinking": false}'`.
- 템플릿이 enable_thinking=false 일 때 생성 프롬프트 끝에 `<|channel>thought\n<channel|>` 를 붙임 → 모델은 바로 본문을 냄.
- gemma4 파서: `skip_special_tokens=False` 로 디코드 후 `<|channel>…<channel|>` 안은 `message.reasoning` (0.32 는 `reasoning_content` 없음), 나머지는 `content` (비면 null).
- 정지: generation_config eos [1, 106, 50]. 1 은 eos (stop_reason null), 106 `<turn|>`·50 `<|tool_response>` 은 stop_token_ids (stop_reason = id). 정지 토큰 글자는 출력에서 빠지고 completion_tokens 에는 들어감.

## 우리 서버가 vLLM 과 같게 한 것
- 프롬프트: vLLM 은 이 템플릿을 content 형식 `openai` 로 감지 → 문자열 content 를 `[{"type":"text","text":…}]` 로 바꿔 렌더링. 그래서 **시스템 메시지 뒤에 공백 1개** (`SYS <turn|>`) 가 붙음. 예전 server.py 는 문자열 그대로 넣어 이 공백이 없었음 (프롬프트가 vLLM 과 달랐음) → 고침.
- 토큰화 `add_special_tokens=False` (BOS 는 템플릿이 1번). 기본 chat_template_kwargs `{"enable_thinking": false}`, 요청 값이 덮어씀.
- max_tokens / max_completion_tokens (후자 우선). 없으면 `8192 - 프롬프트 길이`.
- **프롬프트+max_tokens > 8192 는 400 이 아님**: vLLM 0.32 는 max_tokens 를 남은 길이로 줄여서 처리 (`get_max_tokens`). 400 은 ① max_tokens > 8192 ② 프롬프트 > 8192 ③ 줄인 값이 0 (프롬프트 = 8192) ④ max_tokens < 1. 메시지 문구도 vLLM 과 같음.
- 오류 형식 `{"error": {"message", "type", "param", "code"}}`. 모델 이름 다름 → 404 NotFoundError (param "model"), model 생략은 허용. 잘못된 JSON → 400.
- 응답: id `chatcmpl-…`, object, created, model, choices[{index, message{role, content, reasoning, …}, finish_reason ("stop"/"length"), stop_reason}], usage{prompt_tokens, completion_tokens, total_tokens}.
- `/v1/models` 형식 (id, object, created, owned_by "vllm", root, max_model_len), `/health` 200.

## 다른 점 (지원 안 함 / 무시)
- greedy 전용: temperature, top_p, top_k, min_p, seed, presence/frequency/repetition_penalty 는 **받고 무시** (temperature>0 이어도 greedy).
- n>1: 생성 1번 후 같은 답 n 개 (vLLM 의 temperature 0 과 같은 결과). usage.completion_tokens 는 n 배.
- stop 문자열: 생성 후 처음 나온 곳에서 자름 (내용은 같고, 정지 토큰까지 생성하므로 completion_tokens 는 vLLM 보다 클 수 있음). stop_token_ids 는 엔진 eos 에 더해 실제로 멈춤.
- **400 으로 거절**: stream, logprobs/top_logprobs/prompt_logprobs, response_format(json_schema·json_object; "text" 만 허용), structured_outputs/guided_*, tools, ignore_eos, min_tokens>0, use_beam_search, echo, include_stop_str_in_output, 이미지·오디오 content.
- `/v1/completions`, `/v1/responses`, `/tokenize`, 스트리밍(SSE) 없음 — 쓰는 클라이언트 없음.
- reasoning 분리는 gemma4 파서의 비스트리밍 경로를 단순화한 것. `<|tool_call>` 은 파싱하지 않고 content 에 남음 (tools 거절이라 실제로는 안 나옴).
- 글자 수 기반 사전 검사 (vLLM `_text_len_check`) 는 없음 — 토큰 수 검사만.

## 실행
`python -m solo3090.server --port 8000 --served-model-name gemma4-31b --max-model-len 8192` (옵션 `--host`, `--kv-blocks`, `--default-chat-template-kwargs`).
엔진 쪽 (`sched.submit(r)`, r = prompt_ids/eos/max_tokens/event → `r["out"]`) 은 그대로. 엔진이 8192 토큰 문맥을 실제로 담을 수 있는지는 kv-blocks 설정 쪽에서 확인 필요.

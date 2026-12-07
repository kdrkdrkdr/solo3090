"""vLLM 로컬 패치 적용 (다른 PC 에서도 같은 상태로 만들기).

사용: <vllm 이 설치된 python> patches/vllm_0.32_windows/apply.py [--check] [--revert]
- 설치된 vllm 위치를 찾아서 vllm_gemma4_local.patch 를 git apply 로 적용 (git 저장소가 아니어도 됨)
- 이미 적용돼 있으면 건너뜀. 적용 전 원본은 <파일>.orig_bak 으로 남김 (이미 있으면 덮어쓰지 않음)
- --revert: 패치 되돌리기
대상 버전: vllm 0.32.0 (vllm-windows). 다른 버전이면 --check 로 먼저 확인.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PATCH = HERE / "vllm_gemma4_local.patch"
FILES = [
    "vllm/model_executor/models/gemma4.py",            # 8비트 임베딩을 출력층에도 (Triton 커널)
    "vllm/model_executor/models/gemma4_mtp.py",        # MTP 추측 모델 출력층도 8비트
    "vllm/v1/attention/ops/int4_per_token_head.py",    # int4 KV 어텐션: 16비트 곱셈·타일 튜닝·정렬 로드·RHT 회전 커널 합치기
    "vllm/v1/attention/backends/triton_attn.py",       # int4 KV 분리 배치 (head 512 층, 뷰만 바꿈)
    "vllm/model_executor/layers/quantization/utils/marlin_utils.py",  # int8 양자화 + 전역 스케일 한 커널
    "vllm/model_executor/layers/quantization/utils/int8_utils.py",    # 위 합친 양자화 커널
]
# 쓰지 않는 실험 수정(TurboQuant 선택, 3D 버퍼, 층별 8비트 끄기, 활성값 통계, 다른 추측 모델 공유)은
# unused/vllm_unused_experiments.patch 에 따로 보관 (적용하지 않음, triton_attn·marlin_utils 는 이 패치와 겹치니 함께 적용 금지)


def git(args, cwd):
    return subprocess.run(["git", "apply", *args, str(PATCH)], cwd=cwd, capture_output=True, text=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--revert", action="store_true")
    a = ap.parse_args()
    import vllm
    site = Path(vllm.__file__).resolve().parent.parent
    print("vllm", vllm.__version__, "at", site)
    if vllm.__version__ != "0.32.0":
        print("주의: 패치는 0.32.0 기준. --check 결과를 보고 판단할 것")
    applied = git(["--check", "--reverse", "-p1"], site).returncode == 0
    if a.revert:
        if not applied:
            print("적용돼 있지 않음"); return
        r = git(["--reverse", "-p1"], site); print(r.stdout, r.stderr or "되돌림 완료"); return
    if applied:
        print("이미 적용됨"); return
    chk = git(["--check", "-p1"], site)
    if chk.returncode != 0:
        print("적용 불가 (버전이 다르거나 파일이 이미 수정됨):\n", chk.stderr); sys.exit(1)
    if a.check:
        print("적용 가능"); return
    for f in FILES:
        p = site / f
        b = p.with_name(p.name + ".orig_bak")
        if not b.exists():
            shutil.copy2(p, b)
    r = git(["-p1"], site)
    if r.returncode != 0:
        print(r.stderr); sys.exit(1)
    for f in FILES:  # 오래된 바이트코드 지우기
        for pyc in (site / f).parent.glob(f"__pycache__/{Path(f).stem}.*.pyc"):
            pyc.unlink()
    print("적용 완료")


if __name__ == "__main__":
    main()

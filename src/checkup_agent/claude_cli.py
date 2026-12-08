"""Claude Code CLI(`claude -p`)로 구조화 출력을 받는 실행기.

API 키 없이 로그인된 Claude 계정으로 돈다.
이미지는 stream-json 입력으로 메시지에 바로 넣는다(도구 호출 없음).

- 결과는 요청 내용의 해시로 `runs/cache/` 에 저장해서 같은 호출을 다시 하지 않는다
  (구독 사용량 절약).
- CLI가 돌려주는 토큰 수와 `total_cost_usd`(API 단가 환산값)를 함께 기록한다.
"""

import asyncio
import base64
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel

DEFAULT_MODEL = "claude-opus-5-5"
CACHE_DIR = Path(__file__).resolve().parents[2] / "runs" / "cache"


class ClaudeCLIError(RuntimeError):
    """CLI 호출 실패 (종료 코드, 시간 초과, 구조화 출력 없음 등)."""


class CLIResult(BaseModel):
    structured: dict[str, Any]
    input_tokens: int  # 캐시 생성·읽기 포함
    output_tokens: int
    cost_usd: float  # API 단가로 환산한 값 (구독에서는 실제 청구 아님)
    duration_ms: int  # CLI가 잰 모델 시간
    wall_s: float  # 프로세스 시작부터 끝까지 (CLI 시작 시간 포함)
    cached: bool = False


def image_block(path: Path) -> dict[str, Any]:
    media = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    data = base64.b64encode(path.read_bytes()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": media, "data": data}}


def text_block(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def _cache_key(model: str, system: str, schema: dict[str, Any], content: list[dict]) -> str:
    h = hashlib.sha256()
    h.update(json.dumps([model, system, schema, content], sort_keys=True).encode())
    return h.hexdigest()[:32]


def parse_stream(stdout: str) -> dict[str, Any]:
    """stream-json 출력에서 result 이벤트를 꺼낸다."""
    result = None
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "result":
            result = event
    if result is None:
        raise ClaudeCLIError(f"result 이벤트가 없습니다: {stdout[-300:]}")
    if result.get("is_error"):
        raise ClaudeCLIError(f"CLI 오류: {result.get('result') or result.get('subtype')}")
    if result.get("structured_output") is None:
        raise ClaudeCLIError("구조화 출력(structured_output)이 없습니다")
    return result


class ClaudeCLI:
    """`claude -p` 를 동시에 여러 개 돌리는 실행기."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        concurrency: int = 3,
        timeout_s: float = 300.0,
        executable: str = "claude",
        cache_dir: Path | None = CACHE_DIR,
    ) -> None:
        self.model = model
        self._sem = asyncio.Semaphore(concurrency)
        self._timeout_s = timeout_s
        self._exe = executable
        self._cache_dir = cache_dir
        # 프로젝트 CLAUDE.md 등이 섞이지 않게 빈 임시 폴더에서 실행
        self._workdir = tempfile.mkdtemp(prefix="checkup-cli-")

    def command(self, system: str, schema: dict[str, Any]) -> list[str]:
        return [
            self._exe, "-p",
            "--input-format", "stream-json",
            "--output-format", "stream-json", "--verbose",
            "--model", self.model,
            "--system-prompt", system,
            "--json-schema", json.dumps(schema, ensure_ascii=False),
            "--tools", "",
            "--no-session-persistence",
            "--setting-sources", "",
        ]  # fmt: skip

    async def run(
        self, system: str, schema: dict[str, Any], content: list[dict[str, Any]]
    ) -> CLIResult:
        """사용자 메시지 하나(content 블록들)를 보내고 구조화 출력을 받는다."""
        key = _cache_key(self.model, system, schema, content)
        cache_file = self._cache_dir / f"{key}.json" if self._cache_dir else None
        if cache_file and cache_file.exists():
            hit = CLIResult.model_validate_json(cache_file.read_text())
            return hit.model_copy(update={"cached": True})
        if shutil.which(self._exe) is None:
            raise ClaudeCLIError(f"'{self._exe}' 명령을 찾을 수 없습니다")

        message = {"type": "user", "message": {"role": "user", "content": content}}
        async with self._sem:
            start = time.perf_counter()
            proc = await asyncio.create_subprocess_exec(
                *self.command(system, schema),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=self._workdir,
            )
            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate((json.dumps(message) + "\n").encode()),
                    timeout=self._timeout_s,
                )
            except TimeoutError as e:
                proc.kill()
                await proc.wait()
                raise ClaudeCLIError(f"{self._timeout_s:.0f}초 안에 응답이 없습니다") from e
            wall = time.perf_counter() - start
        if proc.returncode != 0 and not stdout:
            raise ClaudeCLIError(f"종료 코드 {proc.returncode}: {stderr.decode()[:300]}")

        event = parse_stream(stdout.decode())
        usage = event.get("usage") or {}
        result = CLIResult(
            structured=event["structured_output"],
            input_tokens=usage.get("input_tokens", 0)
            + usage.get("cache_creation_input_tokens", 0)
            + usage.get("cache_read_input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            cost_usd=float(event.get("total_cost_usd") or 0.0),
            duration_ms=int(event.get("duration_ms") or 0),
            wall_s=round(wall, 2),
        )
        if cache_file:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(result.model_dump_json())
        return result

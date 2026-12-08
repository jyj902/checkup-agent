"""결과통보서 추출: Claude 구조화 출력 → 결정적 검증 → 위반이 있으면 재추출.

입력은 두 가지다.
- vision: 이미지를 Claude에 바로 넣는다.
- ocr: macOS Vision OCR 텍스트를 넣는다 (기준선).

검증기는 정답을 모른다. 실제 서비스에서도 쓸 수 있는 검사만 한다
(모르는 항목, 중복, 자료형, 단위, 생리적으로 불가능한 값, BMI·혈압 일관성, 요단백 표기).
끝까지 위반이 남은 항목은 값을 비운다. 틀린 숫자를 넘기느니 "확인 불가"가 낫다.
"""

import json
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from checkup_agent.classify import normalize_urine_protein
from checkup_agent.claude_cli import ClaudeCLI, ClaudeCLIError, image_block, text_block
from checkup_agent.ocr import run_ocr
from checkup_agent.schemas import ITEM_SPECS, CheckupReport

InputMode = Literal["vision", "ocr"]

# 측정 가능한 값의 바깥 한계. 이를 벗어나면 잘못 읽은 것으로 본다 (판정 구간과 무관).
HARD_LIMITS: dict[str, tuple[float, float]] = {
    "height": (100, 220),
    "weight": (25, 250),
    "bmi": (10, 70),
    "waist": (40, 200),
    "systolic_bp": (60, 260),
    "diastolic_bp": (30, 160),
    "hemoglobin": (3, 25),
    "fasting_glucose": (30, 700),
    "total_cholesterol": (50, 500),
    "hdl": (5, 200),
    "triglycerides": (10, 3000),
    "ldl": (10, 400),
    "ast": (1, 3000),
    "alt": (1, 3000),
    "ggt": (1, 3000),
    "creatinine": (0.1, 20),
    "egfr": (1, 200),
}
BMI_TOLERANCE = 0.15


class ViolationCode(StrEnum):
    UNKNOWN_ITEM = "unknown_item"
    DUPLICATE_ITEM = "duplicate_item"
    TYPE_MISMATCH = "type_mismatch"
    UNIT_MISMATCH = "unit_mismatch"
    IMPLAUSIBLE_VALUE = "implausible_value"
    BMI_INCONSISTENT = "bmi_inconsistent"
    BP_ORDER = "bp_order"
    URINE_UNPARSEABLE = "urine_unparseable"


class Violation(BaseModel):
    code: ViolationCode
    item_ids: list[str]
    message: str


class Attempt(BaseModel):
    violations: list[Violation]
    input_tokens: int
    output_tokens: int
    cost_usd: float
    wall_s: float
    cached: bool


class ExtractionResult(BaseModel):
    doc_id: str
    mode: InputMode
    model: str
    first: CheckupReport | None  # 첫 시도 출력 (검증 전)
    final: CheckupReport | None  # 검증·재추출 뒤, 남은 위반 항목은 값을 비움
    attempts: list[Attempt]
    verified: bool  # 마지막 시도에 위반이 없었는가
    cleared_items: list[str]  # 위반이 남아 값을 비운 항목
    error: str | None = None
    ocr_s: float = 0.0


def _norm_unit(u: str) -> str:
    u = u.strip().lower().replace(" ", "").replace("²", "2").replace("㎎", "mg")
    return {"u/l": "u/l", "iu/l": "u/l"}.get(u, u)


def verify_report(report: CheckupReport) -> list[Violation]:
    """정답 없이 할 수 있는 결정적 검사."""
    out: list[Violation] = []
    seen: set[str] = set()
    values: dict[str, float] = {}
    for item in report.items:
        k = item.item_id
        if k not in ITEM_SPECS:
            out.append(
                Violation(
                    code=ViolationCode.UNKNOWN_ITEM,
                    item_ids=[k],
                    message=f"'{k}' 는 표준 항목 id가 아님",
                )
            )
            continue
        if k in seen:
            out.append(
                Violation(
                    code=ViolationCode.DUPLICATE_ITEM, item_ids=[k], message=f"'{k}' 가 두 번 나옴"
                )
            )
        seen.add(k)
        if item.value is None:
            continue
        spec = ITEM_SPECS[k]
        categorical = spec.decimals < 0
        if categorical != isinstance(item.value, str):
            kind = "글자" if categorical else "숫자"
            out.append(
                Violation(
                    code=ViolationCode.TYPE_MISMATCH,
                    item_ids=[k],
                    message=f"{spec.name_ko} 값은 {kind}여야 함 (받은 값: {item.value!r})",
                )
            )
            continue
        if categorical:
            if k == "urine_protein":
                try:
                    normalize_urine_protein(str(item.value))
                except ValueError:
                    out.append(
                        Violation(
                            code=ViolationCode.URINE_UNPARSEABLE,
                            item_ids=[k],
                            message=f"요단백 표기를 해석할 수 없음: {item.value!r}",
                        )
                    )
            continue
        x = float(item.value)
        values[k] = x
        if spec.unit and item.unit and _norm_unit(item.unit) != _norm_unit(spec.unit):
            out.append(
                Violation(
                    code=ViolationCode.UNIT_MISMATCH,
                    item_ids=[k],
                    message=f"{spec.name_ko} 단위는 {spec.unit} 이어야 함 (받은 단위: {item.unit})",
                )
            )
        lo, hi = HARD_LIMITS[k]
        if not lo <= x <= hi:
            out.append(
                Violation(
                    code=ViolationCode.IMPLAUSIBLE_VALUE,
                    item_ids=[k],
                    message=f"{spec.name_ko} {x:g} 는 측정 가능한 범위({lo:g}~{hi:g}) 밖. "
                    "소수점·자릿수를 다시 확인",
                )
            )
    if {"height", "weight", "bmi"} <= values.keys():
        calc = values["weight"] / (values["height"] / 100) ** 2
        if abs(calc - values["bmi"]) > BMI_TOLERANCE:
            out.append(
                Violation(
                    code=ViolationCode.BMI_INCONSISTENT,
                    item_ids=["height", "weight", "bmi"],
                    message=f"신장·체중으로 계산한 BMI {calc:.1f} 와 읽은 BMI "
                    f"{values['bmi']:g} 가 다름. 셋 중 잘못 읽은 값이 있음",
                )
            )
    if {"systolic_bp", "diastolic_bp"} <= values.keys() and values["diastolic_bp"] >= values[
        "systolic_bp"
    ]:
        out.append(
            Violation(
                code=ViolationCode.BP_ORDER,
                item_ids=["systolic_bp", "diastolic_bp"],
                message="이완기 혈압이 수축기보다 크거나 같음. 순서나 값을 다시 확인",
            )
        )
    return out


def _item_table() -> str:
    rows = ["item_id | 한글 표기 | 영문 표기 | 단위"]
    for s in ITEM_SPECS.values():
        rows.append(f"{s.item_id} | {s.name_ko} | {s.name_lab} | {s.unit or '-'}")
    return "\n".join(rows)


SYSTEM_PROMPT = f"""너는 건강검진 결과 문서에서 값을 옮겨 적는 추출기다.
해석·판정·계산은 하지 않는다.

규칙
- items 에는 문서에 실제로 찍힌 검사항목만 넣는다. 문서에 없는 항목은 넣지 않는다.
- item_id 는 아래 표준 id 중 하나다. 문서의 표기(한글명, 영문 약어)를 보고 고른다.
- value: 수치 항목은 문서에 찍힌 숫자 그대로, 요단백·흉부방사선은 문서에 적힌 글자 그대로.
- 칸이 가려졌거나 번져서 읽을 수 없으면 value 는 null 이다.
  추측하거나 다른 값으로 계산해 채우지 않는다 (예: BMI가 안 보여도 신장·체중으로 계산하지 않는다).
- unit 은 문서에 적힌 단위 그대로, 없으면 빈 문자열.
- 혈압은 수축기·이완기를 각각 systolic_bp, diastolic_bp 로 나눈다.
- sex 는 M 또는 F, age 는 만 나이 정수, exam_date 는 YYYY-MM-DD. 문서에 없으면 null.
- 참고치·참고범위·H/L 표시는 옮기지 않는다.

표준 항목 id
{_item_table()}
"""

SCHEMA = CheckupReport.model_json_schema()


def _instruction(mode: InputMode, ocr_text: str | None) -> str:
    if mode == "vision":
        return "이 건강검진 결과 문서 이미지에서 값을 추출해라."
    return (
        "아래는 건강검진 결과 문서를 OCR로 읽은 텍스트다. 줄 안의 칸은 ' | ' 로 나뉘어 있고 "
        "OCR 오류가 섞여 있을 수 있다. 확실하지 않은 값은 null 로 둔다.\n\n"
        f"<ocr>\n{ocr_text}\n</ocr>"
    )


def _feedback(previous: CheckupReport, violations: list[Violation], mode: InputMode) -> str:
    lines = "\n".join(f"- [{v.code}] {v.message}" for v in violations)
    where = "이미지를" if mode == "vision" else "OCR 텍스트를"
    return (
        f"\n\n이전 추출 결과:\n{previous.model_dump_json()}\n\n"
        f"자동 검사에서 다음 문제가 나왔다. "
        f"{where} 다시 보고 해당 항목을 고쳐 전체를 다시 출력해라. "
        f"끝까지 확실하지 않으면 그 항목의 value 는 null 로 둔다.\n{lines}"
    )


def clear_violations(
    report: CheckupReport, violations: list[Violation]
) -> tuple[CheckupReport, list[str]]:
    """위반 항목 값을 비우고, 모르는·중복 항목은 뺀다."""
    bad = {k for v in violations for k in v.item_ids}
    items, seen, cleared = [], set(), []
    for item in report.items:
        if item.item_id not in ITEM_SPECS or item.item_id in seen:
            continue
        seen.add(item.item_id)
        if item.item_id in bad and item.value is not None:
            item = item.model_copy(update={"value": None})
            cleared.append(item.item_id)
        items.append(item)
    return report.model_copy(update={"items": items}), sorted(set(cleared))


async def extract(
    cli: ClaudeCLI,
    doc_id: str,
    image: Path,
    mode: InputMode = "vision",
    max_attempts: int = 3,
) -> ExtractionResult:
    """한 문서를 추출한다. 첫 시도와 최종 결과를 모두 남긴다."""
    ocr_text, ocr_s = (None, 0.0)
    if mode == "ocr":
        ocr_text, ocr_s = run_ocr(image)
    base: list[dict] = [image_block(image)] if mode == "vision" else []
    instruction = _instruction(mode, ocr_text)

    attempts: list[Attempt] = []
    first: CheckupReport | None = None
    report: CheckupReport | None = None
    violations: list[Violation] = []
    try:
        for _ in range(max_attempts):
            text = (
                instruction if report is None else instruction + _feedback(report, violations, mode)
            )
            res = await cli.run(SYSTEM_PROMPT, SCHEMA, [*base, text_block(text)])
            report = CheckupReport.model_validate(res.structured)
            first = first or report
            violations = verify_report(report)
            attempts.append(
                Attempt(
                    violations=violations,
                    input_tokens=res.input_tokens,
                    output_tokens=res.output_tokens,
                    cost_usd=res.cost_usd,
                    wall_s=res.wall_s,
                    cached=res.cached,
                )
            )
            if not violations:
                break
    except (ClaudeCLIError, ValueError) as e:
        return ExtractionResult(
            doc_id=doc_id,
            mode=mode,
            model=cli.model,
            first=first,
            final=None,
            attempts=attempts,
            verified=False,
            cleared_items=[],
            error=str(e)[:300],
            ocr_s=ocr_s,
        )
    assert report is not None
    final, cleared = clear_violations(report, violations)
    return ExtractionResult(
        doc_id=doc_id,
        mode=mode,
        model=cli.model,
        first=first,
        final=final,
        attempts=attempts,
        verified=not violations,
        cleared_items=cleared,
        ocr_s=ocr_s,
    )


def dump_results(results: list[ExtractionResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(r.model_dump(mode="json"), ensure_ascii=False) for r in results)
        + "\n",
        encoding="utf-8",
    )

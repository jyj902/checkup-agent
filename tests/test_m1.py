"""M1 추출·채점 테스트. CLI는 가짜로 바꿔 실제 호출을 하지 않는다."""

import json
from pathlib import Path
from typing import Any

import pytest

from checkup_agent.claude_cli import ClaudeCLIError, CLIResult, parse_stream
from checkup_agent.criteria import Grade
from checkup_agent.extract import ViolationCode, clear_violations, extract, verify_report
from checkup_agent.metrics import pipeline_grades, score_fields, score_grades
from checkup_agent.schemas import CheckupReport, LabValue
from checkup_agent.synthetic import make_case


def report(items: dict[str, Any], sex: str | None = "M") -> CheckupReport:
    from checkup_agent.schemas import ITEM_SPECS

    return CheckupReport(
        sex=sex, age=40, exam_date="2026-03-02",
        items=[LabValue(item_id=k, value=v, unit=ITEM_SPECS[k].unit if k in ITEM_SPECS else "")
               for k, v in items.items()],
    )  # fmt: skip


def codes(r: CheckupReport) -> set[str]:
    return {v.code.value for v in verify_report(r)}


def test_verify_clean_report() -> None:
    r = report({"height": 170.0, "weight": 65.0, "bmi": 22.5, "systolic_bp": 118.0,
                "diastolic_bp": 76.0, "urine_protein": "음성(-)"})  # fmt: skip
    assert verify_report(r) == []


@pytest.mark.parametrize(
    ("items", "code"),
    [
        ({"tsh": 2.0}, ViolationCode.UNKNOWN_ITEM),
        ({"bmi": "23.1"}, ViolationCode.TYPE_MISMATCH),
        ({"urine_protein": 1.0}, ViolationCode.TYPE_MISMATCH),
        ({"hemoglobin": 141.0}, ViolationCode.IMPLAUSIBLE_VALUE),  # 14.1 의 소수점 누락
        ({"height": 170.0, "weight": 65.0, "bmi": 23.1}, ViolationCode.BMI_INCONSISTENT),
        ({"systolic_bp": 80.0, "diastolic_bp": 120.0}, ViolationCode.BP_ORDER),
        ({"urine_protein": "모름"}, ViolationCode.URINE_UNPARSEABLE),
    ],
)
def test_verify_violations(items: dict[str, Any], code: ViolationCode) -> None:
    assert code.value in codes(report(items))


def test_verify_unit_and_duplicate() -> None:
    r = CheckupReport(sex="M", age=40, exam_date=None, items=[
        LabValue(item_id="fasting_glucose", value=95.0, unit="mmol/L"),
        LabValue(item_id="fasting_glucose", value=95.0, unit="mg/dL"),
    ])  # fmt: skip
    assert {"unit_mismatch", "duplicate_item"} <= codes(r)


def test_clear_violations_blanks_only_bad_items() -> None:
    r = report({"height": 170.0, "weight": 65.0, "bmi": 23.1, "ast": 30.0, "tsh": 1.0})
    cleaned, cleared = clear_violations(r, verify_report(r))
    vals = cleaned.values()
    assert cleared == ["bmi", "height", "weight"]
    assert vals["ast"] == 30.0 and "tsh" not in vals


def test_score_fields_counts() -> None:
    case, _, _ = make_case("d", "hospital", 3, "dev", 5)
    gold = case.report
    # 정답 그대로 + 가린 칸 하나를 지어냄 + 값 하나를 틀림
    items = []
    wrong_done = False
    for i in gold.items:
        v = i.value
        if i.item_id in case.occluded:
            v = 99.0
        elif not wrong_done and isinstance(v, float) and i.item_id == "fasting_glucose":
            v, wrong_done = v + 10, True
        items.append(LabValue(item_id=i.item_id, value=v, unit=i.unit))
    pred = gold.model_copy(update={"items": items})
    s = score_fields(case, pred)
    assert s.occluded == len(case.occluded) == s.occluded_hallucinated
    assert s.wrong == 1
    assert s.tp == sum(v is not None for v in gold.values().values()) - 1
    assert s.meta_correct == 3
    assert s.rates()["occlusion_hallucination_rate"] == 1.0


def test_score_fields_accepts_urine_variants() -> None:
    case, _, _ = make_case("d", "hospital", 0, "dev", 11)
    lab = {"음성": "-", "약양성": "±", "+1": "1+", "+2": "2+"}
    items = [LabValue(item_id=i.item_id, value=lab.get(str(i.value), i.value), unit=i.unit)
             for i in case.report.items]  # fmt: skip
    s = score_fields(case, case.report.model_copy(update={"items": items}))
    assert s.wrong == 0 and s.missed == 0


def test_pipeline_grades_match_ground_truth_on_perfect_extraction() -> None:
    for seed in range(20):
        case, _, _ = make_case("d", "national", 3, "dev", seed)
        g = score_grades(case, pipeline_grades(case.report))
        assert g.correct == g.total and g.docs == 1 and g.docs_with_wrong == 0


def test_score_grades_counts_documents_with_any_wrong_grade() -> None:
    case, _, _ = make_case("d", "national", 0, "dev", 1)
    grades = pipeline_grades(case.report)
    item = case.judgement.items[0]
    grades[item.item_id] = next(g for g in Grade if g != item.grade)
    total = score_grades(case, grades).add(score_grades(case, pipeline_grades(case.report)))
    assert total.docs == 2 and total.docs_with_wrong == 1 and total.wrong == 1
    assert total.rates()["docs_with_wrong_grade_rate"] == 0.5


def test_pipeline_grades_skip_sex_specific_without_sex() -> None:
    grades = pipeline_grades(report({"hemoglobin": 12.5, "ast": 30.0}, sex=None))
    assert "hemoglobin" not in grades and grades["ast"] is Grade.NORMAL_A


def test_parse_stream() -> None:
    lines = [json.dumps({"type": "system"}),
             json.dumps({"type": "result", "is_error": False, "structured_output": {"a": 1},
                         "usage": {"input_tokens": 3}, "total_cost_usd": 0.01})]  # fmt: skip
    assert parse_stream("\n".join(lines))["structured_output"] == {"a": 1}
    with pytest.raises(ClaudeCLIError):
        parse_stream(json.dumps({"type": "result", "is_error": True, "result": "limit"}))


class FakeCLI:
    """응답을 차례로 돌려주고, 받은 프롬프트를 기록한다."""

    model = "fake"

    def __init__(self, outputs: list[dict[str, Any]]) -> None:
        self.outputs = outputs
        self.prompts: list[list[dict[str, Any]]] = []

    async def run(self, system: str, schema: dict, content: list[dict]) -> CLIResult:
        self.prompts.append(content)
        return CLIResult(structured=self.outputs.pop(0), input_tokens=100, output_tokens=10,
                         cost_usd=0.01, duration_ms=1000, wall_s=1.5)  # fmt: skip


@pytest.fixture
def image(tmp_path: Path) -> Path:
    from PIL import Image

    p = tmp_path / "doc.png"
    Image.new("RGB", (10, 10), "white").save(p)
    return p


async def test_extract_retries_with_feedback_then_passes(image: Path) -> None:
    bad = report({"hemoglobin": 141.0}).model_dump()
    good = report({"hemoglobin": 14.1}).model_dump()
    cli = FakeCLI([bad, good])
    r = await extract(cli, "d1", image, "vision", max_attempts=3)  # type: ignore[arg-type]
    assert len(r.attempts) == 2 and r.verified
    assert r.first and r.first.values()["hemoglobin"] == 141.0
    assert r.final and r.final.values()["hemoglobin"] == 14.1
    feedback = cli.prompts[1][-1]["text"]
    assert "implausible_value" in feedback and "141" in feedback
    assert cli.prompts[1][0]["type"] == "image"


async def test_extract_clears_items_when_attempts_run_out(image: Path) -> None:
    bad = report({"hemoglobin": 141.0, "ast": 30.0}).model_dump()
    cli = FakeCLI([bad, bad])
    r = await extract(cli, "d1", image, "vision", max_attempts=2)  # type: ignore[arg-type]
    assert not r.verified and r.cleared_items == ["hemoglobin"]
    assert r.final and r.final.values() == {"hemoglobin": None, "ast": 30.0}

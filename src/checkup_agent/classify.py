"""별표 4 판정기준을 적용하는 결정적 판정 엔진. LLM을 쓰지 않는다.

에이전트는 이 모듈을 도구(classify_item 등)로 호출해 판정을 받아 쓰고,
평가에서는 이 모듈로 정답 판정을 만든다.
"""

import math

from pydantic import BaseModel

from checkup_agent.criteria import (
    CATEGORICAL_CRITERIA,
    DIABETES_LDL_TARGET,
    GRADE_SEVERITY,
    NUMERIC_CRITERIA,
    Grade,
    Sex,
)


class ItemResult(BaseModel):
    """한 검사항목의 판정 결과."""

    item_id: str
    name: str
    value: float | str
    unit: str
    grade: Grade
    criterion: str  # 적용한 구간 설명, 예: "100 이상 126 미만"
    target_disease: str
    note: str | None = None


class CheckupJudgement(BaseModel):
    """검사항목 전체의 판정과 요약."""

    sex: Sex
    items: list[ItemResult]
    overall: Grade
    suspected_diseases: list[str]
    borderline_diseases: list[str]


_URINE_PROTEIN_ALIASES: dict[str, str] = {
    "음성": "음성",
    "-": "음성",
    "(-)": "음성",
    "negative": "음성",
    "약양성": "약양성",
    "±": "약양성",
    "(±)": "약양성",
    "+-": "약양성",
    "trace": "약양성",
}
# 원문: "사진불량, 미촬영 등은 제외". 띄어쓰기는 무시하고 비교한다.
_CHEST_UNDEFINED = {"사진불량", "미촬영", "판독불가"}
_CHEST_KNOWN = {"정상": "정상", "비활동성폐결핵": "비활동성 폐결핵"}


def normalize_urine_protein(raw: str) -> str:
    """요단백 결과 표기를 음성/약양성/양성으로 맞춘다.

    원문 표기("음성(-)", "약양성(±)", "양성(+1)"), 기호("-", "±", "1+", "+"),
    영문("trace")을 받는다.
    """
    s = raw.strip().lower().replace(" ", "")
    if s in _URINE_PROTEIN_ALIASES:
        return _URINE_PROTEIN_ALIASES[s]
    if s.startswith("약양성"):
        return "약양성"
    if s.startswith("음성"):
        return "음성"
    if s.startswith("양성") or s.startswith("positive"):
        return "양성"
    if s.strip("+0123456789") == "" and "+" in s:
        return "양성"
    raise ValueError(f"요단백 결과를 해석할 수 없습니다: {raw!r}")


def _squash(s: str) -> str:
    return "".join(s.split())


def classify_item(
    item_id: str,
    value: float | str,
    sex: Sex,
    *,
    has_diabetes: bool = False,
) -> ItemResult:
    """검사항목 하나를 판정한다.

    Args:
        item_id: `criteria.NUMERIC_CRITERIA` 또는 `CATEGORICAL_CRITERIA` 의 키.
        value: 수치 항목은 숫자, 범주 항목은 결과 문자열.
        sex: "M" 또는 "F". 성별 기준이 있는 항목(허리둘레, 혈색소, 감마지티피)에 쓴다.
        has_diabetes: 당뇨병 동반 여부. LDL 참고 메모에만 쓴다.

    Raises:
        ValueError: 모르는 항목이거나 값이 잘못된 경우.
    """
    if item_id in NUMERIC_CRITERIA:
        return _classify_numeric(item_id, value, sex, has_diabetes)
    if item_id in CATEGORICAL_CRITERIA:
        return _classify_categorical(item_id, value)
    raise ValueError(f"판정기준이 없는 항목입니다: {item_id}")


def _classify_numeric(item_id: str, value: float | str, sex: Sex, has_diabetes: bool) -> ItemResult:
    crit = NUMERIC_CRITERIA[item_id]
    if isinstance(value, str):
        raise ValueError(f"{crit.name}은 수치 항목입니다: {value!r}")
    x = float(value)
    if math.isnan(x) or x < 0:
        raise ValueError(f"{crit.name} 값이 올바르지 않습니다: {value}")

    grade, criterion = Grade.UNDEFINED, "판정기준 표에 해당 구간 없음"
    for band in crit.bands_for(sex):
        if band.contains(x):
            grade, criterion = band.grade, band.describe()
            break

    note = None
    if grade is Grade.UNDEFINED:
        note = "기준표에 없는 범위라 판정하지 않음. 검진기관 판정을 따를 것"
    elif item_id == "ldl" and has_diabetes and x >= DIABETES_LDL_TARGET:
        note = (
            f"원문 비고: 당뇨병 동반한 경우 저밀도 C < {DIABETES_LDL_TARGET:.0f} "
            "(의사 판단 시 수정 가능)"
        )

    return ItemResult(
        item_id=item_id,
        name=crit.name,
        value=x,
        unit=crit.unit,
        grade=grade,
        criterion=criterion,
        target_disease=crit.target_disease,
        note=note,
    )


def _classify_categorical(item_id: str, value: float | str) -> ItemResult:
    crit = CATEGORICAL_CRITERIA[item_id]
    raw = str(value).strip()
    if item_id == "urine_protein":
        key = normalize_urine_protein(raw)
        grade, note = crit.mapping[key], None
    else:  # chest_xray
        squashed = _squash(raw)
        if squashed in _CHEST_UNDEFINED:
            key, grade, note = raw, Grade.UNDEFINED, "사진불량·미촬영 등은 판정에서 제외"
        elif squashed in _CHEST_KNOWN:
            key = _CHEST_KNOWN[squashed]
            grade, note = crit.mapping[key], None
        else:
            key, grade, note = "기타 소견", Grade.SUSPECT, f"소견: {raw}"
    return ItemResult(
        item_id=item_id,
        name=crit.name,
        value=raw,
        unit="",
        grade=grade,
        criterion=key,
        target_disease=crit.target_disease,
        note=note,
    )


def worst_grade(grades: list[Grade]) -> Grade:
    """판정불가를 뺀 가장 나쁜 판정. 모두 판정불가면 판정불가."""
    judged = [g for g in grades if g is not Grade.UNDEFINED]
    if not judged:
        return Grade.UNDEFINED
    return max(judged, key=lambda g: GRADE_SEVERITY[g])


def classify_blood_pressure(systolic: float | None, diastolic: float | None) -> ItemResult:
    """혈압 판정. 원문은 정상A를 "120 미만 이며 80 미만", 정상B·질환의심을 "또는"으로 정한다.

    수축기·이완기를 각각 판정해 나쁜 쪽을 고르면 이 조건과 같다. 한쪽 값만 있으면 판정하지 않는다.
    """
    if systolic is None or diastolic is None:
        shown = f"{_num(systolic)}/{_num(diastolic)}"
        return ItemResult(
            item_id="blood_pressure",
            name="혈압",
            value=shown,
            unit="mmHg",
            grade=Grade.UNDEFINED,
            criterion="수축기·이완기가 모두 있어야 판정",
            target_disease="고혈압",
            note="수축기 또는 이완기 값이 없음",
        )
    s = classify_item("systolic_bp", systolic, "M")
    d = classify_item("diastolic_bp", diastolic, "M")
    grade = worst_grade([s.grade, d.grade])
    return ItemResult(
        item_id="blood_pressure",
        name="혈압",
        value=f"{_num(systolic)}/{_num(diastolic)}",
        unit="mmHg",
        grade=grade,
        criterion=f"수축기 {s.criterion}, 이완기 {d.criterion}",
        target_disease="고혈압",
    )


def _num(x: float | None) -> str:
    if x is None:
        return "?"
    return str(int(x)) if float(x).is_integer() else str(x)


def classify_checkup(
    measurements: dict[str, float | str],
    sex: Sex,
    *,
    has_diabetes: bool = False,
) -> CheckupJudgement:
    """검사 결과 전체를 판정한다.

    수축기·이완기 혈압은 합쳐서 `blood_pressure` 한 항목으로 판정한다.
    종합 판정은 판정불가를 뺀 가장 나쁜 항목을 따른다. 원문 [별표 4]의 종합판정 구분 중
    "유질환자"(약물 치료 중)는 문서만으로 알 수 없어 다루지 않는다.
    """
    items: list[ItemResult] = []
    bp_done = False
    for item_id, value in measurements.items():
        if item_id in ("systolic_bp", "diastolic_bp"):
            if not bp_done:
                sbp = measurements.get("systolic_bp")
                dbp = measurements.get("diastolic_bp")
                items.append(
                    classify_blood_pressure(
                        None if sbp is None else float(sbp),
                        None if dbp is None else float(dbp),
                    )
                )
                bp_done = True
            continue
        items.append(classify_item(item_id, value, sex, has_diabetes=has_diabetes))

    def diseases(grade: Grade) -> list[str]:
        return sorted({r.target_disease for r in items if r.grade is grade})

    return CheckupJudgement(
        sex=sex,
        items=items,
        overall=worst_grade([r.grade for r in items]),
        suspected_diseases=diseases(Grade.SUSPECT),
        borderline_diseases=diseases(Grade.NORMAL_B),
    )

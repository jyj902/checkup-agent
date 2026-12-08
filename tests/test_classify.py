"""판정 엔진 테스트.

기대값은 criteria.py 가 아니라 고시 원문 표(별표 4의 별첨, 2026-6호)를 보고 직접 적었다.
경계값은 원문 표기 양쪽을 모두 넣는다.
"""

import pytest

from checkup_agent.classify import (
    classify_blood_pressure,
    classify_checkup,
    classify_item,
    normalize_urine_protein,
    worst_grade,
)
from checkup_agent.criteria import Grade

A, B, S, U = Grade.NORMAL_A, Grade.NORMAL_B, Grade.SUSPECT, Grade.UNDEFINED


@pytest.mark.parametrize(
    ("item_id", "value", "sex", "expected"),
    [
        # 혈압: 120 미만 / 120-139 / 140 이상, 80 미만 / 80-89 / 90 이상
        ("systolic_bp", 119, "M", A),
        ("systolic_bp", 120, "M", B),
        ("systolic_bp", 139, "M", B),
        ("systolic_bp", 140, "M", S),
        ("diastolic_bp", 79, "F", A),
        ("diastolic_bp", 80, "F", B),
        ("diastolic_bp", 89, "F", B),
        ("diastolic_bp", 90, "F", S),
        # BMI: 18.5-24.9 / 25-29.9, 18.5 미만 / 30 이상
        ("bmi", 18.4, "M", B),
        ("bmi", 18.5, "M", A),
        ("bmi", 24.9, "M", A),
        ("bmi", 24.95, "M", A),
        ("bmi", 25.0, "M", B),
        ("bmi", 29.9, "M", B),
        ("bmi", 30.0, "M", S),
        # 허리둘레: 남 90 미만 / 90 이상, 여 85 미만 / 85 이상 (정상B 없음)
        ("waist", 89.9, "M", A),
        ("waist", 90, "M", S),
        ("waist", 84.9, "F", A),
        ("waist", 85, "F", S),
        ("waist", 88, "F", S),
        # 혈색소: 남 13.0-16.5 / 12.0-12.9 / 12.0 미만, 여 12.0-15.5 / 10.0-11.9 / 10.0 미만
        ("hemoglobin", 16.5, "M", A),
        ("hemoglobin", 13.0, "M", A),
        ("hemoglobin", 12.9, "M", B),
        ("hemoglobin", 12.0, "M", B),
        ("hemoglobin", 11.9, "M", S),
        ("hemoglobin", 15.5, "F", A),
        ("hemoglobin", 12.0, "F", A),
        ("hemoglobin", 11.9, "F", B),
        ("hemoglobin", 10.0, "F", B),
        ("hemoglobin", 9.9, "F", S),
        # 공복혈당: 100 미만 / 100-125 / 126 이상
        ("fasting_glucose", 99, "M", A),
        ("fasting_glucose", 100, "M", B),
        ("fasting_glucose", 125, "M", B),
        ("fasting_glucose", 126, "M", S),
        # 총콜레스테롤: 200 미만 / 200-239 / 240 이상
        ("total_cholesterol", 199, "F", A),
        ("total_cholesterol", 200, "F", B),
        ("total_cholesterol", 239, "F", B),
        ("total_cholesterol", 240, "F", S),
        # HDL: 60 이상 / 40-59 / 40 미만
        ("hdl", 60, "M", A),
        ("hdl", 59, "M", B),
        ("hdl", 40, "M", B),
        ("hdl", 39, "M", S),
        # 중성지방: 150 미만 / 150-199 / 200 이상
        ("triglycerides", 149, "M", A),
        ("triglycerides", 150, "M", B),
        ("triglycerides", 199, "M", B),
        ("triglycerides", 200, "M", S),
        # LDL: 130 미만 / 130-159 / 160 이상
        ("ldl", 129, "F", A),
        ("ldl", 130, "F", B),
        ("ldl", 159, "F", B),
        ("ldl", 160, "F", S),
        # AST: 40 이하 / 41-50 / 51 이상
        ("ast", 40, "M", A),
        ("ast", 41, "M", B),
        ("ast", 50, "M", B),
        ("ast", 51, "M", S),
        # ALT: 35 이하 / 36-45 / 46 이상
        ("alt", 35, "M", A),
        ("alt", 36, "M", B),
        ("alt", 45, "M", B),
        ("alt", 46, "M", S),
        # 감마지티피: 남 11-63 / 64-77 / 78 이상, 여 8-35 / 36-45 / 46 이상
        ("ggt", 11, "M", A),
        ("ggt", 63, "M", A),
        ("ggt", 64, "M", B),
        ("ggt", 77, "M", B),
        ("ggt", 78, "M", S),
        ("ggt", 8, "F", A),
        ("ggt", 35, "F", A),
        ("ggt", 36, "F", B),
        ("ggt", 45, "F", B),
        ("ggt", 46, "F", S),
        # 혈청크레아티닌: 1.5 이하 / 1.5 초과
        ("creatinine", 1.5, "M", A),
        ("creatinine", 1.51, "M", S),
        # e-GFR: 60 이상 / 60 미만
        ("egfr", 60, "F", A),
        ("egfr", 59.9, "F", S),
    ],
)
def test_numeric_boundaries(item_id: str, value: float, sex: str, expected: Grade) -> None:
    assert classify_item(item_id, value, sex).grade is expected  # type: ignore[arg-type]


def test_integer_gap_is_borderline() -> None:
    """원문이 정수로만 적힌 '40 이하 / 41-50' 사이의 40.5 는 정상B로 본다."""
    assert classify_item("ast", 40.5, "M").grade is B
    assert classify_item("alt", 35.5, "F").grade is B


@pytest.mark.parametrize(
    ("item_id", "value", "sex"),
    [("hemoglobin", 16.6, "M"), ("hemoglobin", 15.6, "F"), ("ggt", 10, "M"), ("ggt", 7, "F")],
)
def test_values_outside_table_are_undefined(item_id: str, value: float, sex: str) -> None:
    """표에 없는 구간은 지어내지 않고 판정불가."""
    result = classify_item(item_id, value, sex)  # type: ignore[arg-type]
    assert result.grade is U
    assert result.note is not None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("음성", "음성"),
        ("-", "음성"),
        ("(-)", "음성"),
        ("±", "약양성"),
        ("약양성", "약양성"),
        ("+1", "양성"),
        ("2+", "양성"),
        ("양성(+3)", "양성"),
        ("양성", "양성"),
        # 원문 표기 그대로
        ("음성(-)", "음성"),
        ("약양성(±)", "약양성"),
        ("양성(+1)", "양성"),
        ("+", "양성"),
        ("trace", "약양성"),
    ],
)
def test_normalize_urine_protein(raw: str, expected: str) -> None:
    assert normalize_urine_protein(raw) == expected


def test_urine_protein_grades() -> None:
    assert classify_item("urine_protein", "음성", "M").grade is A
    assert classify_item("urine_protein", "±", "M").grade is B
    assert classify_item("urine_protein", "+1", "M").grade is S


def test_chest_xray() -> None:
    assert classify_item("chest_xray", "정상", "M").grade is A
    assert classify_item("chest_xray", "비활동성 폐결핵", "M").grade is B
    assert classify_item("chest_xray", "사진불량", "M").grade is U
    # 띄어쓰기가 달라도 같은 소견
    assert classify_item("chest_xray", "비활동성폐결핵", "M").grade is B
    assert classify_item("chest_xray", "사진 불량", "M").grade is U
    assert classify_item("chest_xray", "미촬영", "M").grade is U
    other = classify_item("chest_xray", "폐렴 의심", "M")
    assert other.grade is S
    assert other.note == "소견: 폐렴 의심"


def test_ldl_diabetes_note_does_not_change_grade() -> None:
    r = classify_item("ldl", 120, "M", has_diabetes=True)
    assert r.grade is A
    assert r.note is not None and "100" in r.note
    assert classify_item("ldl", 120, "M").note is None


@pytest.mark.parametrize(
    ("item_id", "value"),
    [("unknown", 1), ("ldl", -1), ("ldl", float("nan")), ("ldl", "높음"), ("urine_protein", "?")],
)
def test_invalid_input_raises(item_id: str, value: float | str) -> None:
    with pytest.raises(ValueError):
        classify_item(item_id, value, "M")


def test_worst_grade_ignores_undefined() -> None:
    assert worst_grade([A, B, U]) is B
    assert worst_grade([A, S, B]) is S
    assert worst_grade([U]) is U


def test_classify_checkup_summary() -> None:
    """혈압은 수축기 정상A, 이완기 정상B → 혈압 한 항목으로 합쳐 정상B."""
    j = classify_checkup(
        {
            "systolic_bp": 118,
            "diastolic_bp": 84,
            "fasting_glucose": 131,
            "ldl": 142,
            "hemoglobin": 17.0,
            "urine_protein": "음성",
        },
        "M",
    )
    grades = {r.item_id: r.grade for r in j.items}
    assert grades == {
        "blood_pressure": B,
        "fasting_glucose": S,
        "ldl": B,
        "hemoglobin": U,
        "urine_protein": A,
    }
    assert j.overall is S
    assert j.suspected_diseases == ["당뇨병"]
    assert j.borderline_diseases == ["고혈압", "이상지질혈증"]


@pytest.mark.parametrize(
    ("sbp", "dbp", "expected"),
    [
        (119, 79, A),  # "120 미만 이며 80 미만"
        (119, 80, B),  # 이완기만 경계여도 정상B ("또는")
        (120, 60, B),
        (139, 89, B),
        (140, 70, S),  # 수축기만 높아도 질환의심
        (110, 90, S),
    ],
)
def test_blood_pressure_combined(sbp: float, dbp: float, expected: Grade) -> None:
    assert classify_blood_pressure(sbp, dbp).grade is expected


def test_blood_pressure_needs_both_values() -> None:
    r = classify_blood_pressure(118, None)
    assert r.grade is U
    j = classify_checkup({"systolic_bp": 150}, "M")
    assert [i.item_id for i in j.items] == ["blood_pressure"]
    assert j.items[0].grade is U

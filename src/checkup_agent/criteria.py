"""일반건강검진 검사항목별 판정기준.

출처: 건강검진 실시기준 [별표 4의 별첨] 검사항목별 판정기준
      (보건복지부 고시 제2026-6호, 2026.1.7. 일부개정)
      https://www.law.go.kr/LSW/flDownload.do?flSeq=160753137  (고시 전문 PDF 39쪽)

고시는 저작권법 제7조에 따라 보호 대상이 아니므로 기준값을 그대로 옮겼다.

범위: 20~64세 일반건강검진의 기본 검사항목만 옮겼다.
같은 별첨의 골밀도, 노인신체기능, 우울증(PHQ-9), 조기정신증, 인지기능, 청력, 폐기능, 구강 판정은
이 프로젝트 문서에 나오지 않아 다루지 않는다.

해석 규칙 (원문 표는 정수·소수 한 자리로만 적혀 있어 경계 사이에 빈틈이 생긴다)
- 연속값은 구간이 빈틈 없이 이어지도록 반열린 구간으로 옮겼다.
  예: BMI "18.5-24.9 / 25-29.9 / 30 이상" → [18.5, 25) / [25, 30) / [30, ∞)
- "40 이하 / 41-50 / 51 이상" 처럼 정수로 적힌 항목은 40 초과 51 미만을 경계(정상B)로 본다.
- 표에 해당 구간이 없는 값(예: 남성 혈색소 16.5 초과, 감마지티피 하한 미만)은
  지어내지 않고 판정불가로 둔다.
"""

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

Sex = Literal["M", "F"]

CRITERIA_VERSION = "보건복지부 고시 제2026-6호 (2026.1.7.) 별표 4의 별첨"
CRITERIA_URL = "https://www.law.go.kr/LSW/flDownload.do?flSeq=160753137"

INF = math.inf


class Grade(StrEnum):
    """항목별 판정."""

    NORMAL_A = "정상A"
    NORMAL_B = "정상B"
    SUSPECT = "질환의심"
    UNDEFINED = "판정불가"


# 나쁜 순서. 종합 판정은 가장 나쁜 항목을 따른다.
GRADE_SEVERITY: dict[Grade, int] = {
    Grade.NORMAL_A: 0,
    Grade.NORMAL_B: 1,
    Grade.SUSPECT: 2,
    Grade.UNDEFINED: -1,
}


@dataclass(frozen=True)
class Band:
    """한 판정 구간. low 이상(또는 초과) high 미만(또는 이하)."""

    grade: Grade
    low: float
    high: float
    low_inclusive: bool = True
    high_inclusive: bool = False

    def contains(self, value: float) -> bool:
        above = value >= self.low if self.low_inclusive else value > self.low
        below = value <= self.high if self.high_inclusive else value < self.high
        return above and below

    def describe(self) -> str:
        """사람이 읽는 구간 표기 (예: '100 이상 126 미만')."""
        parts: list[str] = []
        if self.low > 0:
            parts.append(f"{_fmt(self.low)} {'이상' if self.low_inclusive else '초과'}")
        if self.high != INF:
            parts.append(f"{_fmt(self.high)} {'이하' if self.high_inclusive else '미만'}")
        return " ".join(parts) if parts else "전체"


def _fmt(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else str(x)


@dataclass(frozen=True)
class NumericCriterion:
    """수치 항목의 판정기준."""

    item_id: str
    name: str
    unit: str
    target_disease: str
    bands: tuple[Band, ...] | None = None
    bands_by_sex: dict[Sex, tuple[Band, ...]] | None = None

    def bands_for(self, sex: Sex) -> tuple[Band, ...]:
        if self.bands_by_sex is not None:
            return self.bands_by_sex[sex]
        assert self.bands is not None
        return self.bands


@dataclass(frozen=True)
class CategoricalCriterion:
    """범주 항목(요단백, 흉부방사선)의 판정기준. 키는 정규화된 결과 문자열."""

    item_id: str
    name: str
    target_disease: str
    mapping: dict[str, Grade]


A, B, S = Grade.NORMAL_A, Grade.NORMAL_B, Grade.SUSPECT

NUMERIC_CRITERIA: dict[str, NumericCriterion] = {
    c.item_id: c
    for c in [
        NumericCriterion(
            "systolic_bp",
            "수축기 혈압",
            "mmHg",
            "고혈압",
            bands=(Band(A, 0, 120), Band(B, 120, 140), Band(S, 140, INF)),
        ),
        NumericCriterion(
            "diastolic_bp",
            "이완기 혈압",
            "mmHg",
            "고혈압",
            bands=(Band(A, 0, 80), Band(B, 80, 90), Band(S, 90, INF)),
        ),
        NumericCriterion(
            "bmi",
            "체질량지수",
            "kg/m2",
            "비만",
            bands=(Band(B, 0, 18.5), Band(A, 18.5, 25), Band(B, 25, 30), Band(S, 30, INF)),
        ),
        NumericCriterion(
            "waist",
            "허리둘레",
            "cm",
            "비만",
            bands_by_sex={
                "M": (Band(A, 0, 90), Band(S, 90, INF)),
                "F": (Band(A, 0, 85), Band(S, 85, INF)),
            },
        ),
        NumericCriterion(
            "hemoglobin",
            "혈색소",
            "g/dL",
            "빈혈",
            bands_by_sex={
                "M": (Band(S, 0, 12.0), Band(B, 12.0, 13.0), Band(A, 13.0, 16.5, True, True)),
                "F": (Band(S, 0, 10.0), Band(B, 10.0, 12.0), Band(A, 12.0, 15.5, True, True)),
            },
        ),
        NumericCriterion(
            "fasting_glucose",
            "공복혈당",
            "mg/dL",
            "당뇨병",
            bands=(Band(A, 0, 100), Band(B, 100, 126), Band(S, 126, INF)),
        ),
        NumericCriterion(
            "total_cholesterol",
            "총콜레스테롤",
            "mg/dL",
            "이상지질혈증",
            bands=(Band(A, 0, 200), Band(B, 200, 240), Band(S, 240, INF)),
        ),
        NumericCriterion(
            "hdl",
            "HDL 콜레스테롤",
            "mg/dL",
            "이상지질혈증",
            bands=(Band(S, 0, 40), Band(B, 40, 60), Band(A, 60, INF)),
        ),
        NumericCriterion(
            "triglycerides",
            "중성지방",
            "mg/dL",
            "이상지질혈증",
            bands=(Band(A, 0, 150), Band(B, 150, 200), Band(S, 200, INF)),
        ),
        NumericCriterion(
            "ldl",
            "LDL 콜레스테롤",
            "mg/dL",
            "이상지질혈증",
            bands=(Band(A, 0, 130), Band(B, 130, 160), Band(S, 160, INF)),
        ),
        NumericCriterion(
            "ast",
            "AST(SGOT)",
            "U/L",
            "간장질환",
            bands=(Band(A, 0, 40, True, True), Band(B, 40, 51, False), Band(S, 51, INF)),
        ),
        NumericCriterion(
            "alt",
            "ALT(SGPT)",
            "U/L",
            "간장질환",
            bands=(Band(A, 0, 35, True, True), Band(B, 35, 46, False), Band(S, 46, INF)),
        ),
        NumericCriterion(
            "ggt",
            "감마지티피(γ-GTP)",
            "U/L",
            "간장질환",
            bands_by_sex={
                "M": (Band(A, 11, 63, True, True), Band(B, 63, 78, False), Band(S, 78, INF)),
                "F": (Band(A, 8, 35, True, True), Band(B, 35, 46, False), Band(S, 46, INF)),
            },
        ),
        NumericCriterion(
            "creatinine",
            "혈청크레아티닌",
            "mg/dL",
            "신장질환",
            bands=(Band(A, 0, 1.5, True, True), Band(S, 1.5, INF, False)),
        ),
        NumericCriterion(
            "egfr",
            "신사구체여과율(e-GFR)",
            "mL/min/1.73m2",
            "신장질환",
            bands=(Band(S, 0, 60), Band(A, 60, INF)),
        ),
    ]
}

CATEGORICAL_CRITERIA: dict[str, CategoricalCriterion] = {
    "urine_protein": CategoricalCriterion(
        "urine_protein",
        "요단백",
        "신장질환",
        mapping={"음성": A, "약양성": B, "양성": S},
    ),
    "chest_xray": CategoricalCriterion(
        "chest_xray",
        "흉부방사선촬영",
        "폐결핵 및 기타 흉부질환",
        # 사진불량·미촬영은 판정에서 제외(판정불가). 그 밖의 소견은 질환의심.
        mapping={"정상": A, "비활동성 폐결핵": B, "기타 소견": S},
    ),
}

# 이상지질혈증 비고: 당뇨병을 동반한 경우 LDL < 100 (의사 판단 시 수정 가능).
# 판정 구간을 바꾸는 규칙이 아니라 참고 표시라서, 판정은 그대로 두고 메모만 단다.
DIABETES_LDL_TARGET = 100.0

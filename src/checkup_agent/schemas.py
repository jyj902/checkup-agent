"""검사항목 목록과 문서·정답 스키마.

`CheckupReport` 는 추출기(LLM)의 출력 형식이자 합성 문서의 정답 형식이다.
둘이 같아야 필드 단위로 바로 비교된다.
"""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from checkup_agent.classify import CheckupJudgement
from checkup_agent.criteria import Sex

Layout = Literal["national", "hospital", "minimal"]
# 0 원본, 1 스캔, 2 휴대폰 촬영, 3 촬영+가림, 4 고난도(별도 스트레스 세트, render.py 참고)
NoiseLevel = Literal[0, 1, 2, 3, 4]
Split = Literal["dev", "test"]


@dataclass(frozen=True)
class ItemSpec:
    """문서에 찍히는 검사항목. judged=False 면 판정기준이 없는 항목(키, 몸무게)."""

    item_id: str
    name_ko: str  # 공단 통보서형·목록형 표기
    name_lab: str  # 병원 결과지형 표기
    unit: str
    decimals: int  # 문서에 찍는 소수 자릿수 (범주 항목은 -1)
    judged: bool = True


ITEM_SPECS: dict[str, ItemSpec] = {
    s.item_id: s
    for s in [
        ItemSpec("height", "신장", "Height", "cm", 1, judged=False),
        ItemSpec("weight", "체중", "Weight", "kg", 1, judged=False),
        ItemSpec("bmi", "체질량지수", "BMI", "kg/m2", 1),
        ItemSpec("waist", "허리둘레", "Waist", "cm", 1),
        ItemSpec("systolic_bp", "혈압(수축기)", "SBP", "mmHg", 0),
        ItemSpec("diastolic_bp", "혈압(이완기)", "DBP", "mmHg", 0),
        ItemSpec("hemoglobin", "혈색소", "Hb", "g/dL", 1),
        ItemSpec("fasting_glucose", "공복혈당", "Glucose(FBS)", "mg/dL", 0),
        ItemSpec("total_cholesterol", "총콜레스테롤", "T-Chol", "mg/dL", 0),
        ItemSpec("hdl", "고밀도(HDL) 콜레스테롤", "HDL-C", "mg/dL", 0),
        ItemSpec("triglycerides", "중성지방", "TG", "mg/dL", 0),
        ItemSpec("ldl", "저밀도(LDL) 콜레스테롤", "LDL-C", "mg/dL", 0),
        ItemSpec("ast", "AST(SGOT)", "AST", "U/L", 0),
        ItemSpec("alt", "ALT(SGPT)", "ALT", "U/L", 0),
        ItemSpec("ggt", "감마지티피(γ-GTP)", "γ-GT", "U/L", 0),
        ItemSpec("creatinine", "혈청크레아티닌", "Cr", "mg/dL", 1),
        ItemSpec("egfr", "신사구체여과율(e-GFR)", "eGFR", "mL/min/1.73m2", 0),
        ItemSpec("urine_protein", "요단백", "U-Protein", "", -1),
        ItemSpec("chest_xray", "흉부방사선", "Chest PA", "", -1),
    ]
}

LIPID_ITEMS = ("total_cholesterol", "hdl", "triglycerides", "ldl")


class LabValue(BaseModel):
    """문서에서 읽은 검사항목 하나."""

    item_id: str = Field(description="표준 항목 id. 아래 목록 중 하나")
    value: float | str | None = Field(
        description="수치 항목은 숫자, 요단백·흉부방사선은 문서에 적힌 문자열. 안 보이면 null"
    )
    unit: str = Field(description="문서에 적힌 단위. 없으면 빈 문자열")


class CheckupReport(BaseModel):
    """결과통보서 한 장에서 뽑은 내용."""

    sex: Sex | None = Field(description="M 또는 F. 문서에 없으면 null")
    age: int | None = Field(description="만 나이. 문서에 없으면 null")
    exam_date: str | None = Field(description="검진일 YYYY-MM-DD. 문서에 없으면 null")
    items: list[LabValue]

    def values(self) -> dict[str, float | str | None]:
        return {i.item_id: i.value for i in self.items}


class SyntheticCase(BaseModel):
    """합성 문서 한 장의 정답과 생성 조건."""

    doc_id: str
    layout: Layout
    noise: NoiseLevel
    split: Split
    seed: int
    report: CheckupReport  # 정답. 가려진 항목은 value=None
    occluded: list[str]  # 가림 노이즈로 값이 안 보이는 item_id
    judgement: CheckupJudgement  # 가려지지 않은 판정 항목의 정답 판정

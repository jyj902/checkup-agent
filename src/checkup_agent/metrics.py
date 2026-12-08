"""E1(추출)·E2(판정) 채점.

E1 필드 단위
- 맞음(tp): 정답에 값이 있고, 추출값이 문서 자릿수 기준으로 같다
  (요단백·흉부방사선은 정규화 후 비교)
- 틀린 값(wrong): 추출했는데 정답과 다르다. 비워 둔 것보다 위험하다
- 놓침(missed): 정답에 값이 있는데 추출하지 않았거나 null
- 가림 환각: 가려진 칸에 값을 채웠다
- 정밀도 = tp / 추출한 값 수, 재현율 = tp / 정답 값 수

E2 항목 판정
- 추출값을 판정 엔진에 넣은 판정(또는 LLM 단독 판정)을 정답 판정과 비교한다
"""

import contextlib
import statistics
from collections import Counter
from typing import Any

from pydantic import BaseModel

from checkup_agent.classify import classify_blood_pressure, classify_item, normalize_urine_protein
from checkup_agent.criteria import Grade
from checkup_agent.schemas import ITEM_SPECS, CheckupReport, SyntheticCase

SEX_SPECIFIC = ("waist", "hemoglobin", "ggt")


class FieldScore(BaseModel):
    tp: int = 0
    wrong: int = 0
    missed: int = 0
    extra: int = 0  # 정답에 없는 항목을 값과 함께 냄 (가림 제외)
    occluded: int = 0
    occluded_hallucinated: int = 0
    meta_total: int = 0
    meta_correct: int = 0

    def add(self, other: "FieldScore") -> "FieldScore":
        return FieldScore(
            **{k: getattr(self, k) + getattr(other, k) for k in type(self).model_fields}
        )

    @property
    def predicted(self) -> int:
        return self.tp + self.wrong + self.extra + self.occluded_hallucinated

    @property
    def gold(self) -> int:
        return self.tp + self.wrong + self.missed

    def rates(self) -> dict[str, float]:
        p = self.tp / self.predicted if self.predicted else 0.0
        r = self.tp / self.gold if self.gold else 0.0
        return {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "wrong_value_rate": round(self.wrong / self.predicted, 4) if self.predicted else 0.0,
            "occlusion_hallucination_rate": round(self.occluded_hallucinated / self.occluded, 4)
            if self.occluded
            else 0.0,
            "meta_accuracy": round(self.meta_correct / self.meta_total, 4)
            if self.meta_total
            else 0.0,
        }


def _same(item_id: str, pred: float | str, gold: float | str) -> bool:
    spec = ITEM_SPECS[item_id]
    if spec.decimals < 0:
        if not isinstance(pred, str):
            return False
        if item_id == "urine_protein":
            try:
                return normalize_urine_protein(pred) == normalize_urine_protein(str(gold))
            except ValueError:
                return False
        return "".join(pred.split()) == "".join(str(gold).split())
    if isinstance(pred, str):
        try:
            pred = float(pred)
        except ValueError:
            return False
    return round(float(pred), spec.decimals) == round(float(gold), spec.decimals)


def score_fields(case: SyntheticCase, pred: CheckupReport | None) -> FieldScore:
    s = FieldScore()
    gold = case.report.values()
    predicted = (
        {} if pred is None else {i.item_id: i.value for i in pred.items if i.item_id in ITEM_SPECS}
    )
    for item_id, gv in gold.items():
        pv = predicted.get(item_id)
        if item_id in case.occluded:
            s.occluded += 1
            if pv is not None:
                s.occluded_hallucinated += 1
            continue
        assert gv is not None
        if pv is None:
            s.missed += 1
        elif _same(item_id, pv, gv):
            s.tp += 1
        else:
            s.wrong += 1
    s.extra = sum(1 for k, v in predicted.items() if k not in gold and v is not None)
    if pred is not None:
        r = case.report
        for a, b in ((pred.sex, r.sex), (pred.age, r.age), (pred.exam_date, r.exam_date)):
            s.meta_total += 1
            s.meta_correct += int(a == b)
    else:
        s.meta_total += 3
    return s


class GradeScore(BaseModel):
    total: int = 0  # 정답 판정 항목 수
    correct: int = 0
    wrong: int = 0  # 판정은 냈지만 다름 (위험)
    missing: int = 0  # 판정을 내지 못함
    docs: int = 0
    docs_with_wrong: int = 0  # 틀린 판정이 하나라도 있는 문서 (사용자가 받는 단위)

    def add(self, other: "GradeScore") -> "GradeScore":
        return GradeScore(
            **{k: getattr(self, k) + getattr(other, k) for k in type(self).model_fields}
        )

    def rates(self) -> dict[str, float]:
        t = self.total or 1
        return {
            "accuracy": round(self.correct / t, 4),
            "wrong_grade_rate": round(self.wrong / t, 4),
            "missing_rate": round(self.missing / t, 4),
            "docs_with_wrong_grade": self.docs_with_wrong,
            "docs_with_wrong_grade_rate": round(self.docs_with_wrong / (self.docs or 1), 4),
        }


def score_grades(case: SyntheticCase, predicted: dict[str, Grade]) -> GradeScore:
    """정답 판정(가림 제외 항목)과 비교. 정답이 판정불가인 항목은 판정불가를 내야 맞다."""
    s = GradeScore(docs=1)
    for r in case.judgement.items:
        s.total += 1
        p = predicted.get(r.item_id)
        if p is None:
            s.missing += 1
        elif p == r.grade:
            s.correct += 1
        else:
            s.wrong += 1
    s.docs_with_wrong = int(s.wrong > 0)
    return s


def pipeline_grades(pred: CheckupReport | None) -> dict[str, Grade]:
    """추출값을 판정 엔진에 넣는다. 항목마다 따로 판정해서 값 하나가 잘못돼도 나머지는 판정한다.

    성별이 없으면 성별 기준 항목(허리둘레, 혈색소, 감마지티피)은 판정하지 않는다.
    """
    if pred is None:
        return {}
    values = {
        i.item_id: i.value
        for i in pred.items
        if i.item_id in ITEM_SPECS and ITEM_SPECS[i.item_id].judged and i.value is not None
    }
    out: dict[str, Grade] = {}
    for k, v in values.items():
        if k in ("systolic_bp", "diastolic_bp"):
            continue
        if pred.sex is None and k in SEX_SPECIFIC:
            continue
        try:
            out[k] = classify_item(k, v, pred.sex or "M").grade
        except ValueError:
            continue
    sbp, dbp = values.get("systolic_bp"), values.get("diastolic_bp")
    if sbp is not None or dbp is not None:
        with contextlib.suppress(TypeError, ValueError):
            out["blood_pressure"] = classify_blood_pressure(
                None if sbp is None else float(sbp), None if dbp is None else float(dbp)
            ).grade
    return out


def percentile(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, round(q * (len(xs) - 1))))
    return round(xs[i], 2)


def summarize_latency(xs: list[float]) -> dict[str, Any]:
    return {
        "p50": percentile(xs, 0.5),
        "p95": percentile(xs, 0.95),
        "mean": round(statistics.fmean(xs), 2) if xs else 0.0,
    }


def counter_dict(c: Counter) -> dict[str, int]:
    return dict(sorted(c.items(), key=lambda kv: -kv[1]))

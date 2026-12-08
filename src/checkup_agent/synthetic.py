"""합성 검진 결과 생성기 (값과 정답만. 렌더링은 render.py).

- 항목마다 목표 판정(정상A/정상B/질환의심, 드물게 기준표 밖)을 먼저 뽑고 그 구간 안에서 값을 뽑는다.
  판정이 고르게 섞여야 평가가 정상 위주로 쏠리지 않는다.
- 정답 판정은 뽑은 값을 classify 로 다시 판정해서 만든다.
  목표 판정은 샘플링에만 쓰고 정답으로 쓰지 않는다.
- 생리적으로 말이 되게 몇 가지를 맞춘다: BMI = 체중/신장², 총콜레스테롤 ≈ LDL + HDL + TG/5,
  eGFR 은 크레아티닌·나이·성별로 CKD-EPI(2009) 식 계산, 이완기 < 수축기 − 20.
"""

import random
from datetime import date, timedelta

from checkup_agent.classify import classify_checkup
from checkup_agent.criteria import NUMERIC_CRITERIA, Band, Grade, Sex
from checkup_agent.schemas import (
    ITEM_SPECS,
    CheckupReport,
    LabValue,
    Layout,
    NoiseLevel,
    Split,
    SyntheticCase,
)

# 항목별로 실제로 나올 법한 값의 범위. 판정 구간과 겹치는 부분에서만 뽑는다.
PLAUSIBLE: dict[str, tuple[float, float]] = {
    "systolic_bp": (92, 178),
    "diastolic_bp": (58, 112),
    "bmi": (16.5, 36.0),
    "hemoglobin": (8.5, 17.8),
    "fasting_glucose": (72, 210),
    "hdl": (28, 95),
    "triglycerides": (45, 420),
    "ldl": (55, 215),
    "ast": (12, 95),
    "alt": (8, 120),
    "ggt": (6, 160),
}

# 사람마다 건강 상태를 먼저 정하고, 상태에 따라 항목별 목표 판정 비율을 다르게 준다.
# 항목마다 같은 비율을 쓰면 15개 중 하나는 거의 늘 질환의심이 되어 종합 판정이 한쪽으로 쏠린다.
Weights = dict[Grade, float]
PROFILES: dict[str, tuple[float, Weights]] = {
    "healthy": (0.35, {Grade.NORMAL_A: 0.78, Grade.NORMAL_B: 0.21, Grade.SUSPECT: 0.01}),
    "moderate": (0.40, {Grade.NORMAL_A: 0.60, Grade.NORMAL_B: 0.35, Grade.SUSPECT: 0.05}),
    "at_risk": (0.25, {Grade.NORMAL_A: 0.35, Grade.NORMAL_B: 0.35, Grade.SUSPECT: 0.30}),
}
UNDEFINED_RATE = 0.04  # 기준표 밖 값(혈색소 상한 초과 등)을 섞는 비율
LIPID_RATE = 0.7  # 이상지질혈증 검사는 대상 연령에만 해서 빠지는 문서가 있다

_SURNAMES = "김이박최정강조윤장임한오서신권황안송류홍"
_GIVEN = "민서지현준우도하예은수영재윤아진성혜원태"
_OTHER_XRAY = ["폐렴 의심", "심비대", "폐결절 의심", "늑막비후"]


def _sample_in(rng: random.Random, band: Band, lo: float, hi: float) -> float | None:
    a, b = max(band.low, lo), min(band.high, hi)
    if a >= b:
        return None
    return rng.uniform(a, b)


def _sample_numeric(rng: random.Random, item_id: str, sex: Sex, weights: Weights) -> float:
    """목표 판정을 고른 뒤 그 구간에서 값을 뽑는다."""
    crit = NUMERIC_CRITERIA[item_id]
    lo, hi = PLAUSIBLE[item_id]
    bands = crit.bands_for(sex)
    gaps = _gaps(bands, lo, hi)
    if gaps and rng.random() < UNDEFINED_RATE:
        a, b = rng.choice(gaps)
        return rng.uniform(a, b)
    target = rng.choices(list(weights), weights=list(weights.values()))[0]
    # 정상B 구간이 없는 항목(크레아티닌 등)에서 정상B가 뽑히면 정상A로 대신한다
    candidates = [band for band in bands if band.grade is target] or [
        band for band in bands if band.grade is Grade.NORMAL_A
    ]
    for band in rng.sample(candidates, len(candidates)):
        x = _sample_in(rng, band, lo, hi)
        if x is not None:
            return x
    return rng.uniform(lo, hi)


def _gaps(bands: tuple[Band, ...], lo: float, hi: float) -> list[tuple[float, float]]:
    """판정 구간이 덮지 않는 [lo, hi] 안의 빈 구간."""
    spans = sorted((b.low, b.high) for b in bands)
    gaps, cur = [], lo
    for a, b in spans:
        if a > cur:
            gaps.append((cur, min(a, hi)))
        cur = max(cur, b)
    if cur < hi:
        gaps.append((cur, hi))
    return [(a, b) for a, b in gaps if b - a > 0.2]


def ckd_epi_2009(creatinine: float, age: int, sex: Sex) -> float:
    """CKD-EPI 2009 (인종 계수 없음). mL/min/1.73m²."""
    k, a = (0.7, -0.329) if sex == "F" else (0.9, -0.411)
    r = creatinine / k
    egfr = 141 * min(r, 1) ** a * max(r, 1) ** -1.209 * 0.993**age
    return egfr * 1.018 if sex == "F" else egfr


def _round(x: float, decimals: int) -> float:
    return round(x, decimals) if decimals > 0 else float(round(x))


def sample_values(
    rng: random.Random, sex: Sex, age: int, weights: Weights
) -> dict[str, float | str]:
    """한 사람의 검사값. 키 순서는 문서에 찍히는 순서."""
    v: dict[str, float | str] = {}
    height = rng.gauss(173.0, 6.0) if sex == "M" else rng.gauss(160.0, 5.5)
    bmi_target = _sample_numeric(rng, "bmi", sex, weights)
    weight = bmi_target * (height / 100) ** 2
    v["height"] = _round(height, 1)
    v["weight"] = _round(weight, 1)
    v["bmi"] = _round(float(v["weight"]) / (float(v["height"]) / 100) ** 2, 1)
    # 허리둘레는 BMI와 같이 움직인다 (BMI 25 근처에서 남 약 87cm, 여 약 80cm)
    k = 3.45 if sex == "M" else 3.2
    v["waist"] = _round(min(max(float(v["bmi"]) * k + rng.gauss(0, 4.0), 58.0), 125.0), 1)

    sbp = round(_sample_numeric(rng, "systolic_bp", sex, weights))
    dbp = min(round(_sample_numeric(rng, "diastolic_bp", sex, weights)), sbp - 20)
    v["systolic_bp"], v["diastolic_bp"] = float(sbp), float(dbp)

    v["hemoglobin"] = _round(_sample_numeric(rng, "hemoglobin", sex, weights), 1)
    v["fasting_glucose"] = float(round(_sample_numeric(rng, "fasting_glucose", sex, weights)))

    if rng.random() < LIPID_RATE:
        hdl = round(_sample_numeric(rng, "hdl", sex, weights))
        tg = round(_sample_numeric(rng, "triglycerides", sex, weights))
        ldl = round(_sample_numeric(rng, "ldl", sex, weights))
        tc = round(ldl + hdl + tg / 5 + rng.uniform(-6, 6))
        v["total_cholesterol"], v["hdl"] = float(tc), float(hdl)
        v["triglycerides"], v["ldl"] = float(tg), float(ldl)

    for item_id in ("ast", "alt", "ggt"):
        v[item_id] = float(round(_sample_numeric(rng, item_id, sex, weights)))

    # 크레아티닌은 성별 정상 분포에서 뽑고, 질환의심 비율만큼 1.5 초과 값을 섞는다
    if rng.random() < weights[Grade.SUSPECT]:
        cr = _round(rng.uniform(1.6, 2.4), 1)
    else:
        mu, sd = (0.95, 0.13) if sex == "M" else (0.72, 0.1)
        cr = _round(min(max(rng.gauss(mu, sd), 0.5), 1.5), 1)
    v["creatinine"] = cr
    v["egfr"] = float(round(ckd_epi_2009(cr, age, sex)))

    risk = weights[Grade.SUSPECT]
    u = rng.random()
    v["urine_protein"] = (
        "음성" if u < 0.8 - risk else ("약양성" if u < 0.9 - risk / 2 else rng.choice(["+1", "+2"]))
    )
    x = rng.random()
    v["chest_xray"] = (
        "정상"
        if x < 0.92 - risk / 2
        else ("비활동성 폐결핵" if x < 0.96 - risk / 4 else rng.choice(_OTHER_XRAY))
    )
    return v


def fake_name(rng: random.Random) -> str:
    return rng.choice(_SURNAMES) + rng.choice(_GIVEN) + rng.choice(_GIVEN)


def make_case(
    doc_id: str,
    layout: Layout,
    noise: NoiseLevel,
    split: Split,
    seed: int,
) -> tuple[SyntheticCase, str, dict[str, float | str]]:
    """합성 문서 하나의 정답, 문서에 찍을 가명 이름, 가려진 값까지 포함한 실제 값."""
    rng = random.Random(seed)
    sex: Sex = rng.choice(["M", "F"])
    age = rng.randint(20, 64)
    exam_date = date(2026, 1, 5) + timedelta(days=rng.randint(0, 320))
    names = list(PROFILES)
    profile = rng.choices(names, weights=[PROFILES[n][0] for n in names])[0]
    values = sample_values(rng, sex, age, PROFILES[profile][1])

    occluded: list[str] = []
    if noise >= 3:
        numeric_ids = [k for k, val in values.items() if isinstance(val, float)]
        occluded = sorted(rng.sample(numeric_ids, rng.randint(1, 2)))

    items = [
        LabValue(
            item_id=k,
            value=None if k in occluded else val,
            unit=ITEM_SPECS[k].unit,
        )
        for k, val in values.items()
    ]
    judged = {k: val for k, val in values.items() if ITEM_SPECS[k].judged and k not in occluded}
    case = SyntheticCase(
        doc_id=doc_id,
        layout=layout,
        noise=noise,
        split=split,
        seed=seed,
        report=CheckupReport(sex=sex, age=age, exam_date=exam_date.isoformat(), items=items),
        occluded=occluded,
        judgement=classify_checkup(judged, sex),
    )
    return case, fake_name(rng), values

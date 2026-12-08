"""합성 데이터 생성기 테스트 (렌더링은 Chrome이 필요해서 HTML까지만 본다)."""

import random
from collections import Counter

import pytest

from checkup_agent.classify import classify_checkup
from checkup_agent.criteria import Grade
from checkup_agent.render import _lab_flag, _lab_ref, _ref_band, apply_noise, build_html
from checkup_agent.schemas import ITEM_SPECS
from checkup_agent.synthetic import ckd_epi_2009, make_case


def test_same_seed_same_case() -> None:
    a, name_a, _ = make_case("d1", "national", 0, "dev", 42)
    b, name_b, _ = make_case("d1", "national", 0, "dev", 42)
    assert a == b and name_a == name_b


@pytest.mark.parametrize("seed", range(30))
def test_ground_truth_is_consistent(seed: int) -> None:
    case, _, values = make_case("d", "hospital", 3, "test", seed)
    report = case.report
    # 가린 값은 정답에서 null, 나머지는 실제 값과 같다
    for item in report.items:
        if item.item_id in case.occluded:
            assert item.value is None
        else:
            assert item.value == values[item.item_id]
    assert 1 <= len(case.occluded) <= 2
    # 정답 판정은 보이는 판정 항목을 판정 엔진에 다시 넣은 결과와 같다
    visible = {k: v for k, v in values.items() if ITEM_SPECS[k].judged and k not in case.occluded}
    assert case.judgement == classify_checkup(visible, report.sex or "M")
    # 생리적 관계
    h, w = values["height"], values["weight"]
    assert isinstance(h, float) and isinstance(w, float)
    assert abs(values["bmi"] - w / (h / 100) ** 2) < 0.06
    assert values["diastolic_bp"] <= values["systolic_bp"] - 20
    if "ldl" in values:
        tc = values["ldl"] + values["hdl"] + values["triglycerides"] / 5
        assert abs(values["total_cholesterol"] - tc) <= 7


def test_no_occlusion_below_level_3() -> None:
    for seed in range(20):
        case, _, _ = make_case("d", "minimal", 2, "dev", seed)
        assert case.occluded == []


def test_grades_are_mixed() -> None:
    """정상만 나오지 않고 판정이 고르게 섞인다."""
    counts: Counter[Grade] = Counter()
    for seed in range(300):
        case, _, _ = make_case("d", "national", 0, "dev", seed)
        counts.update(r.grade for r in case.judgement.items if r.item_id == "fasting_glucose")
    assert counts[Grade.NORMAL_A] > 100
    assert counts[Grade.NORMAL_B] > 50
    assert counts[Grade.SUSPECT] > 15  # 기대값 약 30 (상태별 비율 가중 평균 10%)


def test_ckd_epi_reference_value() -> None:
    """CKD-EPI 2009: 50세 남성, 크레아티닌 1.0 → 약 88."""
    assert ckd_epi_2009(1.0, 50, "M") == pytest.approx(87.6, abs=0.5)


@pytest.mark.parametrize("layout", ["national", "hospital", "minimal"])
def test_html_has_no_grades_and_marks_synthetic(layout: str) -> None:
    case, name, values = make_case("d", layout, 3, "dev", 7)  # type: ignore[arg-type]
    page = build_html(case, name, values)
    for word in ("정상A", "정상B", "질환의심"):
        assert word not in page
    assert "합성 예시" in page
    assert page.count('class="occ"') == len(case.occluded)


@pytest.mark.parametrize("layout", ["national", "hospital", "minimal"])
def test_stress_html_adds_previous_year_and_glare(layout: str) -> None:
    case, name, values = make_case("s", layout, 4, "test", 100_007)  # type: ignore[arg-type]
    page = build_html(case, name, values)
    assert 'class="page hard"' in page or "page hard" in page
    assert page.count('class="glare"') == len(case.occluded) >= 1
    assert 'class="occ"' not in page
    assert page.count('class="prev"') >= len(case.report.items) - len(case.occluded) - 1
    for word in ("정상A", "정상B", "질환의심"):
        assert word not in page


def test_previous_values_differ_from_current() -> None:
    from checkup_agent.render import previous_values

    _, _, values = make_case("s", "national", 4, "test", 3)
    prev = previous_values(values, random.Random(0))
    assert prev.keys() == values.keys()
    numeric = [k for k, v in values.items() if isinstance(v, float)]
    assert all(prev[k] != values[k] for k in numeric)


def test_lab_reference_follows_criteria_boundaries() -> None:
    ast = _ref_band("ast", "M")
    assert _lab_ref(ast, 0) == "≤ 40"
    assert _lab_flag(ast, 40.0) == "" and _lab_flag(ast, 41.0) == "H"
    bmi = _ref_band("bmi", "F")
    assert _lab_ref(bmi, 1) == "18.5 - 24.9"
    assert _lab_flag(bmi, 18.4) == "L" and _lab_flag(bmi, 25.0) == "H"
    assert _lab_ref(_ref_band("hdl", "M"), 0) == "≥ 60"


@pytest.mark.parametrize("level", [0, 1, 2, 3, 4])
def test_apply_noise_returns_rgb(level: int) -> None:
    from PIL import Image

    img = Image.new("RGB", (200, 280), "white")
    out = apply_noise(img, level, random.Random(0))
    assert out.mode == "RGB"
    if level >= 2:
        assert out.size != img.size  # 여백 추가 후 축소

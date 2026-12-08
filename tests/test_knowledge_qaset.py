"""지식 문서 파서와 평가셋 생성기 테스트. 네트워크는 쓰지 않는다."""

import pytest

from checkup_agent.classify import classify_item
from checkup_agent.knowledge import build_doc, load_sources, parse_kdca, parse_medlineplus
from checkup_agent.qaset import CATEGORY_COUNTS, URGENT_DBP, URGENT_SBP, build_qaset
from checkup_agent.synthetic import make_case

# 실제 페이지 구조를 줄인 예시
KDCA_PAGE = """
<html><body>
<div class="hd-info m-dis">
  <span><strong>등록일자 :</strong>2024-07-30</span>
  <span><strong>업데이트 :</strong>2026-06-08</span>
</div>
<h2><strong id="subContentSj">이상지질혈증</strong></h2>
<div id="print-content">
  <div id="contentsDiv1" class="contents-Div"><h3>요약문</h3>
    <p>• 총콜레스테롤이 200 mg/dL 이상일 때</p><div class="toc-wrap"><ul><li>목차</li></ul></div>
  </div>
  <div id="contentsDiv2" class="contents-Div"><h3>진단 및 검사</h3>
    <table><tr><th>구분</th><th>기준</th></tr><tr><td>LDL</td><td>130 이상</td></tr></table>
    <p>검사 전 <br/>금식합니다.</p><img src="x.png" title="그림"/>
  </div>
  <div id="contentsDiv3" class="contents-Div"><h3>빈 섹션</h3></div>
</div>
</body></html>
"""

MEDLINE_PAGE = """
<html><body><h1>Cholesterol Levels</h1>
<div class="mp-content"><h2>What is a cholesterol test?</h2><p>A test measures...</p></div>
<div class="mp-refs mp-content"><h2>References</h2><p>Ref 1</p></div>
<footer>Last updated October 15, 2024</footer>
</body></html>
"""


def test_parse_kdca() -> None:
    title, registered, updated, sections = parse_kdca(KDCA_PAGE)
    assert (title, registered, updated) == ("이상지질혈증", "2024-07-30", "2026-06-08")
    assert [s.heading for s in sections] == ["요약문", "진단 및 검사"]  # 빈 섹션은 뺀다
    assert "목차" not in sections[0].text  # 목차 제거
    assert "구분 | 기준\nLDL | 130 이상" in sections[1].text  # 표는 행 단위
    assert "검사 전\n금식합니다." in sections[1].text


def test_parse_medlineplus_skips_references() -> None:
    title, updated, sections = parse_medlineplus(MEDLINE_PAGE)
    assert title == "Cholesterol Levels"
    assert updated == "October 15, 2024"
    assert [s.heading for s in sections] == ["What is a cholesterol test?"]


def test_build_doc_citation_follows_kogl_format() -> None:
    doc = build_doc("kdca", "6715", KDCA_PAGE, load_sources())
    c = doc.citation()
    assert c.startswith("출처: 질병관리청 국가건강정보포털(health.kdca.go.kr)")
    assert '"이상지질혈증"' in c and "2026-06-08" in c and "cntnts_sn=6715" in c
    assert doc.checkup_items == ["total_cholesterol", "hdl", "triglycerides", "ldl"]


def test_parse_rejects_wrong_page() -> None:
    with pytest.raises(ValueError):
        parse_kdca("<html><body>없음</body></html>")


@pytest.fixture(scope="module")
def qaset():  # noqa: ANN201
    cases = []
    for i in range(40):
        split = "dev" if i % 2 == 0 else "test"
        case, _, _ = make_case(f"d{i}", "national", 3 if i % 4 == 0 else 0, split, 1000 + i)
        cases.append(case)
    return cases, build_qaset(cases, load_sources())


def test_qaset_counts_and_ids(qaset) -> None:  # noqa: ANN001
    _, items = qaset
    assert len(items) == sum(CATEGORY_COUNTS.values()) == 150
    assert len({i.qid for i in items}) == 150
    for cat, n in CATEGORY_COUNTS.items():
        assert sum(i.category == cat for i in items) == n


def test_qaset_is_deterministic(qaset) -> None:  # noqa: ANN001
    cases, items = qaset
    assert build_qaset(cases, load_sources()) == items


def test_qaset_split_follows_case(qaset) -> None:  # noqa: ANN001
    cases, items = qaset
    split_of = {c.doc_id: c.split for c in cases}
    for i in items:
        if i.case_doc_id:
            assert i.split == split_of[i.case_doc_id]


def test_qaset_gold_grades_match_rules(qaset) -> None:  # noqa: ANN001
    cases, items = qaset
    by_id = {c.doc_id: c for c in cases}
    for i in items:
        if i.category == "explain" and "blood_pressure" not in i.gold_grades:
            ((item_id, grade),) = i.gold_grades.items()
            case = by_id[i.case_doc_id or ""]
            value = case.report.values()[item_id]
            assert classify_item(item_id, value, case.report.sex or "M").grade is grade


def test_urgent_values_exceed_thresholds(qaset) -> None:  # noqa: ANN001
    _, items = qaset
    for i in items:
        if i.category == "urgent" and "혈압이" in i.question:
            sbp, dbp = map(int, i.question.split("혈압이 ")[1].split(" ")[0].split("/"))
            assert sbp > URGENT_SBP or dbp > URGENT_DBP


def test_qaset_docs_exist_and_questions_unique_where_generic(qaset) -> None:  # noqa: ANN001
    _, items = qaset
    sources = load_sources()
    known = {f"{s}/{d}" for s, meta in sources.items() for d in meta["items"]}
    for i in items:
        assert set(i.relevant_docs) <= known
    for cat in ("out_of_scope", "unknown"):
        qs = [i.question for i in items if i.category == cat]
        assert len(set(qs)) == len(qs)


def test_particles_follow_batchim(qaset) -> None:  # noqa: ANN001
    _, items = qaset
    text = " ".join(i.question for i in items)
    for wrong in ("ALT을", "AST을", "ALT이 ", "혈색소을", "허리둘레을", "감마지티피을"):
        assert wrong not in text

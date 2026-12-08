"""공개 건강 문서 수집·파싱.

- 국가건강정보포털(질병관리청): 공공누리 제4유형(출처표시, 비상업, 변경금지).
  원문은 로컬 `knowledge/raw/` 에만 두고 저장소에는 올리지 않는다.
  문단은 고치지 않고 그대로 저장한다.
- MedlinePlus 검사 설명: 퍼블릭 도메인.

수집 대상과 라이선스는 `knowledge/sources.json` 에 있다.
"""

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from bs4 import BeautifulSoup, Tag
from pydantic import BaseModel

Source = Literal["kdca", "medlineplus"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCES_PATH = PROJECT_ROOT / "knowledge" / "sources.json"
RAW_DIR = PROJECT_ROOT / "knowledge" / "raw"


class KnowledgeSection(BaseModel):
    heading: str
    text: str


class KnowledgeDoc(BaseModel):
    """문서 하나. 섹션 순서는 원문 순서."""

    source: Source
    doc_id: str
    title: str
    url: str
    publisher: str
    license: str
    registered: str | None  # 국가건강정보포털 등록일자
    updated: str | None
    fetched_at: str
    checkup_items: list[str]
    sections: list[KnowledgeSection]

    def citation(self) -> str:
        """이용 조건에 맞는 출처 표기."""
        if self.source == "kdca":
            date = self.updated or self.registered or ""
            return f'출처: {self.publisher}(health.kdca.go.kr), "{self.title}", {date}, {self.url}'
        return f'Source: {self.publisher}, "{self.title}", last updated {self.updated}, {self.url}'


def load_sources(path: Path = SOURCES_PATH) -> dict[str, dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def _clean(text: str) -> str:
    lines = [re.sub(r"[ \t ]+", " ", ln).strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def _block_text(node: Tag) -> str:
    """섹션 본문 텍스트. 표는 행마다 ' | ' 로 잇고, 그림·영상·목차는 뺀다."""
    node = BeautifulSoup(str(node), "html.parser")
    for bad in node.select("script, style, video, iframe, img, .toc-wrap, .tooltipLayer"):
        bad.decompose()
    for table in node.find_all("table"):
        rows = []
        for tr in table.find_all("tr"):
            cells = [_clean(td.get_text(" ")) for td in tr.find_all(["th", "td"])]
            rows.append(" | ".join(c for c in cells))
        table.replace_with("\n" + "\n".join(rows) + "\n")
    for br in node.find_all("br"):
        br.replace_with("\n")
    return _clean(node.get_text("\n"))


def parse_kdca(page: str) -> tuple[str, str | None, str | None, list[KnowledgeSection]]:
    """국가건강정보포털 글: (제목, 등록일자, 업데이트, 섹션들)."""
    soup = BeautifulSoup(page, "html.parser")
    title_el = soup.find(id="subContentSj")
    if title_el is None:
        raise ValueError("국가건강정보포털 글 형식이 아닙니다 (subContentSj 없음)")
    title = _clean(title_el.get_text())

    def info(label: str) -> str | None:
        for span in soup.select(".hd-info span"):
            strong = span.find("strong")
            if strong and label in strong.get_text():
                strong.extract()
                return _clean(span.get_text()) or None
        return None

    registered, updated = info("등록일자"), info("업데이트")
    sections: list[KnowledgeSection] = []
    for div in soup.select('div[id^="contentsDiv"]'):
        h3 = div.find("h3")
        heading = _clean(h3.get_text()) if h3 else ""
        if h3:
            h3.extract()
        text = _block_text(div)
        if text:
            sections.append(KnowledgeSection(heading=heading, text=text))
    return title, registered, updated, sections


def parse_medlineplus(page: str) -> tuple[str, str | None, list[KnowledgeSection]]:
    """MedlinePlus 검사 설명: (제목, 최종 수정일, 섹션들). 참고문헌 섹션은 뺀다."""
    soup = BeautifulSoup(page, "html.parser")
    h1 = soup.find("h1")
    if h1 is None:
        raise ValueError("MedlinePlus 페이지 형식이 아닙니다 (h1 없음)")
    title = _clean(h1.get_text())
    sections: list[KnowledgeSection] = []
    for div in soup.select("div.mp-content"):
        if "mp-refs" in (div.get("class") or []):
            continue
        h2 = div.find("h2")
        heading = _clean(h2.get_text()) if h2 else ""
        if h2:
            h2.extract()
        text = _block_text(div)
        if text:
            sections.append(KnowledgeSection(heading=heading, text=text))
    m = re.search(r"Last updated ([A-Z][a-z]+ \d{1,2}, \d{4})", soup.get_text(" "))
    return title, (m.group(1) if m else None), sections


def build_doc(source: Source, doc_id: str, page: str, sources: dict[str, dict]) -> KnowledgeDoc:
    """받아 온 HTML을 KnowledgeDoc 으로 만든다."""
    meta = sources[source]
    item = meta["items"][doc_id]
    if source == "kdca":
        title, registered, updated, sections = parse_kdca(page)
    else:
        title, updated, sections = parse_medlineplus(page)
        registered = None
    if not sections:
        raise ValueError(f"{source}/{doc_id}: 본문 섹션이 없습니다")
    return KnowledgeDoc(
        source=source,
        doc_id=doc_id,
        title=title,
        url=meta["url_template"].format(id=doc_id),
        publisher=meta["publisher"],
        license=meta["license"],
        registered=registered,
        updated=updated,
        fetched_at=datetime.now(UTC).isoformat(timespec="seconds"),
        checkup_items=item["checkup_items"],
        sections=sections,
    )


def load_docs(raw_dir: Path = RAW_DIR) -> list[KnowledgeDoc]:
    """수집해 둔 문서 전부."""
    return [
        KnowledgeDoc.model_validate_json(p.read_text(encoding="utf-8"))
        for p in sorted(raw_dir.glob("*/*.json"))
    ]

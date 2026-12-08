"""knowledge/sources.json 의 공개 건강 문서를 받아 knowledge/raw/ 에 저장한다.

    uv run python scripts/fetch_knowledge.py            # 없는 것만
    uv run python scripts/fetch_knowledge.py --force    # 전부 다시

서버 부담을 줄이려고 요청 사이에 --delay 초(기본 2초) 쉰다.
국가건강정보포털 원문은 공공누리 제4유형(변경금지·비상업)이라
knowledge/raw/ 는 저장소에 올리지 않는다.
"""

import argparse
import time

import httpx

from checkup_agent.knowledge import RAW_DIR, build_doc, load_sources

USER_AGENT = "checkup-agent-research/0.1 (non-commercial; +https://github.com/jyj902/checkup-agent)"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--delay", type=float, default=2.0)
    args = ap.parse_args()

    sources = load_sources()
    ok, failed = 0, []
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30, follow_redirects=True) as c:
        for source, meta in sources.items():
            out_dir = RAW_DIR / source
            out_dir.mkdir(parents=True, exist_ok=True)
            for doc_id in meta["items"]:
                out = out_dir / f"{doc_id}.json"
                if out.exists() and not args.force:
                    continue
                url = meta["url_template"].format(id=doc_id)
                try:
                    resp = c.get(url)
                    resp.raise_for_status()
                    doc = build_doc(source, doc_id, resp.text, sources)
                except (httpx.HTTPError, ValueError) as e:
                    failed.append(f"{source}/{doc_id}: {e}")
                else:
                    out.write_text(doc.model_dump_json(indent=1), encoding="utf-8")
                    chars = sum(len(s.text) for s in doc.sections)
                    print(f"{source}/{doc_id} {doc.title}: 섹션 {len(doc.sections)}개, {chars:,}자")
                    ok += 1
                time.sleep(args.delay)
    print(f"완료 {ok}건, 실패 {len(failed)}건")
    for f in failed:
        print("  실패:", f)


if __name__ == "__main__":
    main()

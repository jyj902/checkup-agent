"""질의응답 평가셋(E3) 초안을 만든다. make_dataset.py 로 합성 케이스를 먼저 만들어야 한다.

    uv run python scripts/make_qaset.py

출력: data/qa/e3_draft.jsonl (저장소에 올린다. 사람 검수 뒤 e3.jsonl 로 고정)
"""

import json
from collections import Counter
from pathlib import Path

from checkup_agent.knowledge import load_sources
from checkup_agent.qaset import build_qaset
from checkup_agent.schemas import SyntheticCase


def main() -> None:
    labels = Path("data/synthetic/labels.jsonl")
    cases = [SyntheticCase.model_validate_json(line) for line in labels.read_text().splitlines()]
    items = build_qaset(cases, load_sources())
    out = Path("data/qa/e3_draft.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "\n".join(json.dumps(i.model_dump(mode="json"), ensure_ascii=False) for i in items) + "\n",
        encoding="utf-8",
    )
    print(f"{len(items)}문항 → {out}")
    print(dict(Counter(i.category for i in items)))
    print(dict(Counter(i.split for i in items)))


if __name__ == "__main__":
    main()

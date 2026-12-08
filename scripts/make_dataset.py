"""합성 결과통보서 데이터셋을 만든다.

    uv run python scripts/make_dataset.py --per-cell 10 --out data/synthetic
    uv run python scripts/make_dataset.py --stress 30 --out data/stress    # 고난도 세트

기본: 레이아웃 3종 × 노이즈 4단계(0~3) 칸마다 per-cell 장. 칸마다 앞 절반은 dev, 뒤 절반은 test.
--stress N: 노이즈 4단계(고난도)만 N장, 레이아웃을 번갈아. 본 평가셋과 섞지 않고 따로 보고한다.
출력: images/<doc_id>.png, labels.jsonl (SyntheticCase 한 줄에 하나)
"""

import argparse
import random
from pathlib import Path
from typing import get_args

from PIL import Image
from rich.progress import track

from checkup_agent.render import apply_noise, build_html, screenshot
from checkup_agent.schemas import Layout
from checkup_agent.synthetic import make_case

NOISE_LEVELS = (0, 1, 2, 3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-cell", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--out", type=Path, default=Path("data/synthetic"))
    ap.add_argument("--stress", type=int, default=0, help="고난도 세트 장수 (0이면 기본 세트)")
    args = ap.parse_args()

    img_dir = args.out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    if args.stress:
        layouts = get_args(Layout)
        jobs = [(layouts[i % len(layouts)], 4, i) for i in range(args.stress)]
    else:
        jobs = [
            (layout, noise, i)
            for layout in get_args(Layout)
            for noise in NOISE_LEVELS
            for i in range(args.per_cell)
        ]
    lines: list[str] = []
    for n, (layout, noise, i) in enumerate(track(jobs, description="렌더링")):
        if args.stress:
            seed = args.seed + 100_000 + n  # 본 세트와 겹치지 않는 시드
            doc_id, split = f"stress-{layout[:3]}-{i:03d}", "test"
        else:
            seed = args.seed + n
            doc_id = f"{layout[:3]}-n{noise}-{i:03d}"
            split = "dev" if i < args.per_cell / 2 else "test"
        case, name, values = make_case(doc_id, layout, noise, split, seed)
        png = img_dir / f"{doc_id}.png"
        screenshot(build_html(case, name, values), png)
        noisy = apply_noise(Image.open(png), noise, random.Random(seed))
        noisy.save(png)
        lines.append(case.model_dump_json())
    (args.out / "labels.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(lines)}장 → {args.out}")


if __name__ == "__main__":
    main()

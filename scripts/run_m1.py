"""M1 평가: 추출(E1)과 판정(E2).

    uv run python scripts/run_m1.py --split dev --limit 6          # 시범
    uv run python scripts/run_m1.py --split dev                    # dev 60장
    uv run python scripts/run_m1.py --split test --modes vision    # test 60장
    uv run python scripts/run_m1.py --data data/stress --split all # 고난도 세트 (따로 보고)

구성
- vision: 이미지 → Claude 추출 (첫 시도 = 기준선 b, 검증·재추출 뒤 = c)
- ocr:    macOS Vision OCR 텍스트 → Claude 추출 (기준선 a)
- E2: 추출값 → 판정 엔진 판정, 그리고 판정 도구 없는 LLM 단독 판정(정답 값 입력)

호출 결과는 runs/cache/ 에 캐시되어 같은 문서를 다시 돌려도 사용량이 들지 않는다.
결과: runs/m1-<split>-<시각>/ 에 문서별 결과(jsonl)와 요약(summary.json)
"""

import argparse
import asyncio
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.table import Table

from checkup_agent.claude_cli import DEFAULT_MODEL, ClaudeCLI
from checkup_agent.extract import ExtractionResult, dump_results, extract
from checkup_agent.llm_judgement import judge_without_tools
from checkup_agent.metrics import (
    FieldScore,
    GradeScore,
    counter_dict,
    pipeline_grades,
    score_fields,
    score_grades,
    summarize_latency,
)
from checkup_agent.schemas import SyntheticCase


def select_cases(cases: list[SyntheticCase], split: str, limit: int | None) -> list[SyntheticCase]:
    """레이아웃·노이즈 칸을 번갈아 뽑아 적은 수로도 모든 칸이 섞이게 한다."""
    pool = [c for c in cases if split == "all" or c.split == split]
    cells: dict[tuple, list[SyntheticCase]] = defaultdict(list)
    for c in pool:
        cells[(c.layout, c.noise)].append(c)
    ordered: list[SyntheticCase] = []
    while any(cells.values()):
        for key in sorted(cells):
            if cells[key]:
                ordered.append(cells[key].pop(0))
    return ordered[:limit] if limit else ordered


def summarize_mode(cases: list[SyntheticCase], results: list[ExtractionResult]) -> dict:
    by_id = {c.doc_id: c for c in cases}
    first, final = FieldScore(), FieldScore()
    grades = GradeScore()
    by_noise: dict[int, list[FieldScore]] = defaultdict(lambda: [FieldScore(), FieldScore()])
    by_layout: dict[str, list[FieldScore]] = defaultdict(lambda: [FieldScore(), FieldScore()])
    violations: Counter = Counter()
    wall, tokens_in, tokens_out, cost = [], [], [], []
    for r in results:
        case = by_id[r.doc_id]
        f1, f2 = score_fields(case, r.first), score_fields(case, r.final)
        first, final = first.add(f1), final.add(f2)
        for bucket in (by_noise[case.noise], by_layout[case.layout]):
            bucket[0], bucket[1] = bucket[0].add(f1), bucket[1].add(f2)
        grades = grades.add(score_grades(case, pipeline_grades(r.final)))
        for a in r.attempts:
            violations.update(v.code.value for v in a.violations)
        wall.append(sum(a.wall_s for a in r.attempts) + r.ocr_s)
        tokens_in.append(sum(a.input_tokens for a in r.attempts))
        tokens_out.append(sum(a.output_tokens for a in r.attempts))
        cost.append(sum(a.cost_usd for a in r.attempts))
    n = len(results) or 1
    return {
        "docs": len(results),
        "errors": sum(r.error is not None for r in results),
        "first": {**first.rates(), **first.model_dump()},
        "final": {**final.rates(), **final.model_dump()},
        "f1_by_noise": {
            k: [v[0].rates()["f1"], v[1].rates()["f1"]] for k, v in sorted(by_noise.items())
        },
        "f1_by_layout": {
            k: [v[0].rates()["f1"], v[1].rates()["f1"]] for k, v in sorted(by_layout.items())
        },
        "pipeline_grades": grades.rates(),
        "mean_attempts": round(sum(len(r.attempts) for r in results) / n, 2),
        "regenerated_docs": sum(len(r.attempts) > 1 for r in results),
        "verified_rate": round(sum(r.verified for r in results) / n, 4),
        "cleared_items": sum(len(r.cleared_items) for r in results),
        "violations": counter_dict(violations),
        "latency_s_per_doc": summarize_latency(wall),
        "tokens_per_doc": {
            "input": round(sum(tokens_in) / n),
            "output": round(sum(tokens_out) / n),
        },
        "api_equiv_cost_usd_per_doc": round(sum(cost) / n, 4),
        "cache_hits": sum(a.cached for r in results for a in r.attempts),
    }


async def main_async(args: argparse.Namespace) -> None:
    cases = [
        SyntheticCase.model_validate_json(x)
        for x in (args.data / "labels.jsonl").read_text().splitlines()
    ]
    chosen = select_cases(cases, args.split, args.limit)
    tag = args.split if args.data.name == "synthetic" else f"{args.data.name}-{args.split}"
    out_dir = Path("runs") / f"m1-{tag}-{datetime.now():%Y%m%d-%H%M%S}"
    cli = ClaudeCLI(model=args.model, concurrency=args.concurrency)
    console = Console()
    console.print(f"{len(chosen)}장, 모드 {args.modes}, 모델 {args.model}")

    summary: dict = {
        "data": str(args.data),
        "split": args.split,
        "docs": len(chosen),
        "model": args.model,
        "max_attempts": args.max_attempts,
        "extraction": {},
        "judgement": {},
    }
    for mode in args.modes:
        tasks = [
            extract(
                cli, c.doc_id, args.data / "images" / f"{c.doc_id}.png", mode, args.max_attempts
            )
            for c in chosen
        ]
        results = await asyncio.gather(*tasks)
        dump_results(results, out_dir / f"extract-{mode}.jsonl")
        summary["extraction"][mode] = summarize_mode(chosen, results)
        console.print(f"[green]{mode} 완료[/green]")

    if args.judge_baseline:
        judged = await asyncio.gather(*(judge_without_tools(cli, c) for c in chosen))
        g = GradeScore()
        wrong_items: Counter = Counter()
        rows = []
        for c, (grades, usage) in zip(chosen, judged, strict=True):
            g = g.add(score_grades(c, grades))
            for r in c.judgement.items:
                if grades.get(r.item_id) not in (None, r.grade):
                    wrong_items[r.item_id] += 1
            rows.append({"doc_id": c.doc_id, "grades": grades, "usage": usage})
        (out_dir / "llm-only-judgement.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
        )
        summary["judgement"]["llm_only"] = {
            **g.rates(),
            "wrong_by_item": counter_dict(wrong_items),
            "failed_docs": sum(not gr for gr, _ in judged),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print_summary(console, summary)
    console.print(f"결과: {out_dir}")


def print_summary(console: Console, s: dict) -> None:
    t = Table(title=f"E1 추출 ({s['split']}, {s['docs']}장)")
    for col in ("모드", "단계", "F1", "정밀도", "재현율", "틀린 값 비율", "가림 환각", "메타"):
        t.add_column(col)
    for mode, m in s["extraction"].items():
        for stage in ("first", "final"):
            r = m[stage]
            t.add_row(
                mode,
                "첫 시도" if stage == "first" else "검증 후",
                str(r["f1"]),
                str(r["precision"]),
                str(r["recall"]),
                str(r["wrong_value_rate"]),
                str(r["occlusion_hallucination_rate"]),
                str(r["meta_accuracy"]),
            )
    console.print(t)
    for mode, m in s["extraction"].items():
        console.print(
            f"{mode}: 판정 정확도(추출→판정 엔진) {m['pipeline_grades']}, "
            f"재추출 {m['regenerated_docs']}장, 지연 {m['latency_s_per_doc']}, "
            f"토큰 {m['tokens_per_doc']}, 환산 비용 ${m['api_equiv_cost_usd_per_doc']}/장"
        )
    if "llm_only" in s["judgement"]:
        console.print(f"LLM 단독 판정: {s['judgement']['llm_only']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/synthetic"))
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--modes", type=lambda s: s.split(","), default=["vision", "ocr"])
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--no-judge-baseline", dest="judge_baseline", action="store_false")
    args = ap.parse_args()
    for m in args.modes:
        if m not in ("vision", "ocr"):
            raise SystemExit(f"모드는 vision, ocr 중 하나: {m}")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()

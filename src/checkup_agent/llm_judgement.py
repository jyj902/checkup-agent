"""E2 기준선: 판정 도구 없이 LLM이 기억한 기준으로 판정하게 한다.

추출 오류와 섞이지 않도록 정답 검사값(가림 제외)을 텍스트로 준다. 판정 엔진과의 차이가 곧
"LLM에게 판정을 맡기면 틀리는 비율"이다.
"""

from typing import Literal

from pydantic import BaseModel

from checkup_agent.claude_cli import ClaudeCLI, ClaudeCLIError, text_block
from checkup_agent.criteria import Grade
from checkup_agent.schemas import ITEM_SPECS, SyntheticCase

GradeLabel = Literal["정상A", "정상B", "질환의심", "판정불가"]


class JudgedItem(BaseModel):
    item_id: str
    grade: GradeLabel


class LLMJudgement(BaseModel):
    items: list[JudgedItem]


SYSTEM_PROMPT = """너는 한국 국가건강검진(일반건강검진)의 검사항목별 판정을 내리는 도우미다.
보건복지부 「건강검진 실시기준」의 검사항목별 판정기준에 따라
항목마다 정상A, 정상B(경계), 질환의심 중 하나로 판정한다.
기준표에 해당 구간이 없는 값은 판정불가로 둔다.
혈압은 수축기·이완기를 합쳐 item_id "blood_pressure" 하나로 판정한다. 신장·체중은 판정하지 않는다.
"""

SCHEMA = LLMJudgement.model_json_schema()


def describe_values(case: SyntheticCase) -> str:
    r = case.report
    lines = [f"성별: {'남' if r.sex == 'M' else '여'}, 나이: 만 {r.age}세"]
    for item in r.items:
        if item.value is None or not ITEM_SPECS[item.item_id].judged:
            continue
        spec = ITEM_SPECS[item.item_id]
        unit = f" {spec.unit}" if spec.unit else ""
        lines.append(f"- {item.item_id} ({spec.name_ko}): {item.value}{unit}")
    return "\n".join(lines)


async def judge_without_tools(
    cli: ClaudeCLI, case: SyntheticCase
) -> tuple[dict[str, Grade], dict[str, float]]:
    """(item_id → 판정, 사용량). 실패하면 빈 판정."""
    prompt = "다음 검진 결과를 항목별로 판정해라.\n\n" + describe_values(case)
    try:
        res = await cli.run(SYSTEM_PROMPT, SCHEMA, [text_block(prompt)])
        parsed = LLMJudgement.model_validate(res.structured)
    except (ClaudeCLIError, ValueError):
        return {}, {}
    grades = {i.item_id: Grade(i.grade) for i in parsed.items}
    usage = {
        "input_tokens": res.input_tokens,
        "output_tokens": res.output_tokens,
        "cost_usd": res.cost_usd,
        "wall_s": res.wall_s,
    }
    return grades, usage

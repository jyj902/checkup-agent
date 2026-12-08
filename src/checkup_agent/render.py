"""합성 결과통보서 렌더링: HTML 템플릿 → 헤드리스 Chrome 캡처 → 노이즈.

레이아웃 3종
- national: 공공 검진 결과통보서 형태 (목표질환·검사항목·결과·단위·참고치)
- hospital: 병원 검사결과지 형태 (영문 약어, H/L 표시, 참고범위)
- minimal: 표 없이 "항목 : 값" 목록

모든 문서에 "합성 예시 · 실제 검진 결과 아님" 표시를 넣고, 실제 기관 이름·로고는 쓰지 않는다.
판정(정상A 등)은 문서에 찍지 않는다.
판정은 에이전트가 기준으로 해야 하는 일이라 문서에서 베껴 오면 안 된다.

노이즈 4단계
- 0: 원본
- 1: 스캔 (기울기 ±1.5°, 밝기·대비 흔들림)
- 2: 휴대폰 촬영 흉내 (원근 왜곡, 블러, 축소, 저품질 JPEG)
- 3: 2 + 값 칸 1~2개를 잉크 얼룩으로 가림 (정답에서 해당 값은 null)
- 4: 고난도 (별도 스트레스 세트). 아래를 모두 섞는다
  - 전년도 결과 칸: 비슷한 숫자가 옆에 있어 올해 칸을 골라야 한다
  - 작은 글씨
  - 빛 반사로 값 칸 1~2개가 하얗게 날아감 (검은 얼룩보다 빈칸처럼 보여 지어내기 쉽다)
  - 멀리서 찍은 저해상도, 강한 블러, 저품질 JPEG, 한쪽 그림자
"""

import html
import os
import random
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageChops, ImageEnhance, ImageFilter

from checkup_agent.criteria import NUMERIC_CRITERIA, Band, Grade, Sex
from checkup_agent.schemas import ITEM_SPECS, SyntheticCase

PAGE_W, PAGE_H = 1240, 1754  # A4, 150dpi
DEFAULT_CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

_GROUPS: list[tuple[str, list[str]]] = [
    ("비만", ["height", "weight", "bmi", "waist"]),
    ("고혈압", ["systolic_bp", "diastolic_bp"]),
    ("빈혈", ["hemoglobin"]),
    ("당뇨병", ["fasting_glucose"]),
    ("이상지질혈증", ["total_cholesterol", "hdl", "triglycerides", "ldl"]),
    ("간장질환", ["ast", "alt", "ggt"]),
    ("신장질환", ["creatinine", "egfr", "urine_protein"]),
    ("폐결핵·흉부질환", ["chest_xray"]),
]

_URINE_DISPLAY = {
    "national": {"음성": "음성", "약양성": "약양성(±)", "+1": "양성(+1)", "+2": "양성(+2)"},
    "hospital": {"음성": "-", "약양성": "±", "+1": "1+", "+2": "2+"},
    "minimal": {"음성": "음성", "약양성": "±", "+1": "+1", "+2": "+2"},
}

_CSS = (
    (
        """
body{margin:0;font-family:"Apple SD Gothic Neo","Noto Sans KR",sans-serif;
    color:#111;background:#fff}
.page{width:PAGE_Wpx;min-height:PAGE_Hpx;padding:70px 80px;box-sizing:border-box;position:relative}
h1{font-size:34px;margin:0 0 6px} .sub{color:#555;font-size:17px;margin-bottom:26px}
.meta{display:flex;gap:40px;font-size:19px;margin-bottom:22px;flex-wrap:wrap}
table{border-collapse:collapse;width:100%;font-size:18px}
th,td{border:1px solid #888;padding:7px 10px;text-align:center}
th{background:#eceff3}
td.l{text-align:left}
.flag{font-weight:700;color:#b00}
.wm{position:absolute;top:44%;left:8%;font-size:84px;color:rgba(200,0,0,.07);
    transform:rotate(-28deg);white-space:nowrap;pointer-events:none}
.foot{margin-top:24px;font-size:15px;color:#666}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px 60px;font-size:21px}
.grid div{border-bottom:1px dotted #aaa;padding:6px 0}
.occ,.glare{position:relative;display:inline-block}
.glare::after{content:"";position:absolute;inset:-9px -26px;border-radius:50%;
    background:radial-gradient(#fff 55%,rgba(255,255,255,.92) 70%,rgba(255,255,255,0) 100%)}
.hard table{font-size:13px} .hard th,.hard td{padding:4px 6px}
.hard .grid{font-size:14px;gap:6px 40px} .hard h1{font-size:26px} .hard .meta{font-size:15px}
.prev{color:#555}
.occ::after{content:"";position:absolute;inset:-7px -16px;background:#262626;
    border-radius:44% 36% 48% 30%;transform:rotate(-6deg)}
"""
    )
    .replace("PAGE_W", str(PAGE_W))
    .replace("PAGE_H", str(PAGE_H))
)


def _ref_text(item_id: str, sex: Sex) -> str:
    """참고치 표기: 정상A 구간."""
    if item_id not in NUMERIC_CRITERIA:
        return {"urine_protein": "음성", "chest_xray": "정상"}.get(item_id, "")
    bands = NUMERIC_CRITERIA[item_id].bands_for(sex)
    a = [b for b in bands if b.grade is Grade.NORMAL_A]
    return a[0].describe() if a else ""


def _ref_band(item_id: str, sex: Sex) -> Band | None:
    """정상A 구간 (항목마다 하나)."""
    if item_id not in NUMERIC_CRITERIA:
        return None
    a = [b for b in NUMERIC_CRITERIA[item_id].bands_for(sex) if b.grade is Grade.NORMAL_A]
    return a[0] if a else None


def _lab_flag(band: Band | None, value: float | str) -> str:
    """병원 결과지의 H/L 표시: 정상A 구간 밖이면 위/아래로."""
    if band is None or not isinstance(value, float) or band.contains(value):
        return ""
    return "L" if value < band.low else "H"


def _lab_ref(band: Band | None, decimals: int) -> str:
    """병원 결과지식 참고범위. 상한이 '미만'이면 한 눈금 낮춰 쓴다 (25 미만 → 24.9)."""
    if band is None:
        return ""
    if band.high == float("inf"):
        return f"≥ {band.low:g}" if band.low_inclusive else f"> {band.low:g}"
    if band.low == 0:
        return f"≤ {band.high:g}" if band.high_inclusive else f"< {band.high:g}"
    step = 10 ** -max(decimals, 0) if decimals > 0 else 1
    hi = band.high if band.high_inclusive else round(band.high - step, max(decimals, 0))
    return f"{band.low:g} - {hi:g}"


def _fmt_value(item_id: str, value: float | str, layout: str) -> str:
    if item_id == "urine_protein":
        return _URINE_DISPLAY[layout][str(value)]
    if isinstance(value, str):
        return value
    d = ITEM_SPECS[item_id].decimals
    return f"{value:.{d}f}"


def _cell(text: str, occluded: bool, style: str = "occ") -> str:
    t = html.escape(text)
    return f'<span class="{style}">{t}</span>' if occluded else t


def previous_values(values: dict[str, float | str], rng: random.Random) -> dict[str, float | str]:
    """고난도 문서의 전년도 결과: 올해 값에서 3~15% 벗어난 값 (범주 항목은 대개 같게)."""
    prev: dict[str, float | str] = {}
    for k, v in values.items():
        if isinstance(v, str):
            prev[k] = v if rng.random() < 0.8 else ("음성" if k == "urine_protein" else "정상")
            continue
        d = max(ITEM_SPECS[k].decimals, 0)
        factor = 1 + rng.choice([-1, 1]) * rng.uniform(0.03, 0.15)
        x = round(v * factor, d)
        prev[k] = x if x != v else round(v + 10**-d if d else v + 1, d)
    return prev


def build_html(case: SyntheticCase, name: str, true_values: dict[str, float | str]) -> str:
    """정답 케이스로 문서 HTML을 만든다. 가려진 항목도 값은 HTML에 있고 화면에서만 가린다."""
    r = case.report
    sex: Sex = r.sex or "M"
    sex_ko = "남" if sex == "M" else "여"
    occ = set(case.occluded)
    present = [k for k in true_values]
    hard = case.noise == 4
    style = "glare" if hard else "occ"
    prev = previous_values(true_values, random.Random(case.seed + 7)) if hard else {}

    def cell(k: str, layout: str) -> str:
        return _cell(_fmt_value(k, true_values[k], layout), k in occ, style)

    def prev_cell(k: str, layout: str) -> str:
        return (
            f'<td class="prev">{html.escape(_fmt_value(k, prev[k], layout))}</td>' if hard else ""
        )

    head = (
        f'<div class="wm">합성 예시 · 실제 검진 결과 아님</div>'
        f'<div class="meta"><span>성명: {html.escape(name)}</span><span>성별: {sex_ko}</span>'
        f"<span>나이: 만 {r.age}세</span><span>검진일: {r.exam_date}</span></div>"
    )
    foot = (
        '<div class="foot">※ 이 문서는 연구용으로 생성한 합성 예시이며 실제 개인의 검진 결과가 '
        "아닙니다.</div>"
    )

    if case.layout == "national":
        rows = []
        for group, ids in _GROUPS:
            ids = [i for i in ids if i in present]
            for n, k in enumerate(ids):
                spec = ITEM_SPECS[k]
                g = f'<td rowspan="{len(ids)}">{group}</td>' if n == 0 else ""
                rows.append(
                    f'<tr>{g}<td class="l">{spec.name_ko}</td><td>{cell(k, "national")}</td>'
                    f"{prev_cell(k, 'national')}<td>{spec.unit}</td>"
                    f"<td>{_ref_text(k, sex)}</td></tr>"
                )
        body = (
            "<h1>건강검진 결과 안내</h1>"
            '<div class="sub">일반건강검진 · 검사항목별 결과 (합성 예시)</div>'
            + head
            + "<table><tr><th>목표질환</th><th>검사항목</th>"
            + ("<th>올해 결과</th><th>전년도 결과</th>" if hard else "<th>결과</th>")
            + "<th>단위</th><th>참고치</th></tr>"
            + "".join(rows)
            + "</table>"
        )
    elif case.layout == "hospital":
        rows = []
        for k in present:
            spec = ITEM_SPECS[k]
            val = true_values[k]
            band = _ref_band(k, sex)
            flag = _lab_flag(band, val)
            ref = _lab_ref(band, spec.decimals)
            rows.append(
                f'<tr><td class="l">{spec.name_lab}</td><td>{cell(k, "hospital")}</td>'
                f'{prev_cell(k, "hospital")}<td class="flag">{flag}</td><td>{ref}</td>'
                f"<td>{spec.unit}</td></tr>"
            )
        body = (
            "<h1>Laboratory Report · 검사결과지</h1>"
            '<div class="sub">진단검사의학과 (합성 예시)</div>'
            + head
            + "<table><tr><th>Test</th>"
            + ("<th>Result</th><th>Previous</th>" if hard else "<th>Result</th>")
            + "<th>Flag</th><th>Reference</th><th>Unit</th></tr>"
            + "".join(rows)
            + "</table>"
        )
    else:
        cells = []
        for k in present:
            spec = ITEM_SPECS[k]
            unit = f" {spec.unit}" if spec.unit else ""
            before = (
                f' <span class="prev">(전년 {_fmt_value(k, prev[k], "minimal")})</span>'
                if hard
                else ""
            )
            cells.append(f"<div>{spec.name_ko} : {cell(k, 'minimal')}{unit}{before}</div>")
        body = "<h1>검진 결과 요약</h1>" + head + '<div class="grid">' + "".join(cells) + "</div>"

    return (
        f'<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><style>{_CSS}</style>'
        f'</head><body><div class="page{" hard" if hard else ""}">{body}{foot}</div></body></html>'
    )


def screenshot(html_text: str, out_png: Path, chrome: str | None = None) -> None:
    """헤드리스 Chrome으로 HTML을 A4 크기 PNG로 캡처한다."""
    exe = chrome or os.environ.get("CHROME", DEFAULT_CHROME)
    with tempfile.TemporaryDirectory(prefix="checkup-render-") as tmp:
        src = Path(tmp) / "doc.html"
        src.write_text(html_text, encoding="utf-8")
        subprocess.run(
            [
                exe,
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                f"--window-size={PAGE_W},{PAGE_H}",
                f"--screenshot={out_png}",
                src.as_uri(),
            ],
            check=True,
            capture_output=True,
            timeout=60,
        )


def apply_noise(img: Image.Image, level: int, rng: random.Random) -> Image.Image:
    """노이즈 단계에 맞게 이미지를 망가뜨린다. 가림(3단계)은 HTML에서 이미 처리했다."""
    img = img.convert("RGB")
    if level == 0:
        return img
    if level == 1:
        img = img.rotate(
            rng.uniform(-1.5, 1.5), resample=Image.Resampling.BICUBIC, fillcolor="white"
        )
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.9, 1.08))
        return ImageEnhance.Contrast(img).enhance(rng.uniform(0.85, 1.1))

    # 2, 3, 4: 책상 위 종이를 비스듬히 찍은 사진처럼. 4는 더 멀리서, 더 흐리게, 그림자까지
    hard = level >= 4
    w, h = img.size
    m = int(w * 0.07)
    canvas = Image.new("RGB", (w + 2 * m, h + 2 * m), (118, 104, 90))
    canvas.paste(img, (m, m))
    cw, ch = canvas.size
    j = int(w * (0.06 if hard else 0.045))

    def jit() -> int:
        return rng.randint(0, j)

    # QUAD: 원본에서 이 사각형을 잘라 출력 크기로 편다 (좌상, 좌하, 우하, 우상)
    quad = (jit(), jit(), jit(), ch - jit(), cw - jit(), ch - jit(), cw - jit(), jit())
    img = canvas.transform((cw, ch), Image.Transform.QUAD, quad, Image.Resampling.BICUBIC)
    img = img.rotate(
        rng.uniform(-4, 4) if hard else rng.uniform(-3, 3),
        resample=Image.Resampling.BICUBIC,
        fillcolor=(118, 104, 90),
    )
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.8, 1.0))
    if hard:
        img = _shadow(img, rng)
    img = img.filter(
        ImageFilter.GaussianBlur(rng.uniform(1.4, 2.0) if hard else rng.uniform(0.8, 1.5))
    )
    scale = rng.uniform(0.42, 0.5) if hard else rng.uniform(0.6, 0.75)
    img = img.resize((int(cw * scale), int(ch * scale)), Image.Resampling.BILINEAR)
    quality = rng.randint(25, 35) if hard else rng.randint(35, 55)
    with tempfile.SpooledTemporaryFile() as buf:
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


def _shadow(img: Image.Image, rng: random.Random) -> Image.Image:
    """한쪽에서 반대쪽으로 어두워지는 그림자 (가장 어두운 곳 밝기 50~65%)."""
    w, h = img.size
    darkest = rng.uniform(0.5, 0.65)
    ramp = Image.linear_gradient("L")  # 256×256, 위 0 → 아래 255
    turn = rng.choice([None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180,
                       Image.Transpose.ROTATE_270])  # fmt: skip
    if turn is not None:
        ramp = ramp.transpose(turn)
    ramp = ramp.resize((w, h), Image.Resampling.BILINEAR)
    mask = ramp.point(lambda v: int(255 * (darkest + (1 - darkest) * v / 255)))
    return ImageChops.multiply(img, Image.merge("RGB", (mask, mask, mask)))

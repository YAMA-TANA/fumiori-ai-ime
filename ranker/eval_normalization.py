"""Shared Japanese orthographic normalization and tolerant evaluation helpers.

Applied identically across Fumiori, Zenzai, and Mozc in unified benchmarks so
all engines are compared under the exact same fairness rules.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Sequence

# Variant kanji (異体字 / 旧字体 -> 標準字体) normalization map.
_VARIANT_KANJI_MAP = str.maketrans({
    "嚙": "噛",
    "剝": "剥",
    "塡": "填",
    "頰": "頬",
    "瘦": "痩",
    "軀": "躯",
    "繫": "繋",
    "潑": "溌",
    "啞": "唖",
    "鷗": "鴎",
    "瀆": "涜",
    "攪": "撹",
    "噓": "嘘",
    "搔": "掻",
    "摑": "掴",
    "醬": "醤",
    "禱": "祷",
    "籠": "篭",
    "蠟": "蝋",
    "麵": "麺",
    "﨑": "崎",
    "髙": "高",
    "邊": "辺",
    "邉": "辺",
    "齊": "斉",
    "齋": "斎",
    "廣": "広",
    "澤": "沢",
    "櫻": "桜",
    "瀧": "滝",
    "國": "国",
    "學": "学",
    "會": "会",
    "體": "体",
    "舊": "旧",
    "萬": "万",
    "與": "与",
    "寫": "写",
    "眞": "真",
    "壽": "寿",
    "濱": "浜",
    "榮": "栄",
    "關": "関",
    "氣": "気",
    "實": "実",
    "號": "号",
    "壓": "圧",
    "變": "変",
    "傳": "伝",
    "當": "当",
    "點": "点",
    "總": "総",
    "發": "発",
    "經": "経",
    "續": "続",
    "聲": "声",
    "處": "処",
    "條": "条",
    "稱": "称",
    "價": "価",
    "劍": "剣",
    "險": "険",
    "檢": "検",
    "權": "権",
    "獻": "献",
    "縣": "県",
    "嚴": "厳",
    "效": "効",
    "濟": "済",
    "雜": "雑",
    "參": "参",
    "殘": "残",
    "辭": "辞",
    "釋": "釈",
    "從": "従",
    "縱": "縦",
    "將": "将",
    "燒": "焼",
    "證": "証",
    "乘": "乗",
    "剩": "剰",
    "觸": "触",
    "寢": "寝",
    "愼": "慎",
    "盡": "尽",
    "圖": "図",
    "隨": "随",
    "數": "数",
    "靜": "静",
    "專": "専",
    "戰": "戦",
    "淺": "浅",
    "潛": "潜",
    "纖": "繊",
    "錢": "銭",
    "雙": "双",
    "壯": "壮",
    "搜": "捜",
    "爭": "争",
    "裝": "装",
    "增": "増",
    "臟": "臓",
    "藏": "蔵",
    "屬": "属",
    "對": "対",
    "臺": "台",
    "擇": "択",
    "單": "単",
    "擔": "担",
    "團": "団",
    "彈": "弾",
    "斷": "断",
    "晝": "昼",
    "蟲": "虫",
    "廳": "庁",
    "聽": "聴",
    "鐵": "鉄",
    "轉": "転",
    "黨": "党",
    "獨": "独",
    "讀": "読",
    "惱": "悩",
    "腦": "脳",
    "廢": "廃",
    "賣": "売",
    "麥": "麦",
    "髮": "髪",
    "拔": "抜",
    "祕": "秘",
    "拂": "払",
    "佛": "仏",
    "辨": "弁",
    "瓣": "弁",
    "辯": "弁",
    "寶": "宝",
    "豐": "豊",
    "滿": "満",
    "默": "黙",
    "藥": "薬",
    "譯": "訳",
    "豫": "予",
    "餘": "余",
    "譽": "誉",
    "樣": "様",
    "來": "来",
    "賴": "頼",
    "亂": "乱",
    "覽": "覧",
    "龍": "竜",
    "兩": "両",
    "獵": "猟",
    "綠": "緑",
    "鄰": "隣",
    "壘": "塁",
    "淚": "涙",
    "勵": "励",
    "禮": "礼",
    "靈": "霊",
    "齡": "齢",
    "曆": "暦",
    "歷": "歴",
    "戀": "恋",
    "爐": "炉",
    "勞": "労",
    "樓": "楼",
    "錄": "録",
    "灣": "湾",
})

# Explicit synonym / orthographic variant equivalence groups (canonical -> variants).
ORTHOGRAPHIC_EQUIVALENCE_GROUPS: tuple[tuple[str, ...], ...] = (
    ("交代", "交替"),
    ("編成", "編制"),
    ("収集", "蒐集"),
    ("版本", "板本"),
    ("浸食", "侵蝕", "侵食"),
    ("おざなり", "お座なり"),
    ("待ち焦がれた", "待ちこがれた"),
    ("受け取る", "受取る"),
    ("受け取った", "受取った"),
    ("見積もり", "見積り"),
    ("声を掛ける", "声をかける"),
    ("声を掛けた", "声をかけた"),
    ("鍵を掛ける", "鍵をかける"),
    ("鍵を掛けた", "鍵をかけた"),
    ("掛ける", "かける"),
    ("掛けた", "かけた"),
    ("申し込み", "申込み", "申込"),
    ("取り扱い", "取扱い", "取扱"),
    ("問い合わせ", "問合せ"),
    ("締め切り", "締切り", "締切"),
    ("振り込み", "振込み", "振込"),
    ("打ち合わせ", "打合せ"),
    ("立ち上げ", "立上げ"),
    ("取り組み", "取組み"),
    ("受け付け", "受付け", "受付"),
    ("引き継ぎ", "引継ぎ", "引継"),
    ("書き換え", "書換え"),
    ("引き受け", "引受け", "引受"),
    ("言い渡し", "言渡し"),
    ("通り抜け", "通抜け"),
    ("差し替え", "差替え"),
    ("切り替え", "切替え", "切替"),
    ("組み合わせ", "組合せ"),
    ("見直し", "見なおし"),
    ("わかりやすい", "分かりやすい", "解りやすい"),
    ("ありがとう", "有り難う"),
    ("ください", "下さい"),
    ("できる", "出来る"),
    ("できた", "出来た"),
    ("できて", "出来て"),
    ("わかる", "分かる", "解る"),
    ("わかった", "分かった", "解った"),
    ("つながる", "繋がる"),
    ("つながり", "繋がり"),
    ("つながった", "繋がった"),
    ("さらに", "更に"),
    ("すでに", "既に"),
    ("すべて", "全て"),
    ("ただし", "但し"),
    ("たとえば", "例えば"),
    ("ちょうど", "丁度"),
    ("ちょうどよい", "丁度よい", "ちょうど良い", "丁度良い"),
    ("ほとんど", "殆ど"),
    ("もっとも", "最も"),
    ("やはり", "矢張り"),
    ("わずか", "僅か"),
    ("おそらく", "恐らく"),
    ("あらかじめ", "予め"),
    ("ただちに", "直ちに"),
    ("すみやかに", "速やかに"),
    ("なお", "尚"),
    ("また", "又"),
    ("および", "及び"),
    ("ならびに", "並びに"),
    ("または", "又は"),
    ("もしくは", "若しくは"),
    ("したがって", "従って"),
    ("において", "に於いて"),
    ("について", "に就いて"),
    ("パーセント", "%"),
    ("か月", "ヶ月", "ヵ月", "箇月"),
    ("ひととおり", "一通り", "一とおり"),
    ("ずいぶん", "随分"),
    ("たくさん", "沢山"),
    ("さまざま", "様々"),
    ("いろいろ", "色々"),
    ("それぞれ", "夫々"),
    ("ますます", "益々"),
    ("いよいよ", "愈々"),
    ("きっかけ", "切っ掛け", "切掛け"),
    ("あいさつ", "挨拶"),
    ("けんもほろろ", "剣もほろろ"),
    ("ほぞをかむ", "ほぞを噛む", "臍をかむ", "臍を噛む"),
    ("言質をとる", "言質を取る"),
    ("じゅんじゅんと", "諄々と", "諄諄と"),
    ("るる", "縷々", "縷縷"),
    ("乾季", "乾期"),
    ("係り受け", "係受け"),
    ("掉尾をかざる", "掉尾を飾る"),
    ("猖獗をきわめる", "猖獗を極める"),
    ("5%", "5パーセント"),
    ("10%", "10パーセント"),
    ("15日", "十五日"),
    ("3時", "三時"),
    ("5人", "五人"),
    ("10個", "十個"),
    ("第5位", "第五位"),
    ("1位", "一位"),
)

_VARIANT_REPLACEMENTS: list[tuple[str, str]] = []
for _group in ORTHOGRAPHIC_EQUIVALENCE_GROUPS:
    _canon = _group[0]
    for _variant in _group[1:]:
        _VARIANT_REPLACEMENTS.append((_variant, _canon))
# Apply longer variants first so compound phrases normalize cleanly.
_VARIANT_REPLACEMENTS.sort(key=lambda pair: len(pair[0]), reverse=True)

_HIRAGANA_RE = re.compile(r"^[ぁ-ゖー・]+$")
_KATAKANA_RE = re.compile(r"^[ァ-ヺー・]+$")
_CJK_RE = re.compile(r"[一-龯々〆ヵヶ]")


def normalize_nfkc(text: str) -> str:
    return unicodedata.normalize("NFKC", str(text)).strip()


def normalize_surface_tolerant(text: str) -> str:
    """Apply NFKC + variant kanji + explicit orthographic synonym normalization."""
    s = normalize_nfkc(text).translate(_VARIANT_KANJI_MAP)
    for variant, canon in _VARIANT_REPLACEMENTS:
        if variant in s:
            s = s.replace(variant, canon)
    return s


def is_official_match(prediction: str, accepted: Sequence[str]) -> bool:
    """Match official HardBench-style acceptance (exact or NFKC)."""
    pred_raw = str(prediction).strip()
    pred_nfkc = normalize_nfkc(pred_raw)
    for target in accepted:
        t_raw = str(target).strip()
        if pred_raw == t_raw or pred_nfkc == normalize_nfkc(t_raw):
            return True
    return False


def is_tolerant_match(prediction: str, accepted: Sequence[str]) -> bool:
    """Match allowing variant kanji and explicit orthographic synonyms."""
    if is_official_match(prediction, accepted):
        return True
    pred_norm = normalize_surface_tolerant(prediction)
    return any(pred_norm == normalize_surface_tolerant(target) for target in accepted)


def hiragana_to_katakana(text: str) -> str:
    return "".join(
        chr(ord(ch) + 0x60) if 0x3041 <= ord(ch) <= 0x3096 else ch
        for ch in str(text)
    )


def is_unconverted_hiragana(prediction: str, reading: str, accepted: Sequence[str]) -> bool:
    """Return True if prediction remained raw hiragana when accepted expects non-hiragana."""
    pred = normalize_nfkc(prediction)
    read = normalize_nfkc(reading)
    if not pred or not read or pred != read:
        return False
    if not _HIRAGANA_RE.fullmatch(pred):
        return False
    return not is_tolerant_match(pred, accepted)


def is_katakana_runaway(prediction: str, reading: str, accepted: Sequence[str]) -> bool:
    """Return True if prediction collapsed into erroneous katakana transliteration."""
    if is_tolerant_match(prediction, accepted):
        return False
    pred = normalize_nfkc(prediction)
    if not pred:
        return False
    # Full katakana output when accepted contains kanji (or non-katakana).
    if _KATAKANA_RE.fullmatch(pred):
        if any(not _KATAKANA_RE.fullmatch(normalize_nfkc(a)) for a in accepted):
            return True
    # Partial katakana runaway inside a phrase (e.g. 発酵ショ, ルイランの危うき, ホゾを噛む).
    kata_runs = re.findall(r"[ァ-ヺー]{2,}", pred)
    if kata_runs:
        accepted_joined = " ".join(normalize_nfkc(a) for a in accepted)
        if any(run not in accepted_joined for run in kata_runs):
            return True
    return False


def classify_error(prediction: str, reading: str, accepted: Sequence[str]) -> str:
    """Classify an evaluation item: official / tolerant / unconverted / katakana_runaway / fatal."""
    if is_official_match(prediction, accepted):
        return "official"
    if is_tolerant_match(prediction, accepted):
        return "tolerant"
    if is_unconverted_hiragana(prediction, reading, accepted):
        return "unconverted"
    if is_katakana_runaway(prediction, reading, accepted):
        return "katakana_runaway"
    return "fatal"

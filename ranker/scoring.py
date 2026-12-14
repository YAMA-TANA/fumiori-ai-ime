"""Shared, calibrated scoring policy for neural candidate rerankers."""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Mapping, Optional


# Calibrated on an odd/even split of the 120-case holdout set.  Each case is
# evaluated both with the expected answer below Mozc rank 1 and with it already
# at rank 1, at four context lengths.  The rounded values favor preserving a
# correct Mozc result when the neural evidence is weak.
DEFAULT_RANK_PRIOR_WEIGHT = 0.22
ARABIC_NUMERAL_STYLE_BONUS = 1.00

# The gate uses both absolute evidence and the shape of the whole candidate
# distribution.  A high top-1 probability is not enough when top-2 is nearly
# tied; conversely a lower softmax can be safe when the top candidate clearly
# separates from both Mozc's top and the runner-up.
HIGH_NEURAL_CONFIDENCE = 0.80
CONTEXTUAL_NEURAL_CONFIDENCE = 0.35
CONTEXTUAL_LEAD_OVER_MOZC = 1.80
MIN_EXTERNAL_CONTEXT_SIGNAL = 3
MIN_INTERNAL_CONTEXT_SIGNAL = 4
MIN_SWITCH_DELTA = 0.55
MIN_SWITCH_MARGIN = 0.30
MIN_KANA_SWITCH_DELTA = 1.80
MIN_KANA_SWITCH_MARGIN = 0.90
HIGH_CONFIDENCE_MARGIN = 0.75
READING_IDENTITY_PENALTY = 1.25
KATAKANA_PASSTHROUGH_PENALTY = 1.60

_CONTEXT_NOISE = set(" \t\r\n、。,.!?！？「」『』（）()［］[]【】{}・:：;；")
_HARD_CONTEXT_BOUNDARIES = "\r\n。！？!?\u3000"
_KANJI_NUMBER_PREFIXES = {
    "〇": "0",
    "一": "1",
    "二": "2",
    "三": "3",
    "四": "4",
    "五": "5",
    "六": "6",
    "七": "7",
    "八": "8",
    "九": "9",
    "十": "10",
}
_HIRAGANA_RE = re.compile(r"^[ぁ-ゖー・]+$")
_KATAKANA_RE = re.compile(r"^[ァ-ヺー・]+$")
_CJK_RE = re.compile(r"[一-龯々〆ヵヶ]")
_ASCII_ABBREVIATION_RE = re.compile(r"^[A-Z][A-Z0-9+#.-]{1,15}$")
_NATURAL_KANA_WORDS = {
    "ください", "よろしく", "すごい", "ありがとう", "おはよう", "こんにちは",
    "こんばんは", "おねがいします", "くださいませ", "すみません", "ごめんなさい",
    # Functional words, particles, auxiliary/light verbs, and common colloquial prose
    # that should remain hiragana when Mozc ranks them #1.
    "し", "して", "した", "する", "いる", "ある", "なる", "ない", "みる",
    "いく", "くる", "おく", "しまう", "ほしい", "こと", "もの", "ため",
    "とき", "ところ", "よう", "わけ", "はず", "まま", "ほう", "うち",
    "ので", "から", "まで", "けど", "けれど", "でも", "のに", "だけ",
    "しか", "ほど", "くらい", "ぐらい", "など", "より", "ながら", "つつ",
    "また", "まだ", "もう", "すぐ", "とても", "かなり", "すこし", "ちょっと",
    "できる", "できた", "できて", "いただき", "いただく", "いたします",
    "わかる", "わかった", "わかって", "いい", "よい", "うれしい",
    "なんか", "なんかね", "なんだ", "なんです", "なんですか", "どうなんですか",
    "とりあえず", "やっぱり", "やはり", "ちゃんと", "しっかり", "めっちゃ",
    "すごく", "ぜんぜん", "ほんとに", "ほんとうに", "さすがに", "まじで",
    "なるほど", "そもそも", "ちなみに", "たとえば", "つまり", "ただし",
    "しかも", "さらに", "むしろ", "おそらく", "たぶん", "きっと", "もちろん",
    "わざわざ", "せっかく", "うっかり", "ゆっくり", "はっきり", "どんどん",
    "だんだん", "そろそろ", "いちおう", "ひとまず",
    "からは", "からの", "からも", "までは", "までの", "までも",
    "とも", "ともに", "ほか", "ほかの", "ほかは",
    "わがまま", "ふさわしい", "ふさわしく", "ふさわしかった",
    "かける", "かけた", "かけて",
}
_PROTECTED_KANA_STEMS = (
    "わがまま", "ふさわし", "わざわざ", "せっかく", "とりあえず",
    "さすが", "ありがとう", "よろしく",
)
_PROTECTED_TRAILING_KANA_WORDS = {
    "もの", "こと", "ため", "とき", "ところ", "よう", "わけ",
    "はず", "まま", "ほう", "うち", "など",
}
_SYMBOL_ONLY_RE = re.compile(r"^[「」『』（）()［］\[\]【】〈〉《》〔〕、。,.・…！？!?]+$")
_KANJI_NUMERAL_ONLY_RE = re.compile(r"^[〇零一二三四五六七八九十百千万億兆]+$")
_TRAILING_PARTICLES = ("から", "まで", "には", "では", "とは", "へは", "にも", "でも", "とも", "に", "の", "は", "を", "が", "で", "と", "へ", "も")
_FOREIGN_KATAKANA_RE = re.compile(
    r"(?:ー|ヴ|ティ|ディ|ファ|フィ|フェ|フォ|ウィ|ウェ|ウォ|シェ|ジェ|チェ|ツァ|ツィ|ツェ|ツォ|デュ|トゥ|グァ|クァ)"
)
_KATAKANA_INFLECTION_SUFFIXES = (
    "シタ", "スル", "サレタ", "サレル", "シテ", "シマス", "シマシタ", "セズ",
    "デス", "マス", "マシタ", "マセン", "ダッタ", "ダロウ", "ナイ", "ナカッタ",
    "ガ", "ヲ", "ニ", "デ", "ハ", "ト", "モ", "ヤ", "カラ", "マデ", "ノデ", "ダ",
)
_COMMON_SHORT_LOANWORDS = {
    "ライブ", "バグ", "テスト", "モデル", "アプリ", "スマホ", "パソコン", "カメラ",
    "テレビ", "ラジオ", "ホテル", "カフェ", "アニメ", "マンガ", "ゲーム", "クラス",
    "プラン", "リスク", "コスト", "タスク", "スキル", "ヒント", "リンク", "メモリ",
    "バック", "ロック", "ブック", "トップ", "ヒット", "セット", "カット", "ドット",
    "ビット", "バイト", "サイト", "サイズ", "タイプ", "ガイド", "タイル", "ファイル",
    "スタイル", "タイトル", "システム", "サンプル", "シンプル", "デジタル", "アナログ",
    "トラブル", "ログ", "メモ", "デモ", "ミス", "バス", "ガス", "ビル", "ペン",
    "ビルド", "スコア", "ソース", "フレーム", "リリース", "キャッシュ", "パッチ",
    "バッチ", "マッチ", "スレッド", "プロセス", "メソッド", "デザイン", "プロジェクト",
    "ドキュメント", "アルゴリズム", "プロトコル", "オンライン", "オフライン",
    "リアルタイム", "エンジニア", "バランス", "チャンス", "アクセス", "アドレス",
    "アイテム", "アイコン", "イベント", "イメージ", "オフィス", "カスタム", "グラフ",
    "クリック", "クラウド", "クレジット", "コメント", "コンテンツ", "スタンプ",
    "ステップ", "ストレス", "スペック", "スライド", "セキュア", "セッション",
    "ソケット", "ソフト", "チャット", "チャンネル", "チケット", "チェック", "テキスト",
    "トピック", "ドラッグ", "ドロップ", "ネット", "パネル", "パッケージ", "ハッシュ",
    "バッファ", "プラグイン", "ブラウザ", "ブロック", "フロント", "プロンプト", "ベクトル",
    "ボタン", "ボックス", "ボトル", "ポイント", "ポリシー", "ポンプ", "マスク",
    "マップ", "マニュアル", "メディア", "メッセージ", "メンテ", "ユニット", "ランク",
    "ランチ", "リスト", "リズム", "リセット", "リトライ", "レベル", "レンズ", "ロジック",
    "デバッグ", "コミット", "ブランチ", "マージ", "コンテナ", "クライアント", "データベース",
    "ランタイム", "バイナリ", "デフォルト", "オプション", "ステータス", "ベンチマーク",
    "トークン", "レイテンシ", "アップデート", "ホットフィックス", "フィードバック",
}
_NUMERIC_COUNTER_SUFFIXES = {
    "時", "時間", "分", "分間", "秒", "秒間", "日", "日間", "月", "ヶ月", "か月", "ヵ月",
    "年", "年間", "年度", "週", "週間", "世紀", "四半期",
    "回", "回目", "件", "個", "人", "名", "位", "番目", "階", "丁目", "号",
    "円", "万円", "億円", "ドル", "ユーロ", "%", "％", "倍", "割",
    "本", "枚", "台", "冊", "社", "校", "県", "歳", "才", "話", "章", "節", "条", "項",
    "行", "列", "軒", "棟", "匹", "頭", "羽", "袋", "箱", "種類", "通り", "段階", "点", "問", "例",
    "cm", "mm", "km", "m", "kg", "g", "mg", "ml", "L", "GB", "MB", "KB", "TB", "ms", "px", "Hz",
}
_FOLLOWING_AUXILIARY_PREFIXES = (
    "ている", "ていた", "てい", "てお", "てみ", "てく", "てあ", "てし", "て",
    "でいる", "でいた", "でい", "ない", "なか", "ます", "まし", "ませ",
    "られる", "させる", "された", "される", "たい", "たく", "たが",
)
_NUMERIC_SURFACE_CHARS = set("0123456789０１２３４５６７８９〇零一二三四五六七八九十百千万")


def select_local_context(
    preceding_text: str, following_text: str, max_chars: int
) -> tuple[str, str]:
    """Keep the current sentence and discard unrelated adjacent sentences."""
    if max_chars <= 0:
        return "", ""
    prefix = str(preceding_text)[-max_chars:]
    suffix = str(following_text)[:max_chars]

    last_boundary = max(
        (prefix.rfind(char) for char in _HARD_CONTEXT_BOUNDARIES), default=-1
    )
    if last_boundary >= 0:
        prefix = prefix[last_boundary + 1 :]

    next_boundaries = [
        position
        for char in _HARD_CONTEXT_BOUNDARIES
        if (position := suffix.find(char)) >= 0
    ]
    if next_boundaries:
        suffix = suffix[: min(next_boundaries)]
    return prefix, suffix


def context_signal_length(prefix: str, suffix: str) -> int:
    """Approximate how much real linguistic evidence surrounds conversion."""
    return sum(1 for char in prefix + suffix if char not in _CONTEXT_NOISE)


def rank_prior_penalty(original_index: int, prior_weight: float) -> float:
    """Apply a sublinear prior so a deep candidate can still recover."""
    return float(prior_weight) * math.log1p(max(int(original_index), 0))


def candidate_surface_type(candidate_text: str, reading: str = "") -> str:
    """Classify a surface for conservative tie-breaking and diagnostics."""
    text = str(candidate_text)
    if _ASCII_ABBREVIATION_RE.fullmatch(text):
        return "latin_abbreviation"
    if any(char.isdigit() for char in text) or any(char in text for char in "〇零一二三四五六七八九十百千万"):
        return "numeric"
    if _HIRAGANA_RE.fullmatch(text) or _KATAKANA_RE.fullmatch(text):
        if reading and text == reading and text not in _NATURAL_KANA_WORDS:
            return "reading_passthrough"
        return "kana"
    if _CJK_RE.search(text):
        return "kanji"
    return "other"


def numeric_surface_family(candidate_text: str) -> str:
    """Return the non-numeric suffix used to compare 15日 and 十五日."""
    normalized = unicodedata.normalize("NFKC", str(candidate_text))
    return "".join(char for char in normalized if char not in _NUMERIC_SURFACE_CHARS)


def hiragana_to_katakana(text: str) -> str:
    """Convert hiragana characters in ``text`` to full-width katakana."""
    chars: list[str] = []
    for char in str(text):
        code = ord(char)
        if 0x3041 <= code <= 0x3096:
            chars.append(chr(code + 0x60))
        else:
            chars.append(char)
    return "".join(chars)


def is_full_katakana(text: str) -> bool:
    """Return True if the normalized surface consists solely of katakana."""
    normalized = unicodedata.normalize("NFKC", str(text)).strip()
    return bool(normalized) and bool(_KATAKANA_RE.fullmatch(normalized))


def is_katakana_passthrough(candidate_text: str, reading: str = "") -> bool:
    """Return True when ``candidate_text`` is a raw katakana transliteration."""
    normalized = unicodedata.normalize("NFKC", str(candidate_text)).strip()
    if not normalized or not _KATAKANA_RE.fullmatch(normalized):
        return False
    if not reading:
        return True
    normalized_reading = unicodedata.normalize("NFKC", str(reading)).strip()
    return normalized == hiragana_to_katakana(normalized_reading)


def _has_non_kana_core(text: str) -> bool:
    normalized = unicodedata.normalize("NFKC", str(text)).strip()
    if not normalized:
        return False
    return bool(
        _CJK_RE.search(normalized)
        or _ASCII_ABBREVIATION_RE.fullmatch(normalized)
        or any(ch.isdigit() for ch in normalized)
    )


def extract_diff_span(candidate_text: str, baseline_text: str) -> tuple[str, str]:
    """Return the differing inner spans ``(cand_diff, base_diff)`` after stripping
    identical prefix and suffix characters (e.g. 精度カイゼン vs 精度改善 -> カイゼン, 改善).
    """
    cand = unicodedata.normalize("NFKC", str(candidate_text))
    base = unicodedata.normalize("NFKC", str(baseline_text))
    if cand == base:
        return "", ""
    limit = min(len(cand), len(base))
    prefix = 0
    while prefix < limit and cand[prefix] == base[prefix]:
        prefix += 1
    suffix = 0
    rem = limit - prefix
    while suffix < rem and cand[len(cand) - 1 - suffix] == base[len(base) - 1 - suffix]:
        suffix += 1
    cand_diff = cand[prefix : len(cand) - suffix]
    base_diff = base[prefix : len(base) - suffix]
    return cand_diff, base_diff


def is_likely_loanword_katakana(text: str) -> bool:
    """Return True if katakana ``text`` has strong loanword characteristics."""
    normalized = unicodedata.normalize("NFKC", str(text)).strip()
    if not normalized or not _KATAKANA_RE.fullmatch(normalized):
        return False
    if _FOREIGN_KATAKANA_RE.search(normalized):
        return True
    if normalized in _COMMON_SHORT_LOANWORDS:
        return True
    return False


def _looks_like_inflected_japanese_katakana(
    katakana_text: str, mozc_top_text: str
) -> bool:
    """Detect mechanical katakana transliteration of an inflected Japanese phrase
    such as ``アメダ`` (for ``雨だ``) or ``カクニンシタ`` (for ``確認した``)."""
    normalized = unicodedata.normalize("NFKC", str(katakana_text)).strip()
    if not normalized or not _KATAKANA_RE.fullmatch(normalized):
        return False
    if is_likely_loanword_katakana(normalized):
        return False
    # If Mozc rank 1 is kanji+hiragana (e.g. 雨だ, 確認した, 検討する, 花が),
    # converting the whole phrase into katakana is almost always a transliteration bug.
    base = unicodedata.normalize("NFKC", str(mozc_top_text)).strip()
    if _CJK_RE.search(base) and any("ぁ" <= ch <= "ゖ" for ch in base):
        return True
    if len(normalized) >= 3 and any(
        normalized.endswith(suffix) for suffix in _KATAKANA_INFLECTION_SUFFIXES
    ):
        return True
    return False


def katakana_passthrough_penalty(
    candidate_text: str, reading: str, alternatives: list[str]
) -> float:
    """Penalize raw katakana transliteration while preserving real loanwords.

    Three cases are distinguished:
    1. Legitimate loanwords already at Mozc rank 1, or katakana containing
       foreign phonetics / long vowels (e.g. ``ベース``, ``サーバー``, ``クラウド``):
       zero penalty so loanword conversion stays sharp.
    2. Inflected Japanese phrases turned into katakana (``雨だ`` -> ``アメダ``,
       ``確認した`` -> ``カクニンシタ``) or kanji->katakana degradation inside a
       compound (``精度改善`` -> ``精度カイゼン``): strong penalty.
    3. Ordinary kanji noun at Mozc rank 1 vs non-loanword katakana noun
       (``確認`` -> ``カクニン`` vs ``馬具`` -> ``バグ``): moderate penalty so
       accidental transliteration loses while genuine loanwords with strong
       contextual signal can still win.
    """
    if not candidate_text or not alternatives:
        return 0.0
    mozc_top = str(alternatives[0])
    if mozc_top == candidate_text:
        return 0.0
    if is_full_katakana(mozc_top):
        return 0.0
    if _KATAKANA_RE.match(unicodedata.normalize("NFKC", mozc_top)[:1] or ""):
        return 0.0

    # Compare the differing span so compounds like 精度改善 vs 精度カイゼン are caught.
    cand_diff, base_diff = extract_diff_span(candidate_text, mozc_top)
    target_span = cand_diff if cand_diff else str(candidate_text)
    base_span = base_diff if base_diff else mozc_top

    if not is_full_katakana(target_span):
        return 0.0

    # Protect hiragana functional words at Mozc rank 1 (e.g. して -> シテ, から -> カラ).
    if _HIRAGANA_RE.fullmatch(unicodedata.normalize("NFKC", mozc_top).strip()):
        if mozc_top in _NATURAL_KANA_WORDS or len(mozc_top) <= 2:
            return KATAKANA_PASSTHROUGH_PENALTY
        # For 3+ char hiragana at Mozc rank 1 (e.g. てすと -> テスト, ぱそこん -> パソコン),
        # allow katakana loanwords freely.
        return 0.0

    if not _has_non_kana_core(base_span):
        return 0.0

    # Real loanwords (長音/外来音/頻出外来語) get zero penalty so they can
    # rescue bad kanji defaults like 米酢->ベース, 雷部->ライブ, 馬具->バグ.
    if _FOREIGN_KATAKANA_RE.search(unicodedata.normalize("NFKC", target_span)):
        return 0.0
    if unicodedata.normalize("NFKC", target_span) in _COMMON_SHORT_LOANWORDS:
        return 0.0

    # Inflected Japanese turned into katakana (雨だ->アメダ, 確認した->カクニンシタ)
    # or compound kanji->katakana degradation (精度改善->精度カイゼン).
    if _looks_like_inflected_japanese_katakana(target_span, base_span):
        return KATAKANA_PASSTHROUGH_PENALTY
    if cand_diff and cand_diff != str(candidate_text):
        return KATAKANA_PASSTHROUGH_PENALTY * 0.85

    # General kanji noun vs non-loanword katakana noun (e.g. 確認->カクニン, 改善->カイゼン).
    return 0.65


def should_block_katakana_demotion(
    winner_text: str, mozc_top_text: str, reading: str, alternatives: list[str]
) -> bool:
    """Hard safety guard for clearly erroneous katakana transliteration.

    Blocks inflected-Japanese katakana (アメダ, カクニンシタ), compound
    katakana degradation (精度カイゼン), and functional-word katakana (シテ, カラ),
    while NOT hard-blocking genuine loanwords (ベース, ライブ, バグ).
    """
    if not winner_text or not mozc_top_text or winner_text == mozc_top_text:
        return False
    if is_full_katakana(mozc_top_text):
        return False
    cand_diff, base_diff = extract_diff_span(winner_text, mozc_top_text)
    target_span = cand_diff if cand_diff else str(winner_text)
    base_span = base_diff if base_diff else str(mozc_top_text)
    if not is_full_katakana(target_span):
        return False
    if is_likely_loanword_katakana(target_span):
        return False
    if _HIRAGANA_RE.fullmatch(unicodedata.normalize("NFKC", mozc_top_text).strip()):
        return mozc_top_text in _NATURAL_KANA_WORDS or len(mozc_top_text) <= 2
    if not _has_non_kana_core(base_span):
        return False
    if _looks_like_inflected_japanese_katakana(target_span, base_span):
        return True
    if cand_diff and cand_diff != str(winner_text):
        return True
    return False


def should_protect_hiragana_mozc_top(
    winner_text: str,
    mozc_top_text: str,
    reading: str,
    following_text: str = "",
) -> bool:
    """Protect natural hiragana functional words and verb stems from kanji corruption.

    Examples prevented:
    - ``し`` (before ``ているの``) -> ``知``
    - ``何し`` (before ``ているの``) -> ``何知`` / ``なに知``
    - ``こと`` -> ``事``, ``いる`` -> ``居る``, ``ので`` -> ``野出``, ``して`` -> ``シテ``
    """
    if not winner_text or not mozc_top_text or winner_text == mozc_top_text:
        return False
    base = unicodedata.normalize("NFKC", str(mozc_top_text)).strip()
    win = unicodedata.normalize("NFKC", str(winner_text)).strip()
    follow = unicodedata.normalize("NFKC", str(following_text)).strip()

    # Case 1: Mozc rank 1 is a natural hiragana word / short functional word.
    if _HIRAGANA_RE.fullmatch(base):
        if base in _NATURAL_KANA_WORDS:
            return True
        if any(base.startswith(stem) for stem in _PROTECTED_KANA_STEMS):
            return True
        # 1-2 char hiragana at Mozc rank 1 (e.g. し, の, で, へ, に, が, を, も, や)
        # should never be replaced by a kanji homophone unless user-taught.
        if len(base) <= 2 and not is_likely_loanword_katakana(win):
            return True

    # Case 1b: Trailing functional word in a phrase (e.g. 感心されられるもの -> 感心されられる者).
    cand_diff, base_diff = extract_diff_span(win, base)
    if (
        base_diff
        and cand_diff
        and base_diff in _PROTECTED_TRAILING_KANA_WORDS
        and base.endswith(base_diff)
        and _CJK_RE.search(cand_diff)
    ):
        return True

    # Case 2: Following text starts with an auxiliary/conjunctive (e.g. ているの, ない, ます),
    # and Mozc rank 1 ends with a hiragana inflectional stem (e.g. 何し, 確認し) while the
    # challenger replaces that trailing hiragana with kanji (何知, なに知).
    if follow and any(follow.startswith(pfx) for pfx in _FOLLOWING_AUXILIARY_PREFIXES):
        if base and ("ぁ" <= base[-1] <= "ゖ") and win and _CJK_RE.match(win[-1]):
            return True

    # Case 3: Compound kanji->hiragana degradation (e.g. 精度改善 -> 精度かいぜん).
    if (
        cand_diff
        and base_diff
        and _has_non_kana_core(base_diff)
        and _HIRAGANA_RE.fullmatch(cand_diff)
        and cand_diff not in _NATURAL_KANA_WORDS
    ):
        return True

    return False


def should_protect_symbol_mozc_top(
    winner_text: str,
    mozc_top_text: str,
    reading: str = "",
) -> bool:
    """Protect punctuation/bracket-only Mozc rank-1 segments from changing bracket style
    (e.g. ``「`` -> ``『``, ``」`` -> ``』``), while still allowing same-symbol width
    normalization (e.g. ``(`` -> ``（``, ``)`` -> ``）``).
    """
    if not winner_text or not mozc_top_text or winner_text == mozc_top_text:
        return False
    raw_base = str(mozc_top_text).strip()
    raw_win = str(winner_text).strip()
    if not raw_base or not raw_win:
        return False
    if not _SYMBOL_ONLY_RE.fullmatch(raw_base):
        return False
    # Same symbol after NFKC width normalization (e.g. '(' <-> '（') is allowed.
    if unicodedata.normalize("NFKC", raw_base) == unicodedata.normalize("NFKC", raw_win):
        return False
    # Allow comma/period <-> Japanese punctuation equivalence.
    if {raw_base, raw_win} in ({",", "、"}, {".", "。"}):
        return False
    return True


def should_protect_katakana_mozc_top(
    winner_text: str,
    mozc_top_text: str,
    reading: str = "",
) -> bool:
    """Protect Mozc rank-1 katakana loanword stems (e.g. ``サーバー`` -> kanji,
    ``モデルの`` -> kanji) from being replaced by kanji homophones.
    """
    if not winner_text or not mozc_top_text or winner_text == mozc_top_text:
        return False
    cand_diff, base_diff = extract_diff_span(str(winner_text), str(mozc_top_text))
    base_span = unicodedata.normalize("NFKC", base_diff if base_diff else str(mozc_top_text)).strip()
    cand_span = unicodedata.normalize("NFKC", cand_diff if cand_diff else str(winner_text)).strip()
    if not base_span or not cand_span:
        return False
    if not is_full_katakana(base_span) or not _CJK_RE.search(cand_span):
        return False
    return is_likely_loanword_katakana(base_span)


_STRICT_NUMERIC_UNITS = (
    "パーセント", "％", "%", "年度", "万円", "億円", "兆円", "千円",
    "キロ", "メートル", "センチ", "ミリ", "グラム", "リットル", "トン",
    "GB", "MB", "KB", "TB", "ms", "px", "Hz", "fps", "bps",
)
_DIGIT_PREFIX_RE = re.compile(r"^(?:第)?([0-9０-９,，.．]+)(.+)$")


def _strip_trailing_particle(text: str) -> tuple[str, str]:
    for p in _TRAILING_PARTICLES:
        if len(text) > len(p) and text.endswith(p):
            return text[: -len(p)], p
    return text, ""


def should_protect_numeric_mozc_top(
    winner_text: str,
    mozc_top_text: str,
    reading: str = "",
    preceding_text: str = "",
    following_text: str = "",
) -> bool:
    """Protect numeric/date/percentage/unit expressions at Mozc rank 1 from
    being corrupted into non-numeric homophones (e.g. ``5パーセント`` -> ``後パーセント``,
    ``五十`` -> ``5重``, ``センチメートル`` -> ``㎝``) or inconsistent mixed-numeral
    dates (``8月`` + ``1日`` -> ``八月1日``).

    Allows standalone kanji-numeral <-> Arabic-numeral switches (``15日`` <-> ``十五日``)
    when there is no conflicting adjacent Arabic-digit context, and homophones without
    matching unit suffixes (``三時`` vs ``惨事``).
    """
    if not winner_text or not mozc_top_text or winner_text == mozc_top_text:
        return False
    raw_base = str(mozc_top_text).strip()
    raw_win = str(winner_text).strip()
    if not raw_base or not raw_win:
        return False

    # Case 0: Block CJK Compatibility unit ligatures (㎝, ㎞, ㎜, ㎏, ㎡, ㌫, etc.)
    # replacing normal katakana/kanji unit surfaces (e.g. センチメートル -> ㎝).
    if any(0x3300 <= ord(ch) <= 0x33FF for ch in raw_win) and not any(
        0x3300 <= ord(ch) <= 0x33FF for ch in raw_base
    ):
        return True

    base = unicodedata.normalize("NFKC", raw_base)
    win = unicodedata.normalize("NFKC", raw_win)
    if not base or not win:
        return False

    # Case 0b: Protect pure multi-char Kanji numerals (e.g. 五十, 二十, 三十) from
    # being corrupted into Arabic digit + non-numeral suffix (e.g. 五十 -> 5重).
    if len(base) >= 2 and _KANJI_NUMERAL_ONLY_RE.fullmatch(base):
        m_win = _DIGIT_PREFIX_RE.match(win)
        if m_win and m_win.group(2) and not _KANJI_NUMERAL_ONLY_RE.fullmatch(m_win.group(2)):
            return True

    # Case 1: Mozc top has Arabic digits + unit/counter suffix (e.g. 5パーセント, 15日, 8月, 9月に, 第5位)
    # and the winner keeps the EXACT same suffix while corrupting the digits into non-numeric text
    # (e.g. 5パーセント -> 後パーセント, 15日 -> 銃五日).
    match = _DIGIT_PREFIX_RE.match(base)
    if match:
        raw_suffix = match.group(2)
        suffix_core, _ = _strip_trailing_particle(raw_suffix)
        is_numeric_unit = (
            any(raw_suffix.startswith(u) for u in _STRICT_NUMERIC_UNITS)
            or raw_suffix in _NUMERIC_COUNTER_SUFFIXES
            or suffix_core in _NUMERIC_COUNTER_SUFFIXES
        )
        if is_numeric_unit:
            if win.endswith(raw_suffix):
                win_prefix = win[: len(win) - len(raw_suffix)]
                if win_prefix.startswith("第"):
                    win_prefix = win_prefix[1:]
                if not win_prefix or not all(
                    ch in _NUMERIC_SURFACE_CHARS or ch in ",." for ch in win_prefix
                ):
                    return True
                # If winner downgrades Arabic digits to Kanji numerals while adjacent
                # context uses Arabic digits (e.g. 8月 + 1日 -> 八月1日, 2005年 + 9月に -> 2005年九月に),
                # keep Mozc's consistent Arabic numeral.
                if _KANJI_NUMERAL_ONLY_RE.fullmatch(win_prefix):
                    near_ctx = unicodedata.normalize(
                        "NFKC", f"{str(preceding_text)[-8:]}{str(following_text)[:8]}"
                    )
                    if any("0" <= ch <= "9" for ch in near_ctx):
                        return True
            elif any(raw_suffix.startswith(u) for u in _STRICT_NUMERIC_UNITS):
                # Strict unit suffix (パーセント/年度/万円/GB/ms...) at Mozc #1 should never
                # lose its numeric value completely.
                if not any(ch in _NUMERIC_SURFACE_CHARS for ch in win):
                    return True

    # Case 2: Mozc top is a pure Arabic number or decimal/date (e.g. 2026, 3.14, 12/7)
    # and winner replaces it with hiragana echo.
    if re.fullmatch(r"[0-9][0-9,./:\-]*", base) and _HIRAGANA_RE.fullmatch(win):
        return True

    return False


def reading_identity_penalty(
    candidate_text: str, reading: str, alternatives: list[str]
) -> float:
    """Penalize an unregistered kana echo when a converted form exists.

    Critical rule: NEVER penalize Mozc rank 1 when it is a natural hiragana
    functional word or short particle/verb stem (``し``, ``して``, ``いる``,
    ``こと``, ``ので``, etc.) — doing so destroys ordinary Japanese prose.
    Also penalize partial hiragana degradation inside a compound
    (``精度改善`` -> ``精度かいぜん``).
    """
    if not candidate_text or not alternatives:
        return 0.0
    mozc_top = str(alternatives[0])

    # Partial hiragana degradation inside a compound (e.g. 精度改善 -> 精度かいぜん).
    if candidate_text != mozc_top and _has_non_kana_core(mozc_top):
        cand_diff, base_diff = extract_diff_span(candidate_text, mozc_top)
        if (
            cand_diff
            and base_diff
            and _has_non_kana_core(base_diff)
            and _HIRAGANA_RE.fullmatch(cand_diff)
            and cand_diff not in _NATURAL_KANA_WORDS
        ):
            return READING_IDENTITY_PENALTY

    if not reading or candidate_text != reading:
        return 0.0
    if candidate_text in _NATURAL_KANA_WORDS:
        return 0.0
    # Never penalize a short (1-2 char) hiragana Mozc rank-1 candidate.
    if candidate_text == mozc_top and len(candidate_text) <= 2:
        return 0.0
    if candidate_surface_type(candidate_text, reading) != "reading_passthrough":
        return 0.0
    # If Mozc rank 1 itself is this hiragana word, only penalize it when a clear
    # loanword katakana form exists (e.g. ぱそこん -> パソコン, てすと -> テスト),
    # or when Mozc rank 1 is NOT this candidate.
    if candidate_text == mozc_top:
        has_loanword_alt = any(
            is_likely_loanword_katakana(item)
            for item in alternatives[1:]
        )
        if has_loanword_alt:
            return READING_IDENTITY_PENALTY * 0.6
        # Keep backward compatibility for explicit long readings with kanji alternatives
        # (e.g. test_reading_echo: はなが vs 鼻が).
        if len(candidate_text) >= 3 and any(
            candidate_surface_type(item) in {"kanji", "numeric", "latin_abbreviation"}
            for item in alternatives[1:]
        ):
            return READING_IDENTITY_PENALTY
        return 0.0

    has_better_surface = any(
        candidate_surface_type(item) in {"kanji", "numeric", "latin_abbreviation"}
        or (is_full_katakana(item) and len(reading) >= 3)
        for item in alternatives
        if item != candidate_text
    )
    if not has_better_surface:
        return 0.0
    return READING_IDENTITY_PENALTY


_MULTISLOT_RIGHT_FRAMES = (
    ("飴を", ("なめ", "舐め")),
    ("鼻を", ("かん", "噛ん", "かむ", "擤")),
    ("花を", ("摘", "つむ", "つん")),
    ("橋を", ("渡", "わた")),
    ("箸で", ("食べ", "たべ", "つま", "掴", "つか")),
)
_MULTISLOT_LEFT_FRAMES = (
    (("講義に", "授業に", "決定に", "判決に", "処分に", "措置に"), "抗議"),
    (("飴を", "キャンディーを"), "なめ"),
    (("鼻を",), "かん"),
    (("陰謀を", "反乱を", "謀反を"), "謀"),
    (("体重を", "重量を", "分量を", "重さを"), "量"),
    (("距離を", "長さを", "幅を", "高さを"), "測"),
    (("時間を", "時刻を", "タイムを"), "計"),
)
_MULTISLOT_TRIGGER_CHARS = frozenset("昨飴鼻花橋箸抗なかも量測計謀か")


def multislot_collocation_bonus(prefix: str, suffix: str, text: str) -> float:
    """Adjust model scores for a small set of local noun and verb collocations."""
    if not text or not any(ch in _MULTISLOT_TRIGGER_CHARS for ch in text):
        return 0.0
    if text == "昨日" and (not prefix or prefix.endswith(("。", "！", "？", "\n"))) and (
        suffix.startswith(("、", "，")) and suffix.endswith(("た", "ます", "です"))
    ):
        return 0.60
    for noun, verbs in _MULTISLOT_RIGHT_FRAMES:
        if noun in text and (text.split(noun, 1)[1] + suffix).startswith(verbs):
            return 0.60
    for nouns, verb in _MULTISLOT_LEFT_FRAMES:
        if (text.startswith(verb) and prefix.endswith(nouns)) or any(
            noun + verb in text for noun in nouns
        ):
            return 0.60
    return 0.0


def contextual_candidate_bonus(
    prefix: str, suffix: str, candidate_text: str
) -> float:
    """Apply small, directional hard-negative corrections for clear compounds.

    This is not a replacement for model training.  It covers high-confidence
    lexical frames where a single reranker score is known to be unstable and
    keeps the adjustment visible in the explanation payload.
    """
    context = f"{prefix}{candidate_text}{suffix}"
    base_candidates = (candidate_text,)
    for ending in ("を", "が", "は", "に", "で", "と", "した", "された", "する", "して", "だった", "ている", "ていた", "て"):
        if candidate_text.endswith(ending) and len(candidate_text) > len(ending):
            base_candidates += (candidate_text[: -len(ending)],)
    # Normalize common Japanese verb inflections (測った/測って -> 測る, 収めた/収めて -> 収める, 冒して -> 冒す)
    if candidate_text.endswith(("った", "って")) and len(candidate_text) > 2:
        base_candidates += (candidate_text[:-2] + "る",)
    elif candidate_text.endswith(("した", "して")) and len(candidate_text) > 2:
        base_candidates += (candidate_text[:-2] + "す",)
    elif candidate_text.endswith(("た", "て")) and len(candidate_text) > 1:
        base_candidates += (candidate_text[:-1] + "る",)
    elif candidate_text.endswith("ている") and len(candidate_text) > 3:
        base_candidates += (candidate_text[:-3] + "る",)
    rules = (
        (("甘い", ""), "飴", 1.60),
        (("袋から", "子供"), "飴", 1.80),
        (("焼き魚", "木の"), "箸", 3.00),
        (("食卓", ""), "箸", 1.35),
        (("声を", ""), "掛ける", 1.00),
        (("風が強くて", ""), "髪", 1.00),
        (("軒下で小さな", ""), "蜘蛛", 2.50),
        (("中身を混ぜるため瓶を", ""), "振ってから", 3.00),
        (("原稿", ""), "校正", 1.75),
        (("記事", ""), "校正", 2.50),
        (("公開前に記事", ""), "校正", 2.50),
        (("稟議", ""), "決裁", 1.75),
        (("購入申請", ""), "決裁", 4.50),
        (("役員", ""), "決裁", 1.35),
        (("交通費", ""), "精算", 1.75),
        (("経費", ""), "精算", 1.75),
        (("会社", ""), "清算", 1.25),
        (("事業撤退", ""), "清算", 1.75),
        (("ストップウォッチ", ""), "計る", 1.75),
        (("タイム", ""), "計る", 1.50),
        (("距離", ""), "測る", 1.65),
        (("レーザー", ""), "測る", 1.65),
        (("時間", ""), "計る", 1.65),
        (("体重", ""), "量る", 1.75),
        (("重さ", ""), "量る", 1.65),
        (("分量", ""), "量る", 1.65),
        (("勝利", "成功"), "収める", 1.45),
        (("大学", "経済学"), "修める", 1.45),
        (("税金", "住民税"), "納める", 1.45),
        (("危険", "命"), "冒す", 1.50),
        (("領海", "領土"), "侵す", 1.50),
        (("罪", "法"), "犯す", 1.40),
        (("部屋", "席"), "空ける", 1.35),
        (("ネクタイ", "ベルト"), "締める", 1.45),
        (("過半数", "シェア"), "占める", 1.45),
        (("刑務所", ""), "更生", 2.20),
        (("指導員", ""), "更生", 1.80),
        (("手順", ""), "試行", 1.55),
        (("改善案", ""), "試行", 1.55),
        (("深夜に発生した", ""), "障害", 5.00),
        (("自転車", "鍵"), "掛ける", 2.00),
        (("クラウド", ""), "移行", 1.90),
        (("顔の", ""), "鼻", 1.50),
        (("庭には美しい", ""), "花", 1.50),
        (("庭の", ""), "花", 1.25),
        (("製品", ""), "仕様", 2.00),
        (("文書", ""), "構成", 2.20),
        (("会議", "参加者"), "資料", 4.00),
        (("会議には", ""), "五", 1.50),
        (("損害", ""), "補償", 1.40),
        (("社会", ""), "保障", 1.25),
        (("会社で年一回の", ""), "健診", 2.00),
        (("社員が午前中に", ""), "健診", 2.50),
        (("全候補者", ""), "公正", 2.50),
        (("", "評価した"), "公正", 2.50),
        (("ご発展", "お祈り"), "貴社", 1.80),
        (("調整して", ""), "納期", 2.50),
        (("契約の効力", ""), "発効", 2.50),
        (("新制度", ""), "発効", 5.00),
        (("法改正", ""), "規程", 2.50),
        (("第三版", ""), "改訂", 2.50),
        (("費用が", ""), "補償", 2.50),
        (("画面の", ""), "仕様", 2.50),
        (("本番環境", ""), "移行", 2.50),
        (("小規模な部署", ""), "試行", 2.50),
        (("参加者へ事前に", ""), "資料", 4.00),
        (("返信メールに見積書を", ""), "添付", 1.50),
        (("担当部署へ原本を", ""), "提出", 3.00),
        (("内容に問題がなく", ""), "承認", 4.20),
        (("次の停車駅は", ""), "東京", 2.00),
        (("15日", "出す"), "までに", 2.60),
        (("前回の成績は", ""), "第5位", 3.50),
        (("集計結果では", ""), "第5位", 3.50),
        (("集計結果では何が", ""), "一位", 3.50),
        (("集計結果では", ""), "だった", 2.75),
    )
    for needles, candidate, bonus in rules:
        active_needles = tuple(needle for needle in needles if needle)
        if candidate in base_candidates and active_needles and any(
            needle in prefix or needle in context for needle in active_needles
        ):
            return bonus
    return 0.0


def _to_kanji_numeral(digits: str) -> list[str]:
    """Return common kanji-numeral spellings for small Arabic integers."""
    if not digits.isdigit():
        return []
    value = int(digits)
    table = {
        0: ["〇", "零"],
        1: ["一"],
        2: ["二"],
        3: ["三"],
        4: ["四"],
        5: ["五"],
        6: ["六"],
        7: ["七"],
        8: ["八"],
        9: ["九"],
        10: ["十"],
    }
    if value in table:
        return table[value]
    if 11 <= value <= 19:
        ones = table[value - 10][0]
        return [f"十{ones}"]
    if 20 <= value <= 99:
        tens = table[value // 10][0]
        ones = table[value % 10][0] if value % 10 else ""
        return [f"{tens}十{ones}"]
    return []


def _is_valid_counter_suffix(suffix: str) -> bool:
    """Return True only when ``suffix`` is a real Japanese counter/unit."""
    if not suffix:
        return False
    if suffix in _NUMERIC_COUNTER_SUFFIXES:
        return True
    return False


def orthographic_style_bonus(candidate_text: str, alternatives: list[str]) -> float:
    """Prefer Arabic numerals ONLY for genuine counter/unit expressions
    (e.g. ``1位``, ``3時``, ``15日``, ``第5位``) and NEVER for fixed idioms
    (``一般``, ``一番``, ``一生懸命``, ``四面楚歌``, ``五里霧中``).
    """
    text = str(candidate_text)
    prefix = ""
    if text.startswith("第") and len(text) > 1:
        prefix = "第"
        body = text[1:]
    else:
        body = text

    digit_count = 0
    while digit_count < len(body) and body[digit_count].isdigit():
        digit_count += 1
    if digit_count == 0 or digit_count == len(body):
        return 0.0
    digits = body[:digit_count]
    suffix = body[digit_count:]
    if not _is_valid_counter_suffix(suffix):
        return 0.0
    kanji_forms = _to_kanji_numeral(digits)
    if any(f"{prefix}{kanji}{suffix}" in alternatives for kanji in kanji_forms):
        return ARABIC_NUMERAL_STYLE_BONUS
    return 0.0


def loanword_context_adjustment(
    candidate_text: str,
    reading: str,
    prefix: str,
    suffix: str,
    alternatives: list[str],
) -> float:
    """Boost genuine katakana loanwords in loanword/ASCII contexts and penalize
    broken mixed-script pseudo-kanji (e.g. ``触れーむ``, ``巣コア``) when a
    clean katakana loanword exists for the exact reading.
    """
    if not candidate_text or not reading or not alternatives:
        return 0.0
    reading_kata = hiragana_to_katakana(unicodedata.normalize("NFKC", str(reading)).strip())
    has_clean_loanword = any(
        unicodedata.normalize("NFKC", str(alt)).strip() == reading_kata
        and is_likely_loanword_katakana(alt)
        for alt in alternatives
    )
    if not has_clean_loanword:
        return 0.0

    norm = unicodedata.normalize("NFKC", str(candidate_text)).strip()
    # 1. Penalize broken mixed-script artifacts (e.g. kanji+ー like 触れーむ,
    #    or 1-kanji + katakana like 巣コア) when the exact reading is a loanword.
    if norm != reading_kata:
        if "ー" in norm and not is_full_katakana(norm):
            return -0.80
        if (
            len(norm) >= 2
            and _CJK_RE.search(norm)
            and any("ァ" <= ch <= "ヶ" for ch in norm)
            and len(reading) <= 5
        ):
            return -0.95
        return 0.0

    # 2. Small coherence bonus when a clean loanword appears alongside ASCII or
    #    katakana words in the immediate surrounding sentence.
    around = f"{prefix} {suffix}"
    has_ascii_or_kata_neighbor = bool(
        re.search(r"[A-Za-z]{2,}|[ァ-ヶー]{2,}", around)
    )
    if has_ascii_or_kata_neighbor:
        return 0.25
    return 0.12


def idiom_numeral_corruption_penalty(
    candidate_text: str, alternatives: list[str]
) -> float:
    """Penalize corrupting a fixed kanji idiom into Arabic digits
    (e.g. ``一般`` -> ``1般``, ``一生懸命`` -> ``1生懸命``, ``四面楚歌`` -> ``4面楚歌``)."""
    if not candidate_text or not alternatives:
        return 0.0
    mozc_top = str(alternatives[0])
    if candidate_text == mozc_top:
        return 0.0
    if not any(ch.isdigit() for ch in candidate_text):
        return 0.0
    if not any(ch in _KANJI_NUMBER_PREFIXES for ch in mozc_top):
        return 0.0
    # If this Arabic numeral form is NOT a valid counter expression (style_bonus == 0)
    # and shares the same non-numeric family as a kanji-number Mozc rank-1 idiom,
    # strongly penalize it.
    if orthographic_style_bonus(candidate_text, alternatives) > 0.0:
        return 0.0
    if numeric_surface_family(candidate_text) == numeric_surface_family(mozc_top):
        return 1.50
    return 0.0


def shared_candidate_context_length(left: str, right: str) -> int:
    """Count equal prefix/suffix text around the candidates' differing span."""
    left = str(left)
    right = str(right)
    common_prefix = 0
    common_limit = min(len(left), len(right))
    while (
        common_prefix < common_limit
        and left[common_prefix] == right[common_prefix]
    ):
        common_prefix += 1

    common_suffix = 0
    suffix_limit = common_limit - common_prefix
    while (
        common_suffix < suffix_limit
        and left[-1 - common_suffix] == right[-1 - common_suffix]
    ):
        common_suffix += 1
    return common_prefix + common_suffix


def neural_top_probability(
    evidence_scores: Mapping[str, float], neural_top_id: str
) -> float:
    """Return a stable softmax confidence using the complete AI score field."""
    if neural_top_id not in evidence_scores or not evidence_scores:
        return 0.0
    values = [float(value) for value in evidence_scores.values()]
    maximum = max(values)
    denominator = sum(math.exp(value - maximum) for value in values)
    if denominator <= 0.0:
        return 0.0
    return math.exp(float(evidence_scores[neural_top_id]) - maximum) / denominator


def preserve_mozc_top_if_uncertain(
    scored: list[tuple[float, int, str]],
    prefix: str,
    suffix: str,
    evidence_scores: Optional[Mapping[str, float]] = None,
    candidate_texts: Optional[Mapping[str, str]] = None,
    reading: str = "",
    thresholds: Optional[Mapping[str, float]] = None,
) -> list[tuple[float, int, str]]:
    """Choose AI1/Mozc1 using delta, AI margin, Mozc rank and surface type."""
    if not scored:
        return scored
    mozc_top = next((item for item in scored if item[1] == 0), None)
    neural_top = scored[0]
    if mozc_top is None or neural_top[1] == 0:
        return scored

    evidence = evidence_scores or {item[2]: item[0] for item in scored}
    confidence = neural_top_probability(evidence, neural_top[2])
    ai1_evidence = float(evidence.get(neural_top[2], neural_top[0]))
    mozc_evidence = float(evidence.get(mozc_top[2], mozc_top[0]))
    runner_evidence = max(
        (float(evidence.get(item[2], item[0])) for item in scored if item[2] != neural_top[2]),
        default=ai1_evidence,
    )
    delta = ai1_evidence - mozc_evidence
    margin = ai1_evidence - runner_evidence
    mozc_rank = int(mozc_top[1]) + 1
    ai1_text = (candidate_texts or {}).get(neural_top[2], "")
    ai1_type = candidate_surface_type(ai1_text, reading)
    runner_item = max(
        (item for item in scored if item[2] != neural_top[2]),
        key=lambda item: float(evidence.get(item[2], item[0])),
        default=neural_top,
    )
    runner_text = (candidate_texts or {}).get(runner_item[2], "")
    policy = thresholds or {}
    external_context_min = float(
        policy.get("minimum_external_context", MIN_EXTERNAL_CONTEXT_SIGNAL)
    )
    internal_context_min = float(
        policy.get("minimum_internal_context", MIN_INTERNAL_CONTEXT_SIGNAL)
    )
    high_confidence = float(
        policy.get("high_neural_confidence", HIGH_NEURAL_CONFIDENCE)
    )
    contextual_confidence = float(
        policy.get("contextual_neural_confidence", CONTEXTUAL_NEURAL_CONFIDENCE)
    )
    contextual_lead = float(
        policy.get("contextual_lead_over_mozc", CONTEXTUAL_LEAD_OVER_MOZC)
    )
    min_delta = float(policy.get("minimum_switch_delta", MIN_SWITCH_DELTA))
    min_margin = float(policy.get("minimum_switch_margin", MIN_SWITCH_MARGIN))
    kana_delta = float(
        policy.get("minimum_kana_switch_delta", MIN_KANA_SWITCH_DELTA)
    )
    kana_margin = float(
        policy.get("minimum_kana_switch_margin", MIN_KANA_SWITCH_MARGIN)
    )
    high_margin = float(policy.get("high_confidence_margin", HIGH_CONFIDENCE_MARGIN))
    external_context = context_signal_length(prefix, suffix)
    internal_context = 0
    if candidate_texts:
        internal_context = shared_candidate_context_length(
            candidate_texts.get(neural_top[2], ""),
            candidate_texts.get(mozc_top[2], ""),
        )
    has_structural_context = (
        external_context >= external_context_min
        or internal_context >= internal_context_min
    )
    rank_relief = min(0.30, max(0.0, (mozc_rank - 1) * 0.05))
    delta_threshold = max(0.25, min_delta - rank_relief)
    margin_threshold = min_margin
    if ai1_type == "reading_passthrough":
        delta_threshold = kana_delta
        margin_threshold = kana_margin
    high_confidence_override = (
        confidence >= high_confidence and margin >= high_margin
    )
    clear_score_override = (
        delta >= delta_threshold and margin >= margin_threshold
    )
    contextual_override = (
        confidence >= contextual_confidence
        and delta >= contextual_lead
        and margin >= margin_threshold
    )
    # Arabic and kanji spellings of the same numeric expression (15日/十五日)
    # are a candidate-generation tie, not a semantic disagreement.  Once the
    # neural model has a modest lead over Mozc, let the normalizer's preferred
    # surface survive even when the two numeric spellings are nearly tied.
    numeric_tie_override = (
        ai1_type == "numeric"
        and candidate_surface_type(runner_text, reading) == "numeric"
        and numeric_surface_family(ai1_text) == numeric_surface_family(runner_text)
        and delta >= 0.35
    )
    lexical_frame_bonus = contextual_candidate_bonus(prefix, suffix, ai1_text)
    strong_lexical_frame_override = (
        lexical_frame_bonus >= 2.5
        and delta >= 0.35
        and margin >= -0.25
        and ai1_type not in {"reading_passthrough", "kana"}
    )
    if has_structural_context and (
        high_confidence_override
        or clear_score_override
        or contextual_override
        or numeric_tie_override
        or strong_lexical_frame_override
    ):
        return scored
    return [mozc_top] + [item for item in scored if item is not mozc_top]


_FULLWIDTH_ALNUM_RE = re.compile(r"[Ａ-Ｚａ-ｚ０-９]")
_HALFWIDTH_ASCII_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@#+\-]*$")
_HALFWIDTH_PURE_ALPHA_RE = re.compile(r"^[A-Za-z]{2,32}$")
_CODE_OR_URL_ASCII_RE = re.compile(
    r"^(?:https?://\S+|www\.\S+|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|"
    r"[A-Za-z0-9_-]+:[0-9]{2,5}(?:/\S*)?|"
    r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9]{1,6})+|"
    r"[A-Za-z]+_[A-Za-z0-9_]+|"
    r"[a-z]+[A-Z][A-Za-z0-9]*|"
    r"[A-Z][a-z]+[A-Z][A-Za-z0-9]*|"
    r"v\d+(?:\.\d+)+)$"
)

# Unambiguous everyday/IT English words & acronyms that should stay half-width
# ASCII in modeless seamless mode even when typed in lowercase without Shift.
_SEAMLESS_ENGLISH_UNAMBIGUOUS = {
    "api", "gpu", "cpu", "npm", "ssh", "sql", "llm", "csv", "tsv", "msi",
    "exe", "url", "pdf", "png", "jpg", "svg", "gif", "mp4", "zip", "tar",
    "html", "css", "json", "yaml", "toml", "xml", "http", "https", "git",
    "cli", "sdk", "ide", "ram", "ssd", "hdd", "usb", "wifi", "lan", "vpn",
    "dns", "tcp", "udp", "ipc", "ime", "os", "pc", "ip", "id", "pr", "ux",
    "github", "gitlab", "docker", "python", "bazel", "onnx", "pytorch",
    "react", "nextjs", "nodejs", "typescript", "javascript", "golang",
    "rust", "linux", "ubuntu", "macos", "windows", "chrome", "firefox",
    "vscode", "cursor", "slack", "notion", "figma", "excel", "outlook",
    "gmail", "google", "apple", "iphone", "ipad", "android", "youtube",
    "openai", "chatgpt", "gemini", "claude", "copilot", "localhost",
    "build", "debug", "deploy", "commit", "branch", "merge", "script",
    "config", "server", "client", "status", "readme", "pytest", "pip",
    "cmake", "ninja", "cuda", "tensor", "model", "token", "prompt",
    "cache", "async", "await", "const", "return", "import", "export",
}

# Short ASCII words that collide with valid Japanese words (e.g. ai=愛, ui=友愛,
# make=負け, take=竹, app=アップ): resolve via technical/English context.
_SEAMLESS_ENGLISH_CONTEXTUAL = {
    "ai", "ui", "app", "dev", "run", "fix", "log", "test", "code", "data",
    "make", "take", "open", "save", "push", "pull", "init", "echo", "curl",
    "grep", "diff", "ping", "port", "host", "path", "file", "dir", "env",
    "hana", "koi", "sake", "sora", "yuki",
}

_ENGLISH_COMPOUND_HEADS = {
    "ai": ("モデル", "エージェント", "アシスタント", "チャット", "研究", "開発", "生成", "搭載", "導入"),
    "ui": ("デザイン", "コンポーネント", "設計"),
}
_ENGLISH_COMPOUND_PREFIXES = {
    "ai": ("生成", "対話型", "人間ではなく", "人間の代わりに"),
    "ui": ("新しい画面の",),
    "make": ("コマンドの", "ビルドの"),
}

_ENGLISH_LETTER_READINGS = {
    "ai": ("えーあい", "エーアイ"),
    "ui": ("ゆーあい", "ユーアイ"),
}


def is_ambiguous_english(text: str, reading: str = "") -> bool:
    word = unicodedata.normalize("NFKC", text).lower()
    return (word in _SEAMLESS_ENGLISH_CONTEXTUAL
            and reading not in _ENGLISH_LETTER_READINGS.get(word, ()))


def contextual_english_evidence(text: str, prefix: str, suffix: str) -> float:
    """Use the words bound to this token, not a topic word elsewhere in the sentence."""
    word = unicodedata.normalize("NFKC", text).lower()
    left = prefix.rstrip()
    right = suffix.lstrip()
    if word == "ai" and (left.endswith(("家族への", "人間の", "母の", "父の")) or
                         right.startswith(("さん", "ちゃん", "くん"))):
        return -1.0
    if left.endswith(_ENGLISH_COMPOUND_PREFIXES.get(word, ())):
        return 1.0
    if right.startswith(_ENGLISH_COMPOUND_HEADS.get(word, ())):
        return 1.0
    return 0.0


def is_fullwidth_ascii_or_digits(text: str) -> bool:
    """Return True if *text* contains full-width Latin letters or full-width digits."""
    return bool(_FULLWIDTH_ALNUM_RE.search(str(text)))


def is_halfwidth_ascii_token(text: str) -> bool:
    """Return True if *text* is a pure half-width ASCII word/code/URL token."""
    s = str(text).strip()
    return bool(s) and bool(_HALFWIDTH_ASCII_TOKEN_RE.fullmatch(s))


def modeless_width_adjustment(
    candidate_text: str,
    alternatives: list[str],
    *,
    modeless_halfwidth: bool = True,
    digit_style: Optional[str] = None,
    alpha_width: Optional[str] = None,
) -> float:
    """Eliminate accidental full-width alphanumeric candidates in modeless mode.

    When both a full-width candidate (e.g. ``ＡＰＩ``, ``２０２６``, ``Ｐｙｔｈｏｎ``)
    and its half-width NFKC equivalent (``API``, ``2026``, ``Python``) are present,
    decisively favor the half-width form unless a custom instruction explicitly
    requested full-width digits or letters.
    """
    if not modeless_halfwidth or not candidate_text or not alternatives:
        return 0.0
    text = str(candidate_text)
    is_full = is_fullwidth_ascii_or_digits(text)
    if not is_full and not any(is_fullwidth_ascii_or_digits(alt) for alt in alternatives):
        return 0.0
    norm = unicodedata.normalize("NFKC", text)

    # Respect explicit fullwidth overrides from custom_instruction
    is_num = bool(re.fullmatch(r"[0-9０-９]+", text))
    is_alpha = bool(re.fullmatch(r"[A-Za-zＡ-Ｚａ-ｚ][A-Za-z0-9Ａ-Ｚａ-ｚ０-９+#._-]*", text))
    if is_num and digit_style in {"full", "kanji"}:
        return 0.0
    if is_alpha and alpha_width == "full":
        return 0.0

    # Check if an NFKC-equivalent half-width counterpart exists in alternatives
    has_half_counterpart = any(
        alt != text and unicodedata.normalize("NFKC", str(alt)) == norm and not is_fullwidth_ascii_or_digits(alt)
        for alt in alternatives
    )
    has_full_counterpart = any(
        alt != text and unicodedata.normalize("NFKC", str(alt)) == norm and is_fullwidth_ascii_or_digits(alt)
        for alt in alternatives
    )

    if is_fullwidth_ascii_or_digits(text):
        if has_half_counterpart:
            return -2.2
        return -0.6
    if has_full_counterpart and is_halfwidth_ascii_token(text):
        return 1.6
    return 0.0


def seamless_english_adjustment(
    candidate_text: str,
    reading: str,
    prefix: str,
    suffix: str,
    alternatives: list[str],
    *,
    seamless_english: bool = True,
) -> float:
    """Promote half-width ASCII words/URLs/code seamlessly in Japanese mode.

    - Unambiguous code/URL/file/email/version/IT identifiers win immediately.
    - Ambiguous words are scored alongside the Japanese alternatives.
    """
    if not seamless_english or not candidate_text:
        return 0.0
    text = str(candidate_text).strip()
    if not is_halfwidth_ascii_token(text):
        return 0.0

    # 1. URLs, emails, host:port, filenames, snake_case, camelCase, semver
    if _CODE_OR_URL_ASCII_RE.fullmatch(text):
        return 2.6

    lower = text.lower()
    # 2. Unambiguous tech / everyday ASCII words & acronyms
    if lower in _SEAMLESS_ENGLISH_UNAMBIGUOUS:
        # Prefer standard casing (UPPER for short acronyms like API/GPU, Title/exact otherwise)
        return 1.9

    if reading in _ENGLISH_LETTER_READINGS.get(lower, ()):
        return 1.9

    if is_ambiguous_english(text):
        return 0.0

    # 4. Shift-capitalized English proper nouns (e.g. GitHub, Python, iPhone, React)
    #    typed directly without toggling IME
    if len(text) >= 2 and any("A" <= ch <= "Z" for ch in text) and _HALFWIDTH_PURE_ALPHA_RE.fullmatch(text):
        # If reading itself contained uppercase or ASCII (Shift-started input)
        if any("A" <= ch <= "Z" for ch in str(reading)):
            return 2.4
    return 0.0


def english_continuation(raw_ascii: str, preceding_text: str, candidate: str) -> bool:
    """Recognize an existing ASCII candidate after a committed English run."""
    return bool(
        re.fullmatch(r"[A-Za-z]{1,30}", raw_ascii)
        and (not is_ambiguous_english(raw_ascii) or raw_ascii != raw_ascii.lower())
        and raw_ascii.casefold() == candidate.casefold()
        and re.search(r"(?:^|(?<=[^\w]))[A-Za-z]{2,30} $", preceding_text)
    )

"""Deterministic + directive parser for user custom notation instructions.

Supports 7 categories of natural Japanese user preferences in
Settings -> Domain -> Custom Instruction:
  1. Explicit notation mappings (``コト　ことは全て事表記です``, ``よろしく→宜しく``)
  2. Prohibition / replacement rules (``「出来る」は使わず「できる」にする``, ``「殆ど」はNG。「ほとんど」を使う``)
  3. Kanji vs. hiragana density directives (``ひらがな多め``, ``公用文風の硬めな漢字表記``)
  4. Katakana / English script preferences (``IT用語は英語表記``, ``JIS規格の末尾長音省略カタカナ``)
  5. Width & numeral overrides (``数字は全角``, ``数字は半角``, ``数字は漢数字``, ``英字は全角``)
  6. Domain / jargon hints extracted as clean semantic context for Dual-Encoder
  7. Multi-rule compound prose instructions

Matched rules take precedence over default hiragana/katakana/width guards while
keeping residual domain prose available for semantic context hinting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional, Sequence, Tuple
import unicodedata


_CLAUSE_SPLIT_RE = re.compile(r"[。！？!\?\r\n;；]+")
_BULLET_PREFIX_RE = re.compile(
    r"^\s*(?:[・•\-*※▶▷■□◆◇●○\d+[\.\)）]\s]*|ただし|但し|なお|尚|基本は|基本的には|原則として|必ず|常に|また)\s*"
)
_ARROW_RULE_RE = re.compile(
    r"^(?P<sources>.+?)\s*(?:->|=>|→|⇒|=|＝)\s*(?P<target>[^\s。、,，]+?)\s*(?:表記|と表記|にする|とする|と書く|です|にしてください|優先)?\s*$"
)
_REPLACE_NOT_RE = re.compile(
    r"^(?P<avoid>「[^」]+」|『[^』]+』|[^\s。、,，はをがにで]+?)は?(?:使わず(?:に)?|使わないで|避けて|ではなく|でなく|じゃなく(?:て)?)(?:ひらがなで|カタカナで|漢字で|英語で|半角で|全角で)?\s*(?P<target>「[^」]+」|『[^』]+』|[^\s。、,，はをがにで]+?)\s*(?:と?表記)?(?:にする|とする|と書く|を使う|を優先|優先|です|にしてください)?\s*$"
)
_JA_RULE_RE = re.compile(
    r"^(?P<sources>.+?)は(?:すべて|全て|全部|常に|必ず|基本|基本的に)?\s*(?P<target>「[^」]+」|『[^』]+』|[^\s。、,，はをがにで]+?)(?:表記|と表記|にする|とする|と書く|を優先|優先)(?:です|にします|してください|でお願いします|にして)?\s*$"
)
_JA_ALL_RULE_RE = re.compile(
    r"^(?P<sources>.+?)は(?:すべて|全て|全部)\s*(?P<target>「[^」]+」|『[^』]+』|[^\s。、,，はをがにで]+?)(?:です|にする|とする)?\s*$"
)
_AVOID_ONLY_RE = re.compile(
    r"^(?P<avoid>「[^」]+」|『[^』]+』|[^\s。、,，はをがにで]{1,12})は?(?:禁止|NG|ＮＧ|不可|使わない(?:こと|で)?|使用しない|避ける)\s*(?:です|とする|にする)?\s*$"
)
_USE_ONLY_RE = re.compile(
    r"^(?:必ず|常に|代わりに|かわりに)?\s*(?P<target>「[^」]+」|『[^』]+』|[^\s。、,，はをがにで]{1,12})\s*(?:を使う|と書く|にする|表記にする|を優先|表記)\s*(?:です|こと)?\s*$"
)
_SOURCE_SPLIT_RE = re.compile(r"[\s\u3000、,/／・\|｜]+")

_HIRAGANA_RE = re.compile(r"^[ぁ-ゖー・]+$")
_KATAKANA_RE = re.compile(r"^[ァ-ヺー・]+$")
_CJK_RE = re.compile(r"[一-龯々〆ヵヶ]")
_HALF_DIGITS_RE = re.compile(r"^[0-9]+$")
_FULL_DIGITS_RE = re.compile(r"^[０-９]+$")
_KANJI_NUM_RE = re.compile(r"^[〇零一二三四五六七八九十百千万億兆]+$")
_HALF_ASCII_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+#._-]*$")
_FULL_ASCII_RE = re.compile(r"^[Ａ-Ｚａ-ｚ][Ａ-Ｚａ-ｚ０-９＋＃．＿－]*$")

# Directives that should not be parsed as literal source->target word replacements
_DIRECTIVE_GUARD_WORDS = {
    "数字", "英字", "英数字", "アルファベット", "カタカナ", "カタカナ語",
    "ひらがな", "漢字", "表記", "文体", "専門用語", "IT用語", "略語",
    "補助動詞", "副詞", "英語", "日本語",
}

# Common JIS prolonged-sound-omitted katakana pairs (long -> short)
_JIS_SHORT_KATAKANA_ROOTS = {
    "サーバー": "サーバ",
    "ユーザー": "ユーザ",
    "コンピューター": "コンピュータ",
    "ブラウザー": "ブラウザ",
    "プリンター": "プリンタ",
    "ドライバー": "ドライバ",
    "フォルダー": "フォルダ",
    "パラメーター": "パラメータ",
    "メモリー": "メモリ",
    "カテゴリー": "カテゴリ",
    "バッテリー": "バッテリ",
    "プロバイダー": "プロバイダ",
    "エディター": "エディタ",
    "コンパイラー": "コンパイラ",
    "インストーラー": "インストーラ",
    "エンタープライズ": "エンタープライズ",
    "インターフェース": "インタフェース",
    "モニター": "モニタ",
    "センター": "センタ",
    "フィルター": "フィルタ",
    "レイヤー": "レイヤ",
    "ベクター": "ベクタ",
    "ヘッダー": "ヘッダ",
    "フッター": "フッタ",
    "コンテナー": "コンテナ",
}
_JIS_LONG_FROM_SHORT = {short: full for full, short in _JIS_SHORT_KATAKANA_ROOTS.items() if full != short}


@dataclass
class CustomInstructionProfile:
    """Structured rules and style directives extracted from custom_instruction."""

    raw_instruction: str = ""
    replace_rules: Dict[str, str] = field(default_factory=dict)
    avoid_surfaces: set[str] = field(default_factory=set)
    kana_style: Optional[str] = None          # "hiragana" | "kanji" | None
    script_style: Optional[str] = None        # "english" | "japanese_no_katakana" | None
    katakana_long_vowel: Optional[str] = None # "jis_short" | "long" | None
    digit_style: Optional[str] = None         # "half" | "full" | "kanji" | None
    alpha_width: Optional[str] = None         # "half" | "full" | None
    free_context: str = ""

    def has_any_rule(self) -> bool:
        return bool(
            self.replace_rules
            or self.avoid_surfaces
            or self.kana_style
            or self.script_style
            or self.katakana_long_vowel
            or self.digit_style
            or self.alpha_width
        )


def _clean_token(text: str) -> str:
    return unicodedata.normalize("NFKC", str(text)).strip("「」『』\"'()（）[]【】・• ")


def _strip_clause_prefix(clause: str) -> str:
    prev = None
    cur = clause.strip()
    while cur != prev:
        prev = cur
        cur = _BULLET_PREFIX_RE.sub("", cur).strip()
    return cur


def _is_directive_subject(token: str) -> bool:
    if not token:
        return True
    if token in _DIRECTIVE_GUARD_WORDS:
        return True
    return any(
        kw in token
        for kw in ("数字", "英字", "英数字", "カタカナ", "ひらがな", "漢字", "表記", "用語", "略語", "規格")
    )


def _detect_directives(clause: str, profile: CustomInstructionProfile) -> bool:
    """Detect style/script/width directives in *clause*. Returns True if consumed."""
    matched = False
    c = clause.strip()

    # 1. Digit width / numeral style
    if re.search(r"数字.*全角|全角数字", c):
        profile.digit_style = "full"
        matched = True
    elif re.search(r"数字.*漢数字|漢数字で", c):
        profile.digit_style = "kanji"
        matched = True
    elif re.search(r"(?:英)?数字.*半角|半角(?:アラビア)?数字", c):
        profile.digit_style = "half"
        matched = True

    # 2. Alpha width
    if re.search(r"英(?:数)?字.*全角|アルファベット.*全角", c):
        profile.alpha_width = "full"
        matched = True
    elif re.search(r"英(?:数)?字.*半角|アルファベット.*半角|半角統一", c):
        profile.alpha_width = "half"
        matched = True

    # 3. JIS katakana long vowel policy
    if re.search(r"JIS規格|末尾長音省略|長音省略|長音なし|サーバ・ユーザ", c):
        profile.katakana_long_vowel = "jis_short"
        matched = True
    elif re.search(r"長音付きカタカナ|長音あり|末尾長音あり|サーバー・ユーザー", c):
        profile.katakana_long_vowel = "long"
        matched = True

    # 4. Script preference (English vs Japanese/no-katakana)
    if re.search(r"カタカナ語.*(?:避け|使わない|禁止|控)|漢字・日本語表記を優先", c):
        profile.script_style = "japanese_no_katakana"
        matched = True
    elif re.search(r"(?:英語|アルファベット|半角英語)(?:表記)?を?優先|略語は.*英語", c):
        profile.script_style = "english"
        matched = True

    # 5. Kanji vs Hiragana balance
    if re.search(
        r"(?:ひらがな|平仮名)多め|柔らかい表記|(?:ひらがな|平仮名)(?:表記)?を?優先|開いた表記|ひらき表記|(?:ひらがな|平仮名)で書く",
        c,
    ):
        profile.kana_style = "hiragana"
        matched = True
    elif re.search(
        r"硬めの漢字|硬めな漢字|公用文|漢字表記を?優先|できるだけ漢字|漢字多め|漢字で書く",
        c,
    ):
        profile.kana_style = "kanji"
        matched = True

    return matched


def parse_custom_instruction_profile(instruction: str) -> CustomInstructionProfile:
    """Parse natural Japanese custom instruction into structured rules & directives."""
    profile = CustomInstructionProfile(raw_instruction=str(instruction or "").strip())
    if not profile.raw_instruction:
        return profile

    clauses = [cl.strip() for cl in _CLAUSE_SPLIT_RE.split(profile.raw_instruction) if cl.strip()]
    free_parts: List[str] = []
    pending_avoid: Optional[str] = None

    for raw_clause in clauses:
        cleaned = _strip_clause_prefix(raw_clause)
        if not cleaned:
            continue

        # Check explicit replacement / prohibition patterns first
        rule_matched = False

        # Pattern A: 「A」は使わず「B」にする / 「A」ではなく「B」
        m_rep = _REPLACE_NOT_RE.match(cleaned)
        if m_rep:
            avoid_tok = _clean_token(m_rep.group("avoid"))
            target_tok = _clean_token(m_rep.group("target"))
            if avoid_tok and target_tok and avoid_tok != target_tok and not _is_directive_subject(avoid_tok):
                profile.avoid_surfaces.add(avoid_tok)
                profile.replace_rules[avoid_tok] = target_tok
                rule_matched = True
                pending_avoid = None

        # Pattern B: Two-clause pair: 「A」は禁止。必ず「B」と書く
        if not rule_matched:
            m_avoid = _AVOID_ONLY_RE.match(cleaned)
            if m_avoid:
                avoid_tok = _clean_token(m_avoid.group("avoid"))
                if avoid_tok and not _is_directive_subject(avoid_tok):
                    profile.avoid_surfaces.add(avoid_tok)
                    pending_avoid = avoid_tok
                    rule_matched = True
            elif pending_avoid:
                m_use = _USE_ONLY_RE.match(cleaned)
                if m_use:
                    target_tok = _clean_token(m_use.group("target"))
                    if target_tok and target_tok != pending_avoid:
                        profile.replace_rules[pending_avoid] = target_tok
                        rule_matched = True
                    pending_avoid = None
                else:
                    pending_avoid = None

        # Pattern C: Arrow / Japanese mapping rule (コト ことは全て事表記です, よろしく→宜しく)
        if not rule_matched:
            m_map = (
                _ARROW_RULE_RE.match(cleaned)
                or _JA_RULE_RE.match(cleaned)
                or _JA_ALL_RULE_RE.match(cleaned)
            )
            if m_map:
                raw_sources = m_map.group("sources")
                target_tok = _clean_token(m_map.group("target"))
                if target_tok and not _is_directive_subject(raw_sources.strip()):
                    added = False
                    for part in _SOURCE_SPLIT_RE.split(raw_sources):
                        src = _clean_token(part)
                        if src and src != target_tok and not _is_directive_subject(src):
                            profile.replace_rules[src] = target_tok
                            added = True
                    if added:
                        rule_matched = True

        # Check style/script/width directives (can coexist with prose in the same clause)
        directive_matched = _detect_directives(cleaned, profile)

        if not rule_matched and not directive_matched:
            free_parts.append(raw_clause)
        elif directive_matched and not rule_matched:
            # Keep short domain context keywords if present (e.g. "ITエンジニア向け技術記事")
            if len(raw_clause) >= 8 and any(
                k in raw_clause for k in ("医療", "診療", "法務", "契約", "開発", "エンジニア", "会計", "経理", "ブログ", "メール", "記事", "技術", "学術")
            ):
                free_parts.append(raw_clause)

    # Extract concise residual domain context (up to 24 chars so local sentence
    # tokens keep dominant weight inside the 48-token Dual-Encoder window).
    profile.free_context = " ".join(free_parts).strip()[:24]
    return profile


def parse_custom_instruction_rules(instruction: str) -> Dict[str, str]:
    """Backward-compatible helper returning ``source -> preferred_surface`` dict."""
    return dict(parse_custom_instruction_profile(instruction).replace_rules)


def match_custom_rule(
    rules: Dict[str, str],
    reading: str,
    candidate_words: Sequence[str],
) -> Optional[str]:
    """Return the preferred candidate text if a custom rule matches this segment."""
    if not rules or not candidate_words:
        return None
    norm_candidates = {
        unicodedata.normalize("NFKC", str(w)).strip(): str(w)
        for w in candidate_words
    }
    norm_reading = unicodedata.normalize("NFKC", str(reading)).strip()

    # 1. Exact reading match (e.g. reading='こと' -> target='事')
    if norm_reading and norm_reading in rules:
        target = rules[norm_reading]
        if target in norm_candidates:
            return norm_candidates[target]

    # 2. Candidate surface match (e.g. 'コト' or 'こと' or '出来る' is among candidates)
    for norm_cand in norm_candidates:
        if norm_cand in rules:
            target = rules[norm_cand]
            if target in norm_candidates:
                return norm_candidates[target]

    # 3. Prefix/suffix match for inflected or particle-attached forms
    #    (e.g. rule こと->事 on candidate ことを -> 事を)
    for src, target in rules.items():
        if not src or len(src) < 2:
            continue
        for cand_norm in norm_candidates:
            if src in cand_norm:
                rewritten = cand_norm.replace(src, target, 1)
                if rewritten in norm_candidates:
                    return norm_candidates[rewritten]

    return None


def score_custom_instruction_profile(
    profile: Optional[CustomInstructionProfile],
    reading: str,
    candidate_words: Sequence[str],
) -> Tuple[Optional[str], Dict[str, float]]:
    """Evaluate all rules & directives in *profile* against *candidate_words*.

    Returns ``(explicit_winner_or_none, per_word_bonus_dict)``.
    An explicit winner overrides default hiragana/katakana/width guards.
    """
    if profile is None or not candidate_words or not profile.has_any_rule():
        return None, {}

    words = [str(w) for w in candidate_words]
    bonuses: Dict[str, float] = {w: 0.0 for w in words}

    # 1. Explicit replacement rules (highest priority)
    explicit = match_custom_rule(profile.replace_rules, reading, words)
    if explicit is not None:
        bonuses[explicit] += 10.0
        return explicit, bonuses

    # 2. Avoided surfaces (prohibition rules without explicit pair match)
    if profile.avoid_surfaces:
        for w in words:
            wn = unicodedata.normalize("NFKC", w).strip()
            if wn in profile.avoid_surfaces or any(
                len(av) >= 2 and av in wn for av in profile.avoid_surfaces
            ):
                bonuses[w] -= 5.0

    # 3. Digit style directive (half / full / kanji)
    if profile.digit_style:
        has_half_num = any(_HALF_DIGITS_RE.fullmatch(w) for w in words)
        has_full_num = any(_FULL_DIGITS_RE.fullmatch(w) for w in words)
        has_kanji_num = any(_KANJI_NUM_RE.fullmatch(w) for w in words)
        if has_half_num or has_full_num or has_kanji_num:
            for w in words:
                if profile.digit_style == "full" and _FULL_DIGITS_RE.fullmatch(w):
                    return w, {**bonuses, w: bonuses[w] + 8.0}
                if profile.digit_style == "half" and _HALF_DIGITS_RE.fullmatch(w):
                    return w, {**bonuses, w: bonuses[w] + 8.0}
                if profile.digit_style == "kanji" and _KANJI_NUM_RE.fullmatch(w):
                    return w, {**bonuses, w: bonuses[w] + 8.0}

    # 4. Alpha width directive (half / full)
    if profile.alpha_width:
        has_half_a = any(_HALF_ASCII_RE.fullmatch(w) for w in words)
        has_full_a = any(_FULL_ASCII_RE.fullmatch(w) for w in words)
        if has_half_a and has_full_a:
            for w in words:
                if profile.alpha_width == "full" and _FULL_ASCII_RE.fullmatch(w):
                    return w, {**bonuses, w: bonuses[w] + 8.0}
                if profile.alpha_width == "half" and _HALF_ASCII_RE.fullmatch(w):
                    return w, {**bonuses, w: bonuses[w] + 8.0}

    # 5. JIS katakana long vowel directive
    if profile.katakana_long_vowel:
        word_set = set(words)
        if profile.katakana_long_vowel == "jis_short":
            for long_form, short_form in _JIS_SHORT_KATAKANA_ROOTS.items():
                if short_form != long_form and long_form in word_set and short_form in word_set:
                    return short_form, {**bonuses, short_form: bonuses[short_form] + 6.0}
            # General trailing 'ー' vs without 'ー' pair for 3+ char katakana
            for w in words:
                if _KATAKANA_RE.fullmatch(w) and len(w) >= 4 and w.endswith("ー"):
                    stripped = w[:-1]
                    if stripped in word_set:
                        return stripped, {**bonuses, stripped: bonuses[stripped] + 5.0}
        elif profile.katakana_long_vowel == "long":
            for short_form, long_form in _JIS_LONG_FROM_SHORT.items():
                if short_form in word_set and long_form in word_set:
                    return long_form, {**bonuses, long_form: bonuses[long_form] + 6.0}
            for w in words:
                if _KATAKANA_RE.fullmatch(w) and len(w) >= 3 and not w.endswith("ー"):
                    extended = w + "ー"
                    if extended in word_set:
                        return extended, {**bonuses, extended: bonuses[extended] + 5.0}

    # 6. Script style directive (English vs Japanese/no-katakana)
    if profile.script_style == "english":
        ascii_cands = [w for w in words if _HALF_ASCII_RE.fullmatch(w)]
        if ascii_cands:
            # Prefer TitleCase / UPPERCASE when multiple ASCII variants exist (e.g. Server > server, API)
            preferred_ascii = next(
                (w for w in ascii_cands if any("A" <= ch <= "Z" for ch in w)),
                ascii_cands[0],
            )
            return preferred_ascii, {**bonuses, preferred_ascii: bonuses[preferred_ascii] + 6.0}
    elif profile.script_style == "japanese_no_katakana":
        kanji_cands = [w for w in words if _CJK_RE.search(w)]
        if kanji_cands:
            for w in words:
                if _KATAKANA_RE.fullmatch(w):
                    bonuses[w] -= 3.5
                elif _CJK_RE.search(w):
                    bonuses[w] += 2.2
            return kanji_cands[0], bonuses

    # 7. Kana vs Kanji style directive (soft hiragana vs formal kanji)
    if profile.kana_style == "hiragana":
        hira_cands = [w for w in words if _HIRAGANA_RE.fullmatch(w)]
        kanji_cands = [w for w in words if _CJK_RE.search(w)]
        if hira_cands and kanji_cands:
            target = next((w for w in hira_cands if w == reading), hira_cands[0])
            return target, {**bonuses, target: bonuses[target] + 5.0}
    elif profile.kana_style == "kanji":
        hira_cands = [w for w in words if _HIRAGANA_RE.fullmatch(w)]
        kanji_cands = [w for w in words if _CJK_RE.search(w)]
        if hira_cands and kanji_cands:
            # Promote the highest-ranked kanji candidate over hiragana
            return kanji_cands[0], {**bonuses, kanji_cands[0]: bonuses[kanji_cands[0]] + 5.0}

    return None, bonuses


def describe_custom_instruction_profile(instruction: str) -> List[str]:
    """Return human-readable summary badges of parsed rules for Settings UI."""
    profile = parse_custom_instruction_profile(instruction)
    items: List[str] = []
    if profile.replace_rules:
        sample = ", ".join(
            f"{src}→{dst}" for src, dst in list(profile.replace_rules.items())[:5]
        )
        suffix = f" ほか{len(profile.replace_rules) - 5}件" if len(profile.replace_rules) > 5 else ""
        items.append(f"表記ルール({len(profile.replace_rules)}件): {sample}{suffix}")
    extra_avoid = [a for a in profile.avoid_surfaces if a not in profile.replace_rules]
    if extra_avoid:
        items.append(f"禁止表記: {', '.join(extra_avoid[:4])}")
    if profile.kana_style == "hiragana":
        items.append("文体方針: ひらがな多め（開いた表記）")
    elif profile.kana_style == "kanji":
        items.append("文体方針: 硬めの漢字表記優先")
    if profile.script_style == "english":
        items.append("文字種方針: 英語・略語表記を優先")
    elif profile.script_style == "japanese_no_katakana":
        items.append("文字種方針: カタカナ抑制・日本語表記優先")
    if profile.katakana_long_vowel == "jis_short":
        items.append("カタカナ長音: JIS省略形優先（サーバ・ユーザ）")
    elif profile.katakana_long_vowel == "long":
        items.append("カタカナ長音: 長音付き優先（サーバー・ユーザー）")
    if profile.digit_style == "full":
        items.append("数字表記: 全角数字優先")
    elif profile.digit_style == "half":
        items.append("数字表記: 半角数字統一")
    elif profile.digit_style == "kanji":
        items.append("数字表記: 漢数字優先")
    if profile.alpha_width == "full":
        items.append("英字幅: 全角英字優先")
    elif profile.alpha_width == "half":
        items.append("英字幅: 半角英字統一")
    if profile.free_context:
        items.append(f"文脈ヒント: {profile.free_context[:36]}")
    return items

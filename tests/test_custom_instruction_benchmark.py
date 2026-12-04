"""50-case Custom Instruction Reflection Benchmark (7 categories).

Measures how accurately Fumiori AI IME reflects user-written custom instructions
across explicit notation rules, negative/prohibition rules, kanji/hiragana
balance, katakana/English preferences, width overrides, domain glossaries,
and multi-rule natural-language instructions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Sequence

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ranker.onnx_dual_encoder_ranker import OnnxDualEncoderIMEReranker


@dataclass(frozen=True)
class CustomInstructionCase:
    case_id: str
    category: str
    instruction: str
    preceding: str
    reading: str
    candidates: tuple[str, ...]
    expected: str
    following: str = ""
    domain: str = "custom"


BENCHMARK_50: tuple[CustomInstructionCase, ...] = (
    # --- Category 1: 明示的表記マッピング (10 cases) ---
    CustomInstructionCase(
        "C1-01", "1_explicit_mapping",
        "コト　ことは全て事表記です",
        "大事な", "こと", ("こと", "コト", "事", "琴"), "事",
    ),
    CustomInstructionCase(
        "C1-02", "1_explicit_mapping",
        "コト　ことは全て事表記です",
        "その", "ことを", ("ことを", "コトを", "事を", "琴を"), "事を",
    ),
    CustomInstructionCase(
        "C1-03", "1_explicit_mapping",
        "よろしく→宜しく",
        "今後も", "よろしく", ("よろしく", "宜しく", "ヨロシク"), "宜しく",
    ),
    CustomInstructionCase(
        "C1-04", "1_explicit_mapping",
        "ありがとうは有難う表記です",
        "本当に", "ありがとう", ("ありがとう", "有難う", "有り難う"), "有難う",
    ),
    CustomInstructionCase(
        "C1-05", "1_explicit_mapping",
        "できるは全て出来るにする",
        "今日中に", "できる", ("できる", "出来る", "デキル"), "出来る",
    ),
    CustomInstructionCase(
        "C1-06", "1_explicit_mapping",
        "わたし⇒私。あなた⇒貴方。",
        "これは", "わたし", ("わたし", "私", "ワタシ"), "私",
    ),
    CustomInstructionCase(
        "C1-07", "1_explicit_mapping",
        "わたし⇒私。あなた⇒貴方。",
        "それは", "あなた", ("あなた", "貴方", "アナタ"), "貴方",
    ),
    CustomInstructionCase(
        "C1-08", "1_explicit_mapping",
        "くださいは下さい表記",
        "ご確認", "ください", ("ください", "下さい", "クダサイ"), "下さい",
    ),
    CustomInstructionCase(
        "C1-09", "1_explicit_mapping",
        "おすすめ=お勧め",
        "一番の", "おすすめ", ("おすすめ", "オススメ", "お勧め", "お薦め"), "お勧め",
    ),
    CustomInstructionCase(
        "C1-10", "1_explicit_mapping",
        "わかるは分かるを優先してください",
        "意味が", "わかる", ("わかる", "分かる", "判る", "解る"), "分かる",
    ),

    # --- Category 2: 禁止・置換ルール (8 cases) ---
    CustomInstructionCase(
        "C2-01", "2_prohibition",
        "「出来る」は使わず「できる」にする",
        "問題なく", "できる", ("出来る", "できる", "デキル"), "できる",
    ),
    CustomInstructionCase(
        "C2-02", "2_prohibition",
        "「頂く」は使わないで「いただく」にする",
        "ご対応", "いただく", ("頂く", "いただく", "戴く"), "いただく",
    ),
    CustomInstructionCase(
        "C2-03", "2_prohibition",
        "「事」は使わずひらがなで「こと」にする",
        "必要な", "こと", ("事", "こと", "コト"), "こと",
    ),
    CustomInstructionCase(
        "C2-04", "2_prohibition",
        "「致します」は禁止。必ず「いたします」と書く",
        "対応", "いたします", ("致します", "いたします", "イタシマス"), "いたします",
    ),
    CustomInstructionCase(
        "C2-05", "2_prohibition",
        "「下さい」ではなく「ください」を使う",
        "お待ち", "ください", ("下さい", "ください", "クダサイ"), "ください",
    ),
    CustomInstructionCase(
        "C2-06", "2_prohibition",
        "「全て」は使わず「すべて」表記にする",
        "作業を", "すべて", ("全て", "すべて", "総て"), "すべて",
    ),
    CustomInstructionCase(
        "C2-07", "2_prohibition",
        "「及び」は避けて「および」にする",
        "企画", "および", ("及び", "および", "オヨビ"), "および",
    ),
    CustomInstructionCase(
        "C2-08", "2_prohibition",
        "「殆ど」はNG。「ほとんど」を使う",
        "作業は", "ほとんど", ("殆ど", "ほとんど", "ホトンド"), "ほとんど",
    ),

    # --- Category 3: 漢字・ひらがなバランス指示 (8 cases) ---
    CustomInstructionCase(
        "C3-01", "3_kanji_hiragana_style",
        "ひらがな多めの柔らかい表記にする",
        "お早めに", "ください", ("下さい", "ください", "クダサイ"), "ください",
    ),
    CustomInstructionCase(
        "C3-02", "3_kanji_hiragana_style",
        "ひらがな多めの柔らかい表記にする",
        "すぐに", "できる", ("出来る", "できる", "デキル"), "できる",
    ),
    CustomInstructionCase(
        "C3-03", "3_kanji_hiragana_style",
        "ひらがなを優先し、開いた表記にする",
        "資料を", "いただく", ("頂く", "いただく", "戴く"), "いただく",
    ),
    CustomInstructionCase(
        "C3-04", "3_kanji_hiragana_style",
        "柔らかいブログ記事。補助動詞や副詞はひらがな表記優先",
        "とても", "うれしい", ("嬉しい", "うれしい", "ウレシイ"), "うれしい",
    ),
    CustomInstructionCase(
        "C3-05", "3_kanji_hiragana_style",
        "公用文風の硬めな漢字表記を優先する",
        "確認のうえ対応", "いたします", ("いたします", "致します", "イタシマス"), "致します",
    ),
    CustomInstructionCase(
        "C3-06", "3_kanji_hiragana_style",
        "硬めの漢字表記を優先。できるだけ漢字で書く",
        "全員が参加", "できる", ("できる", "出来る", "デキル"), "出来る",
    ),
    CustomInstructionCase(
        "C3-07", "3_kanji_hiragana_style",
        "硬めの漢字表記を優先。できるだけ漢字で書く",
        "詳細をご確認", "ください", ("ください", "下さい", "クダサイ"), "下さい",
    ),
    CustomInstructionCase(
        "C3-08", "3_kanji_hiragana_style",
        "公用文風の硬めな漢字表記を優先する",
        "内容を", "すべて", ("すべて", "全て", "スベテ"), "全て",
    ),

    # --- Category 4: カタカナ・英語表記方針 (8 cases) ---
    CustomInstructionCase(
        "C4-01", "4_script_preference",
        "IT用語や略語は英語表記を優先する",
        "新しい", "えーぴーあい", ("エーピーアイ", "API", "えーぴーあい"), "API",
    ),
    CustomInstructionCase(
        "C4-02", "4_script_preference",
        "英単語・アルファベット表記を優先する",
        "画面の", "ゆーあい", ("ユーアイ", "UI", "友愛"), "UI",
    ),
    CustomInstructionCase(
        "C4-03", "4_script_preference",
        "技術文書。略語は半角英語表記にする",
        "高速な", "じーぴーゆー", ("ジーピーユー", "GPU", "じーぴーゆー"), "GPU",
    ),
    CustomInstructionCase(
        "C4-04", "4_script_preference",
        "英語表記を優先する",
        "クラウドの", "さーばー", ("サーバー", "サーバ", "server", "Server"), "Server",
    ),
    CustomInstructionCase(
        "C4-05", "4_script_preference",
        "長音付きカタカナ表記を優先する（サーバー・ユーザー等）",
        "本番の", "さーばー", ("サーバ", "サーバー", "さーばー"), "サーバー",
    ),
    CustomInstructionCase(
        "C4-06", "4_script_preference",
        "JIS規格の末尾長音省略カタカナ（サーバ・ユーザ・コンピュータ）を優先する",
        "本番の", "さーばー", ("サーバー", "サーバ", "さーばー"), "サーバ",
    ),
    CustomInstructionCase(
        "C4-07", "4_script_preference",
        "JIS規格の末尾長音省略カタカナ（サーバ・ユーザ・コンピュータ）を優先する",
        "登録済みの", "ゆーざー", ("ユーザー", "ユーザ", "ゆーざー"), "ユーザ",
    ),
    CustomInstructionCase(
        "C4-08", "4_script_preference",
        "カタカナ語は極力避け、漢字・日本語表記を優先する",
        "新しい", "ぷろじぇくと", ("プロジェクト", "計画", "企画"), "計画",
    ),

    # --- Category 5: 全角・半角オーバーライド (6 cases) ---
    CustomInstructionCase(
        "C5-01", "5_width_override",
        "数字はすべて全角表記にする",
        "合計は", "100", ("100", "１００", "百"), "１００",
    ),
    CustomInstructionCase(
        "C5-02", "5_width_override",
        "数字は全角で表記する",
        "第", "3", ("3", "３", "三"), "３",
    ),
    CustomInstructionCase(
        "C5-03", "5_width_override",
        "数字は半角アラビア数字で統一する",
        "合計は", "さんびゃく", ("三百", "３００", "300"), "300",
    ),
    CustomInstructionCase(
        "C5-04", "5_width_override",
        "数字は漢数字で表記する",
        "第", "さん", ("3", "３", "三"), "三",
    ),
    CustomInstructionCase(
        "C5-05", "5_width_override",
        "英数字はすべて半角統一にする",
        "最新の", "えーあい", ("ＡＩ", "AI", "愛"), "AI",
    ),
    CustomInstructionCase(
        "C5-06", "5_width_override",
        "英字は全角表記にする",
        "最新の", "えーあい", ("AI", "ＡＩ", "愛"), "ＡＩ",
    ),

    # --- Category 6: 専門用語・ドメイン語彙 (5 cases) ---
    CustomInstructionCase(
        "C6-01", "6_domain_glossary",
        "循環器内科の診療記録。医学・医療の正式表記を優先する。",
        "患者の", "しんぞう", ("新造", "心臓", "深層"), "心臓",
        domain="medical",
    ),
    CustomInstructionCase(
        "C6-02", "6_domain_glossary",
        "ソフトウェア開発メモ。開発・インフラ用語を優先する。",
        "本番環境へ", "いこう", ("意向", "以降", "移行"), "移行",
        domain="software",
    ),
    CustomInstructionCase(
        "C6-03", "6_domain_glossary",
        "法務部の契約書レビュー。法律・契約の正式表記を優先する。",
        "契約の", "かいじょ", ("解除", "会場", "開場"), "解除",
        domain="legal",
    ),
    CustomInstructionCase(
        "C6-04", "6_domain_glossary",
        "ITエンジニア向け技術記事。ビルド・デプロイ・型定義などの開発語彙を優先。",
        "静的な", "かた", ("肩", "方", "型"), "型",
        domain="software",
    ),
    CustomInstructionCase(
        "C6-05", "6_domain_glossary",
        "会計・経理レポート。財務・税務用語を優先する。",
        "今期の", "しゅうし", ("終始", "収支", "修士"), "収支",
        domain="business",
    ),

    # --- Category 7: 複合長文・自然文指示 (5 cases) ---
    CustomInstructionCase(
        "C7-01", "7_multi_rule",
        "社内技術ブログ用の文体。ひらがな多めの柔らかい表記にする。ただし「こと」は全て「事」表記です。英数字は半角統一。",
        "大切な", "こと", ("こと", "コト", "事"), "事",
    ),
    CustomInstructionCase(
        "C7-02", "7_multi_rule",
        "社内技術ブログ用の文体。ひらがな多めの柔らかい表記にする。ただし「こと」は全て「事」表記です。英数字は半角統一。",
        "簡単に", "できる", ("出来る", "できる", "デキル"), "できる",
    ),
    CustomInstructionCase(
        "C7-03", "7_multi_rule",
        "社外メール定型ルール:\n・よろしく→宜しく\n・「頂く」は使わず「いただく」\n・数字は半角統一",
        "どうぞ", "よろしく", ("よろしく", "宜しく", "ヨロシク"), "宜しく",
    ),
    CustomInstructionCase(
        "C7-04", "7_multi_rule",
        "社外メール定型ルール:\n・よろしく→宜しく\n・「頂く」は使わず「いただく」\n・数字は半角統一",
        "ご確認", "いただく", ("頂く", "いただく", "戴く"), "いただく",
    ),
    CustomInstructionCase(
        "C7-05", "7_multi_rule",
        "出版原稿の表記統一ルール。数字は全角で表記する。おすすめ→お勧め。JIS規格の末尾長音省略カタカナ（サーバ・ユーザ）を優先。",
        "一番の", "おすすめ", ("おすすめ", "オススメ", "お勧め"), "お勧め",
    ),
)


def evaluate_custom_instruction_benchmark(
    ranker: OnnxDualEncoderIMEReranker,
    cases: Sequence[CustomInstructionCase] = BENCHMARK_50,
) -> dict:
    """Run all 50 custom instruction cases using one shared ONNX session."""
    total = len(cases)
    passed = 0
    by_category: dict[str, dict[str, int]] = {}
    failures: list[dict[str, str]] = []

    orig_domain = ranker.document_domain
    orig_custom = ranker.custom_instruction

    try:
        for case in cases:
            ranker.set_custom_instruction(case.instruction, document_domain=case.domain)
            req = {
                "request_id": f"ci-{case.case_id}",
                "inference_trigger": "explicit",
                "preceding_text": case.preceding,
                "following_text": case.following,
                "read": case.reading,
                "candidates": [
                    {"id": f"c{idx}", "text": text, "rank": idx + 1}
                    for idx, text in enumerate(case.candidates)
                ],
            }
            resp = ranker.rank(req)
            id_to_text = {f"c{idx}": text for idx, text in enumerate(case.candidates)}
            top_text = id_to_text[resp["candidates"][0]["id"]]

            cat = by_category.setdefault(case.category, {"passed": 0, "total": 0})
            cat["total"] += 1
            if top_text == case.expected:
                passed += 1
                cat["passed"] += 1
            else:
                failures.append({
                    "id": case.case_id,
                    "category": case.category,
                    "expected": case.expected,
                    "got": top_text,
                    "instruction": case.instruction,
                })
    finally:
        ranker.set_custom_instruction(orig_custom, document_domain=orig_domain)

    return {
        "passed": passed,
        "total": total,
        "accuracy": passed / total if total else 0.0,
        "by_category": by_category,
        "failures": failures,
    }


def test_custom_instruction_50_benchmark() -> None:
    try:
        ranker = OnnxDualEncoderIMEReranker(
            settings={"compute_mode": "auto", "document_domain": "custom"},
            candidate_warmup_limit=0,
        )
    except (FileNotFoundError, ImportError) as exc:
        pytest.skip(f"Dual-Encoder ONNX model unavailable in CI: {exc}")
    if not hasattr(ranker, "set_custom_instruction"):
        pytest.skip("set_custom_instruction not implemented yet")
    result = evaluate_custom_instruction_benchmark(ranker)
    assert result["total"] == 50
    assert result["accuracy"] >= 0.94, (
        f"Custom instruction reflection {result['passed']}/{result['total']} "
        f"({result['accuracy']*100:.1f}%) < 94%. Failures: {result['failures']}"
    )


if __name__ == "__main__":
    ranker = OnnxDualEncoderIMEReranker(
        settings={"compute_mode": "auto", "document_domain": "custom"},
        candidate_warmup_limit=0,
    )
    # Fallback helper for pre-v2.3 baseline measurement
    if not hasattr(ranker, "set_custom_instruction"):
        from ranker.custom_rules import parse_custom_instruction_rules

        def _legacy_set(instruction: str, document_domain: str = "custom") -> None:
            ranker.document_domain = document_domain
            ranker.custom_instruction = instruction
            ranker.custom_rules = parse_custom_instruction_rules(instruction)
            ranker.context_cache.clear()

        ranker.set_custom_instruction = _legacy_set  # type: ignore[attr-defined]

    summary = evaluate_custom_instruction_benchmark(ranker)
    print(f"=== Custom Instruction 50-Case Benchmark ===")
    print(f"OVERALL: {summary['passed']}/{summary['total']} ({summary['accuracy']*100:.1f}%)")
    for cat, stats in sorted(summary["by_category"].items()):
        pct = stats["passed"] / stats["total"] * 100.0
        print(f"  {cat:25s}: {stats['passed']:2d}/{stats['total']:2d} ({pct:5.1f}%)")
    if summary["failures"]:
        print("FAILURES:")
        for fail in summary["failures"]:
            print(f"  [{fail['id']}] expected={fail['expected']} got={fail['got']} | {fail['instruction'][:45]}")

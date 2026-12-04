"""Comprehensive v2.3.0 tests for Modeless Full/Half-Width, Seamless English,
User Dictionary UX/Sync, and Keep-Alive Named Pipe Control Commands."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from product_settings import DEFAULT_SETTINGS, normalize_settings
from ranker.custom_rules import describe_custom_instruction_profile
from ranker.onnx_dual_encoder_ranker import OnnxDualEncoderIMEReranker
from ranker.user_dictionary import (
    add_user_dictionary_entry,
    delete_user_dictionary_entry,
    export_dictionary_tsv,
    import_bulk_dictionary_text,
    load_user_dictionary,
    normalize_reading,
)


@dataclass(frozen=True)
class ModelessCase:
    case_id: str
    preceding: str
    reading: str
    candidates: tuple[str, ...]
    expected: str
    following: str = ""
    instruction: str = ""


MODELESS_40: tuple[ModelessCase, ...] = (
    # --- A. Full-width alphanumeric elimination (10 cases) ---
    ModelessCase("M01", "", "えーぴーあい", ("ＡＰＩ", "API", "エーピーアイ"), "API"),
    ModelessCase("M02", "", "えーあい", ("ＡＩ", "AI", "愛"), "AI"),
    ModelessCase("M03", "今年は", "2026", ("２０２６", "2026"), "2026"),
    ModelessCase("M04", "合計は", "100", ("１００", "100"), "100"),
    ModelessCase("M05", "", "ぱいそん", ("Ｐｙｔｈｏｎ", "Python", "パイソン"), "Python"),
    ModelessCase("M06", "画面の", "ゆーあい", ("ＵＩ", "UI", "友愛"), "UI"),
    ModelessCase("M07", "高速な", "じーぴーゆー", ("ＧＰＵ", "GPU", "ジーピーユー"), "GPU"),
    ModelessCase("M08", "最新の", "しーぴーゆー", ("ＣＰＵ", "CPU"), "CPU"),
    ModelessCase("M09", "番号は", "42", ("４２", "42"), "42"),
    ModelessCase("M10", "", "ぎっとはぶ", ("ＧｉｔＨｕｂ", "GitHub", "ギットハブ"), "GitHub"),

    # --- B. Code / URL / Email / Filename / Identifier auto-halfwidth (10 cases) ---
    ModelessCase("M11", "リンクは", "https://example.com", ("ｈｔｔｐｓ：／／ｅｘａｍｐｌｅ．ｃｏｍ", "https://example.com"), "https://example.com"),
    ModelessCase("M12", "起動先:", "localhost:3000", ("ろかｌほｓｔ：３０００", "localhost:3000"), "localhost:3000"),
    ModelessCase("M13", "設定は", "config.json", ("こんふぃｇ．ｊそん", "config.json"), "config.json"),
    ModelessCase("M14", "変数は", "user_id", ("うせｒ＿いｄ", "user_id"), "user_id"),
    ModelessCase("M15", "宛先は", "dev@example.com", ("でｖ＠えぁｍｐぇ．こｍ", "dev@example.com"), "dev@example.com"),
    ModelessCase("M16", "更新版", "v2.3.0", ("ｖ２．３．０", "v2.3.0"), "v2.3.0"),
    ModelessCase("M17", "関数名", "getUserName", ("げｔうせｒなめ", "getUserName"), "getUserName"),
    ModelessCase("M18", "ファイル", "settings_ui.py", ("せってぃんｇｓ＿うい．ｐｙ", "settings_ui.py"), "settings_ui.py"),
    ModelessCase("M19", "パスは", "src/main.cc", ("ｓｒｃ／まいん．ｃｃ", "src/main.cc"), "src/main.cc"),
    ModelessCase("M20", "サイト", "www.google.com", ("ｗｗｗ．ごおｇぇ．こｍ", "www.google.com"), "www.google.com"),

    # --- C. Unambiguous everyday / IT English words typed without Shift (10 cases) ---
    ModelessCase("M21", "コンテナを", "docker", ("どｃけｒ", "docker"), "docker"),
    ModelessCase("M22", "コードは", "github", ("ぎｔふｂ", "github"), "github"),
    ModelessCase("M23", "言語は", "python", ("ｐｙてょん", "python"), "python"),
    ModelessCase("M24", "ビルドは", "bazel", ("ばぜｌ", "bazel"), "bazel"),
    ModelessCase("M25", "推論は", "onnx", ("おんｎｘ", "onnx"), "onnx"),
    ModelessCase("M26", "接続は", "ssh", ("ｓｓｈ", "ssh"), "ssh"),
    ModelessCase("M27", "クエリは", "sql", ("ｓｑｌ", "sql"), "sql"),
    ModelessCase("M28", "管理は", "git", ("ぎｔ", "git"), "git"),
    ModelessCase("M29", "パッケージ", "npm", ("んｐｍ", "npm"), "npm"),
    ModelessCase("M30", "モデルは", "llm", ("ｌｌｍ", "llm"), "llm"),

    # --- D. Context-sensitive English vs Japanese (6 cases) ---
    ModelessCase("M31", "ローカルのモデルで", "あい", ("愛", "AI", "相"), "AI"),
    ModelessCase("M32", "家族への深い", "あい", ("愛", "AI", "相"), "愛"),
    ModelessCase("M33", "画面の設計と", "ゆーあい", ("友愛", "UI", "ユーアイ"), "UI"),
    ModelessCase("M34", "春の公園で", "はな", ("花", "hana", "鼻"), "花"),
    ModelessCase("M35", "京都の美しい", "たけ", ("竹", "take", "丈"), "竹"),
    ModelessCase("M36", "ビルドコマンドの", "make", ("負け", "make"), "make"),

    # --- E. Shift-started proper nouns & Custom Instruction width override (4 cases) ---
    ModelessCase("M37", "新しい", "iPhone", ("いｐほね", "iPhone"), "iPhone"),
    ModelessCase("M38", "OSは", "Windows", ("うぃんどうｓ", "Windows"), "Windows"),
    ModelessCase("M39", "合計は", "100", ("100", "１００"), "１００", instruction="数字は全角で表記する"),
    ModelessCase("M40", "最新の", "えーあい", ("AI", "ＡＩ"), "ＡＩ", instruction="英字は全角表記にする"),
)


def test_modeless_40_benchmark() -> None:
    try:
        ranker = OnnxDualEncoderIMEReranker(
            settings={
                "compute_mode": "auto",
                "modeless_halfwidth": True,
                "seamless_english": True,
            },
            candidate_warmup_limit=0,
        )
    except (FileNotFoundError, ImportError) as exc:
        pytest.skip(f"Dual-Encoder ONNX model unavailable in CI: {exc}")
    passed = 0
    failures = []
    for case in MODELESS_40:
        ranker.set_custom_instruction(case.instruction, document_domain="custom" if case.instruction else "general")
        req = {
            "request_id": f"ml-{case.case_id}",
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
        got = id_to_text[resp["candidates"][0]["id"]]
        if got == case.expected:
            passed += 1
        else:
            failures.append((case.case_id, case.expected, got))

    accuracy = passed / len(MODELESS_40)
    assert accuracy >= 0.95, f"Modeless 40-case score {passed}/{len(MODELESS_40)} ({accuracy*100:.1f}%): {failures}"


def test_user_dictionary_crud_bulk_and_ai_priority(tmp_path: Path) -> None:
    dict_path = tmp_path / "user_dictionary.json"
    assert normalize_reading("フミオリ") == "ふみおり"

    entry, entries = add_user_dictionary_entry("フミオリ", "Fumiori", "固有名詞", "製品名", path=dict_path)
    assert entry.reading == "ふみおり"
    assert len(entries) == 1

    added, errors, entries = import_bulk_dictionary_text(
        "やまたな\tYamatana\t組織\t開発\n"
        "あいあいえむいー,AI-IME,名詞\n"
        "# comment line\n"
        "てすとご テスト語\n",
        path=dict_path,
    )
    assert added == 3
    assert errors == []
    assert len(entries) == 4

    tsv = export_dictionary_tsv(entries)
    assert "ふみおり\tFumiori\t固有名詞\t製品名" in tsv

    # Verify Dual-Encoder immediately prioritizes user dictionary words even with zero context
    try:
        ranker = OnnxDualEncoderIMEReranker(settings={"compute_mode": "auto"}, candidate_warmup_limit=0)
    except (FileNotFoundError, ImportError):
        ranker = None
    if ranker is not None:
        count = ranker.reload_user_dictionary(path=dict_path, warm_embeddings=True)
        assert count == 4
        resp = ranker.rank({
            "request_id": "ud-1",
            "inference_trigger": "explicit",
            "preceding_text": "",
            "read": "ふみおり",
            "candidates": [
                {"id": "c0", "text": "文織", "rank": 1},
                {"id": "c1", "text": "Fumiori", "rank": 2},
            ],
        })
        assert resp["candidates"][0]["id"] == "c1"

    remaining = delete_user_dictionary_entry("ふみおり", "Fumiori", path=dict_path)
    assert len(remaining) == 3
    assert len(load_user_dictionary(dict_path)) == 3


def test_settings_v23_defaults_and_custom_rule_badges() -> None:
    norm = normalize_settings({})
    assert norm["modeless_halfwidth"] is True
    assert norm["seamless_english"] is True
    assert norm["halfwidth_punctuation"] is False
    assert DEFAULT_SETTINGS["modeless_halfwidth"] is True

    badges = describe_custom_instruction_profile(
        "コト ことは全て事表記です。「出来る」は使わず「できる」。ひらがな多め。数字は半角統一。"
    )
    joined = "\n".join(badges)
    assert "表記ルール" in joined
    assert "ひらがな多め" in joined
    assert "半角数字統一" in joined


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Named Pipe test")
def test_keep_alive_pipe_and_control_commands(tmp_path: Path) -> None:
    from client.windows_pipe import PersistentPipeClient, send_control_command

    pipe_name = rf"\\.\pipe\ai_ime_v23_test_{os.getpid()}_{int(time.time())}"
    status_path = tmp_path / "status.json"
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "ranker.ranker",
            "--pipe", pipe_name,
            "--backend", "rule",
            "--no-ui",
            "--status-file", str(status_path),
        ],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        client = PersistentPipeClient(pipe_name)
        try:
            ready = False
            for _ in range(100):
                try:
                    resp = send_control_command(pipe_name, "stats", timeout_ms=200)
                    if resp.get("ok"):
                        ready = True
                        break
                except Exception:
                    time.sleep(0.05)
            assert ready, "Pipe server failed to start"

            # Verify multiple sequential requests over ONE persistent pipe handle
            for i in range(25):
                res = client.rank({
                    "request_id": f"ka-{i}",
                    "inference_trigger": "realtime",
                    "preceding_text": "電子工学の",
                    "following_text": "",
                    "read": "きかい",
                    "candidates": [
                        {"id": "c0", "text": "機会", "rank": 1},
                        {"id": "c1", "text": "機械", "rank": 2},
                    ],
                }, timeout_ms=500)
                assert res["candidates"][0]["id"] == "c1"

            # Verify sync_user_dictionary and reload_settings control commands
            sync_resp = send_control_command(pipe_name, "sync_user_dictionary", timeout_ms=1000)
            assert sync_resp.get("ok") is True
            reload_resp = send_control_command(pipe_name, "reload_settings", timeout_ms=1000)
            assert reload_resp.get("ok") is True
        finally:
            client.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()

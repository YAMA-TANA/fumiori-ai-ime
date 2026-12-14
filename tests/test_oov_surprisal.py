from pathlib import Path
import pytest

spm = pytest.importorskip("sentencepiece")
pytest.importorskip("torch")
from ranker.cuda_selector import OOV_CJK_PENALTY, OOV_SYMBOL_PENALTY, oov_surprisal


def _sp():
    model = Path(__file__).resolve().parents[1] / "models/gpt/spiece.model"
    if not model.is_file():
        pytest.skip("local GPT-2 SentencePiece model not present")
    return spm.SentencePieceProcessor(model_file=str(model))


def test_in_vocab_has_zero_oov_penalty():
    sp = _sp()
    assert oov_surprisal("秋に芽生え", include_cjk=True, sp_model=sp) == 0.0
    assert oov_surprisal("川に架かる橋", include_cjk=False, sp_model=sp) == 0.0


def test_cjk_oov_penalized_in_normal_mode_but_preserved_in_short_pmi_mode():
    sp = _sp()
    assert oov_surprisal("秋に屮", include_cjk=True, sp_model=sp) == OOV_CJK_PENALTY
    assert oov_surprisal("秋に屮", include_cjk=False, sp_model=sp) == 0.0
    assert oov_surprisal("諄々と諭す", include_cjk=False, sp_model=sp) == 0.0


def test_symbol_and_non_cjk_oov_always_penalized():
    sp = _sp()
    assert oov_surprisal("門前石等を🀦", include_cjk=False, sp_model=sp) == OOV_SYMBOL_PENALTY
    assert oov_surprisal("Хぞぐ監督", include_cjk=True, sp_model=sp) == OOV_SYMBOL_PENALTY
    assert oov_surprisal("(♁参加)は", include_cjk=True, sp_model=sp) == OOV_SYMBOL_PENALTY

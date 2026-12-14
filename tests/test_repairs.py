import pytest
from pathlib import Path

from ranker.repairs import LEX, hints, matches
from ranker.parallel import search_depth, split_choice
from ranker.candidate_supplements import (
    supplemental_surfaces, merge_supplemental_surfaces, numeric_supplement_surfaces,
)


@pytest.mark.parametrize('key,word', [
    ('えぬえいちけーの','NHKの'), ('えっくすえいと','X8'),
    ('えいちでぃーえむあいを','HDMIを'), ('ごりむちゅう','五里霧中'),
    ('いいんかいふくいいんちょう','委員会副委員長'),
    ('しゅそりょうたん','首鼠両端'), ('かんき','刊記'),
])
def test_dictionary(key, word):
    assert word in supplemental_surfaces(key)
    assert merge_supplemental_surfaces(key,['先頭',word]).count(word)==1


@pytest.mark.parametrize('key,word', [
    ('にせんにじゅうよねん','2024年'), ('よんじゅうごさくひん','45作品'),
    ('せんきゅうひゃくきゅうじゅうねん','1990年'), ('にじゅうにまい','22枚'),
])
def test_numerals(key,word):
    assert numeric_supplement_surfaces(key)[0]==word
    assert dict(hints(key+'まで','')).get(word+'まで')


def test_do_not_drop_reading():
    assert not numeric_supplement_surfaces('にさんねん')
    assert not matches('えぬえいちけーてすと')
    assert not matches('いばしんえんじん')


def test_context():
    assert dict(hints('せんこう','雷の'))=={'閃光':6.}
    assert dict(hints('せんこう','溶液の'))=={'旋光':6.}
    assert not dict(hints('せんこう','雷。選手の'))
    assert not dict(hints('きかん','公共交通'))


def test_adaptive_search():
    slots=[['首座','首鼠'],['両端']]
    assert search_depth(slots,'しゅそりょうたん','')==20
    assert split_choice('首鼠両端',slots)==(1,0)
    assert search_depth(slots,'ふつう','')==8
    assert split_choice('首鼠両端',[['首','首鼠'],['鼠両端','両端']]) is None


def test_generated_lexicon():
    native=Path('mozc/overlay/src/rewriter/ai_rewriter.cc').read_text('utf8')
    text=set(Path('data/supplemental_surfaces.txt').read_text('utf8').splitlines())
    for key, entries in LEX.items():
        for word,kind,tags in entries:
            assert word in text
            assert f'{{"{key}", "{word}", {str(kind!="term").lower()}}}' in native
            assert (kind=='term') == bool(tags)

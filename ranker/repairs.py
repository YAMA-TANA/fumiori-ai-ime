"""Shared reading dictionary. Native builds embed the same rows."""
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
import re

LEX = defaultdict(list)
for line in (Path(__file__).resolve().parents[1]/'data/repairs.txt').read_text('utf-8-sig').splitlines():
    if line.strip() and not line.startswith('#'):
        key, surface, kind, *tags = line.split()
        LEX[key].append((surface, kind, tuple(tags)))
for key, letter in [('えっくす','X'),('えー','A'),('あいふぉん','iPhone'),('ぴくせる','Pixel')]:
    for i, digit in enumerate('ぜろ わん つー すりー ふぉー ふぁいぶ しっくす せぶん えいと ないん'.split()):
        if letter == 'A' and i not in (3,4,5): continue
        LEX[key+digit].append((letter+str(i),'latin',()))
COUNTERS = {
    'さくひん':'作品', 'しゅうねん':'周年', 'まいめ':'枚目', 'まい':'枚',
    'だい':'台', 'かい':'回', 'びっと':'ビット', 'せいき':'世紀', 'さい':'歳',
    'めい':'名', 'けん':'件', 'ごう':'号', 'びん':'便', 'せき':'隻',
    'ねんかん':'年間', 'ねんせい':'年生', 'あんだ':'安打', 'きとう':'気筒',
    'おくたん':'オクタン', 'せんちめーとる':'cm', 'きろめーとる':'キロメートル',
    'まんにん':'万人', 'まんこ':'万個',
}
TAILS = ('','の','を','が','に','は','で','と','へ','も','まで','から','には','では','までに','より','からの','への')

@lru_cache(maxsize=2048)
def matches(reading):
    return tuple((word+t, kind, tags) for t in TAILS if reading.endswith(t)
                 for word,kind,tags in LEX.get(reading.removesuffix(t),()))

def hints(reading,left):
    context = left[-16:].split('。')[-1].split('、')[-1]
    for word,kind,tags in matches(reading):
        if kind == 'term' and not any(t in context for t in tags): continue
        yield word, {'term':6.,'compound':5.,'latin':5.,'idiom':9.}[kind]

    # Numeral compounds compete with unrelated everyday homophones.
    if len(reading) <= 28 and re.search(r"(?:せん|ひゃく|じゅう)", reading):
        from .candidate_supplements import numeric_supplement_surfaces
        for particle in TAILS:
            if not reading.endswith(particle):
                continue
            stem = reading.removesuffix(particle)
            if not stem.endswith(("ねん","ねんど",*COUNTERS)):
                continue
            forms = numeric_supplement_surfaces(stem)
            if forms and re.match(r"[1-9][0-9]{1,3}[^0-9]", forms[0]):
                yield forms[0] + particle, 4.
                break

"""Small, explicit Japanese case frames. Only resolve competing spellings."""

# Arguments include their case particle. Each entry specifies competing stems.
# Restrict verb endings to avoid confusing unrelated words with a shared prefix.
_FRAMES = (
    ("重さを 体重を 重量を 分量を", "量", "測計図諮謀", "る った って ります りたい らない"),
    ("時間を タイムを 経過時間を", "計", "測量図諮謀", "る った って ります りたい らない"),
    ("長さを 距離を 高さを 深さを 血圧を 体温を", "測", "計量図諮謀", "る った って ります りたい らない"),
    ("会議に 委員会に 総会に", "諮", "計量図測謀", "る った って ります りたい らない"),
    ("効率化を 改善を 解決を 連携を", "図", "計量測諮謀", "る った って ります りたい らない"),
    ("窓を 扉を ドアを 店を シャッターを", "閉", "締占絞", "める めた めて めます めたい めている"),
    ("ベルトを ネクタイを 帯を ひもを ボルトを", "締", "閉占絞", "める めた めて めます めたい めている"),
    ("ピアノを ギターを バイオリンを 琴を", "弾", "引惹轢", "く いた いて きます きたい いている"),
    ("絵を 風景を 似顔絵を", "描", "書掻", "く いた いて きます きたい いている"),
    ("手紙を 日記を 住所を 名前を", "書", "描掻", "く いた いて きます きたい いている"),
    ("勇気を 蛮勇を", "奮", ("振る", "振", "揮"), "う った って います"),
    ("腕を 猛威を", "振る", "奮揮", "う った って います"),
    ("橋を 鉄橋を 歩道橋を", "架", "掛賭欠", "ける けた けて けます け直す け直した け直された"),
    ("傘を 日傘を", "差", "指刺挿", "す した して します している"),
    ("方向を 目的地を", "指", "差刺挿", "す した して します している"),
    ("事故に 災害に 被害に", "遭", "会合逢", "う った って います わない"),
    ("質問に 問いに 設問に", "答", "応堪", "える えた えて えます えたい"),
    ("期待に 要望に 声援に", "応", "答堪", "える えた えて えます えたい"),
)
_INDEX = {}
for arguments, preferred, rivals, endings in _FRAMES:
    for ending in endings.split():
        for rival in rivals:
            _INDEX.setdefault(rival + ending, []).append(
                (tuple(arguments.split()), preferred + ending)
            )


def resolve(prefix, words, candidates, current):
    """Return an unambiguous existing surface index or None."""
    if not prefix or candidates[current].get("typing_correction"):
        return None
    for arguments, target in _INDEX.get(words[current], ()):
        if prefix.endswith(arguments) and words.count(target) == 1:
            pos = words.index(target)
            if not candidates[pos].get("typing_correction"):
                return pos
    return None

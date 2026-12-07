"""数据准备脚本 v6 —— 在 v4/v5 基础上加入格式条件前缀 token

新增：
- 对每首诗按字数/句数自动分类：5jj / 7jj / 5lv / 7lv / other
- 在 BOS 之后插入格式前缀 token（Unicode PUA 区）
- 输出体裁分布统计

格式前缀 token（不与正文冲突；实际码点由 tokenizer.py 统一定义）：
    U+E002 = [5JJ] 五言绝句
    U+E003 = [7JJ] 七言绝句
    U+E004 = [5LV] 五言律诗
    U+E005 = [7LV] 七言律诗
    （无前缀 = other，保持原有 BOS...EOS 格式）

策略：
1. 优先尝试从公开来源下载更多唐诗语料
2. 网络不通时，使用内置精选语料
3. 输出到 data/poetry_v6.txt（保留原 poetry.txt 不变）

数据来源说明：
- 内置语料为公有领域作品（如《全唐诗》《唐诗三百首》等的经典篇目）
- 不存在版权风险（公有领域古籍，MIT 整理数据）
"""
from __future__ import annotations
import os
import re
import sys
from collections import Counter

OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "poetry_v6.txt")

# 格式前缀 token 统一从 tokenizer 导入，避免在多个文件手写不可见字符导致码点错位
from tokenizer import FMT_5JJ, FMT_7JJ, FMT_5LV, FMT_7LV, ALL_FMT_TOKENS


# ---------- 体裁分类 ----------

def _split_phrases(text: str) -> list[str]:
    """按所有标点切分为短句（不含标点），用于格式分类。

    例："白日依山尽，黄河入海流。" → ["白日依山尽", "黄河入海流"]
    """
    parts = re.split(r"[，,。！？!?；;、]", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _count_hanzi(s: str) -> int:
    return sum(1 for ch in s if "一" <= ch <= "鿿")


def classify_poem(text: str) -> str:
    """根据短句数和每句字数分类诗体，返回格式 token 或空字符串（other）"""
    phrases = _split_phrases(text)
    n = len(phrases)
    if n == 0:
        return ""
    char_counts = [_count_hanzi(p) for p in phrases]

    if n == 4:
        if all(c == 5 for c in char_counts):
            return FMT_5JJ
        if all(c == 7 for c in char_counts):
            return FMT_7JJ
    elif n == 8:
        if all(c == 5 for c in char_counts):
            return FMT_5LV
        if all(c == 7 for c in char_counts):
            return FMT_7LV
    return ""


# ---------- 内置语料（与 prepare_data.py 相同，保持一致） ----------

def _five_char_quatrains() -> list:
    """五言绝句"""
    return [
        "白日依山尽，黄河入海流。欲穷千里目，更上一层楼。",
        "床前明月光，疑是地上霜。举头望明月，低头思故乡。",
        "红豆生南国，春来发几枝。愿君多采撷，此物最相思。",
        "空山不见人，但闻人语响。返景入深林，复照青苔上。",
        "独坐幽篁里，弹琴复长啸。深林人不知，明月来相照。",
        "春眠不觉晓，处处闻啼鸟。夜来风雨声，花落知多少。",
        "松下问童子，言师采药去。只在此山中，云深不知处。",
        "千山鸟飞绝，万径人踪灭。孤舟蓑笠翁，独钓寒江雪。",
        "众鸟高飞尽，孤云独去闲。相看两不厌，只有敬亭山。",
        "锄禾日当午，汗滴禾下土。谁知盘中餐，粒粒皆辛苦。",
        "春种一粒粟，秋收万颗子。四海无闲田，农夫犹饿死。",
        "鸣筝金粟柱，素手玉房前。欲得周郎顾，时时误拂弦。",
        "迟日江山丽，春风花草香。泥融飞燕子，沙暖睡鸳鸯。",
        "江碧鸟逾白，山青花欲燃。今春看又过，何日是归年。",
        "明月松间照，清泉石上流。竹喧归浣女，莲动下渔舟。",
        "野旷天低树，江清月近人。移舟泊烟渚，日暮客愁新。",
        "墙角数枝梅，凌寒独自开。遥知不是雪，为有暗香来。",
        "好雨知时节，当春乃发生。随风潜入夜，润物细无声。",
        "渭水东流去，何时到雍州。凭添两行泪，寄向故园流。",
        "故关衰草遍，离别自堪悲。路出寒云外，人归暮雪时。",
    ]


def _seven_char_quatrains() -> list:
    """七言绝句"""
    return [
        "两个黄鹂鸣翠柳，一行白鹭上青天。窗含西岭千秋雪，门泊东吴万里船。",
        "月落乌啼霜满天，江枫渔火对愁眠。姑苏城外寒山寺，夜半钟声到客船。",
        "故人西辞黄鹤楼，烟花三月下扬州。孤帆远影碧空尽，唯见长江天际流。",
        "李白乘舟将欲行，忽闻岸上踏歌声。桃花潭水深千尺，不及汪伦送我情。",
        "朝辞白帝彩云间，千里江陵一日还。两岸猿声啼不住，轻舟已过万重山。",
        "日照香炉生紫烟，遥看瀑布挂前川。飞流直下三千尺，疑是银河落九天。",
        "渭城朝雨浥轻尘，客舍青青柳色新。劝君更尽一杯酒，西出阳关无故人。",
        "葡萄美酒夜光杯，欲饮琵琶马上催。醉卧沙场君莫笑，古来征战几人回。",
        "秦时明月汉时关，万里长征人未还。但使龙城飞将在，不教胡马度阴山。",
        "黄河远上白云间，一片孤城万仞山。羌笛何须怨杨柳，春风不度玉门关。",
        "千里黄云白日曛，北风吹雁雪纷纷。莫愁前路无知己，天下谁人不识君。",
        "相见时难别亦难，东风无力百花残。春蚕到死丝方尽，蜡炬成灰泪始干。",
        "君问归期未有期，巴山夜雨涨秋池。何当共剪西窗烛，却话巴山夜雨时。",
        "山外青山楼外楼，西湖歌舞几时休。暖风熏得游人醉，直把杭州作汴州。",
        "去年今日此门中，人面桃花相映红。人面不知何处去，桃花依旧笑春风。",
        "停车坐爱枫林晚，霜叶红于二月花。远上寒山石径斜，白云生处有人家。",
        "清明时节雨纷纷，路上行人欲断魂。借问酒家何处有，牧童遥指杏花村。",
        "烟笼寒水月笼沙，夜泊秦淮近酒家。商女不知亡国恨，隔江犹唱后庭花。",
        "春风又绿江南岸，明月何时照我还。京口瓜洲一水间，钟山只隔数重山。",
        "千锤万凿出深山，烈火焚烧若等闲。粉骨碎身浑不怕，要留清白在人间。",
    ]


def _five_char_lushi() -> list:
    """五言律诗"""
    return [
        "国破山河在，城春草木深。感时花溅泪，恨别鸟惊心。烽火连三月，家书抵万金。白头搔更短，浑欲不胜簪。",
        "岱宗夫如何，齐鲁青未了。造化钟神秀，阴阳割昏晓。荡胸生层云，决眦入归鸟。会当凌绝顶，一览众山小。",
        "海上生明月，天涯共此时。情人怨遥夜，竟夕起相思。灭烛怜光满，披衣觉露滋。不堪盈手赠，还寝梦佳期。",
        "明月松间照，清泉石上流。竹喧归浣女，莲动下渔舟。随意春芳歇，王孙自可留。空山新雨后，天气晚来秋。",
        "渡远荆门外，来从楚国游。山随平野尽，江入大荒流。月下飞天镜，云生结海楼。仍怜故乡水，万里送行舟。",
    ]


def _seven_char_lushi() -> list:
    """七言律诗"""
    return [
        "风急天高猿啸哀，渚清沙白鸟飞回。无边落木萧萧下，不尽长江滚滚来。万里悲秋常作客，百年多病独登台。艰难苦恨繁霜鬓，潦倒新停浊酒杯。",
        "丞相祠堂何处寻，锦官城外柏森森。映阶碧草自春色，隔叶黄鹂空好音。三顾频烦天下计，两朝开济老臣心。出师未捷身先死，长使英雄泪满襟。",
        "孤山寺北贾亭西，水面初平云脚低。几处早莺争暖树，谁家新燕啄春泥。乱花渐欲迷人眼，浅草才能没马蹄。最爱湖东行不足，绿杨阴里白沙堤。",
        "锦瑟无端五十弦，一弦一柱思华年。庄生晓梦迷蝴蝶，望帝春心托杜鹃。沧海月明珠有泪，蓝田日暖玉生烟。此情可待成追忆，只是当时已惘然。",
        "凤凰台上凤凰游，凤去台空江自流。吴宫花草埋幽径，晋代衣冠成古丘。三山半落青天外，二水中分白鹭洲。总为浮云能蔽日，长安不见使人愁。",
    ]


def _long_poems_and_ci() -> list:
    """长诗与词作（other 类）"""
    return [
        "君不见黄河之水天上来，奔流到海不复回。君不见高堂明镜悲白发，朝如青丝暮成雪。"
        "人生得意须尽欢，莫使金樽空对月。天生我材必有用，千金散尽还复来。",
        "明月几时有，把酒问青天。不知天上宫阙，今夕是何年。"
        "我欲乘风归去，又恐琼楼玉宇，高处不胜寒。起舞弄清影，何似在人间。"
        "转朱阁，低绮户，照无眠。不应有恨，何事长向别时圆。"
        "人有悲欢离合，月有阴晴圆缺，此事古难全。但愿人长久，千里共婵娟。",
        "枯藤老树昏鸦，小桥流水人家，古道西风瘦马。夕阳西下，断肠人在天涯。",
        "众里寻他千百度，蓦然回首，那人却在灯火阑珊处。",
        "采菊东篱下，悠然见南山。山气日夕佳，飞鸟相与还。此中有真意，欲辨已忘言。",
        "结庐在人境，而无车马喧。问君何能尔，心远地自偏。",
        "前不见古人，后不见来者。念天地之悠悠，独怆然而涕下。",
        "十年生死两茫茫，不思量，自难忘。千里孤坟，无处话凄凉。"
        "纵使相逢应不识，尘满面，鬓如霜。夜来幽梦忽还乡，小轩窗，正梳妆。"
        "相顾无言，惟有泪千行。料得年年肠断处，明月夜，短松冈。",
    ]


def builtin_corpus() -> str:
    poems = []
    poems += _five_char_quatrains()
    poems += _seven_char_quatrains()
    poems += _five_char_lushi()
    poems += _seven_char_lushi()
    poems += _long_poems_and_ci()
    return "\n".join(poems) + "\n"


def try_download_chinese_poetry(num_tang_files: int = 60, num_song_files: int = 30) -> str:
    """从公开仓库 chinese-poetry/chinese-poetry 下载唐诗 + 宋词数据。

    项目地址：https://github.com/chinese-poetry/chinese-poetry
    许可：MIT（数据源来自《全唐诗》《全宋词》等公有领域作品）
    """
    import urllib.request
    import urllib.parse
    import json

    base = "https://raw.githubusercontent.com/chinese-poetry/chinese-poetry/master/"
    out_lines = []
    folders_files = []
    for i in range(num_tang_files):
        folders_files.append(("全唐诗", f"poet.tang.{i * 1000}.json", "tang"))
    for i in range(num_song_files):
        folders_files.append(("宋词", f"ci.song.{i * 1000}.json", "song"))

    for folder, fname, tag in folders_files:
        url = base + urllib.parse.quote(f"{folder}/{fname}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "mini-gpt-poetry/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                raw = r.read()
            data = json.loads(raw.decode("utf-8"))
            cnt = 0
            for p in data:
                paragraphs = p.get("paragraphs", [])
                text = "".join(paragraphs).replace("\n", "").strip()
                if 12 <= len(text) <= 120:
                    out_lines.append(text)
                    cnt += 1
            print(f"  [downloaded] {tag}/{fname}: {cnt} poems")
        except Exception as e:
            print(f"  [skip] {fname}: {e}")
            continue

    if not out_lines:
        return ""
    return "\n".join(out_lines) + "\n"


def _write_v6(out_abs: str, unique_lines: list[str]) -> None:
    """给诗句列表加格式前缀并写入文件，同时打印体裁分布"""
    from tokenizer import BOS_TOKEN, EOS_TOKEN
    genre_cnt = Counter()
    wrapped = []
    for l in unique_lines:
        fmt_tok = classify_poem(l)
        genre_cnt[fmt_tok if fmt_tok else "other"] += 1
        wrapped.append(BOS_TOKEN + fmt_tok + l + EOS_TOKEN)
    text_out = "".join(wrapped)
    with open(out_abs, "w", encoding="utf-8") as f:
        f.write(text_out)
    n_chars = len(text_out)
    n_vocab = len(set(text_out))
    total = len(unique_lines)
    print(f"\n[ok] 已写入 {out_abs}")
    print(f"[ok] 字符数: {n_chars:,}, 诗数: {total:,}, 不同字符数: {n_vocab:,}")
    print(f"\n[体裁分布]")
    for label, tok in [("五言绝句 [5JJ]", FMT_5JJ), ("七言绝句 [7JJ]", FMT_7JJ),
                        ("五言律诗 [5LV]", FMT_5LV), ("七言律诗 [7LV]", FMT_7LV),
                        ("其他/词/长诗", "other")]:
        key = tok if tok else "other"
        n = genre_cnt.get(key, 0)
        print(f"  {label}: {n:,} 首 ({n/total*100:.1f}%)")


def build_from_existing(existing_path: str) -> list[str] | None:
    """从已有的 poetry.txt（v4/v5 数据，含 BOS/EOS）派生 v6 语料。

    好处：与 v5 使用完全相同的诗集，唯一差异是格式前缀 token，
    保证 v5 vs v6 对比公平（消融实验）。

    Returns:
        诗句列表（不含 BOS/EOS），或 None（文件不存在）
    """
    from tokenizer import BOS_TOKEN, EOS_TOKEN
    if not os.path.exists(existing_path):
        return None
    with open(existing_path, "r", encoding="utf-8") as f:
        raw = f.read()
    # v4+ 数据用 BOS...EOS 包裹，直接拼接
    if EOS_TOKEN not in raw:
        return None
    poems = []
    for chunk in raw.split(EOS_TOKEN):
        p = chunk.replace(BOS_TOKEN, "").strip()
        if p:
            poems.append(p)
    return poems


def main() -> None:
    out_abs = os.path.abspath(OUT_PATH)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)

    # 快速路径：若已有 poetry.txt（v5 训练数据），直接派生，保证语料一致
    existing_path = os.path.join(os.path.dirname(out_abs), "poetry.txt")
    reuse = os.environ.get("POETRY_REUSE", "1") == "1"
    if reuse:
        existing = build_from_existing(existing_path)
        if existing:
            print(f"[step] 复用已有语料 {existing_path}（与 v5 相同，仅加格式前缀）")
            print(f"  共 {len(existing):,} 首")
            _write_v6(out_abs, existing)
            return
        else:
            print("[step] 未找到已有 poetry.txt，走完整下载流程...")

    print("[step] 加载内置精选语料...")
    text = builtin_corpus()
    print(f"  内置语料: {len(text)} 字符, {text.count(chr(10))} 首")

    n_tang = int(os.environ.get("POETRY_DL_TANG", "60"))
    n_song = int(os.environ.get("POETRY_DL_SONG", "30"))
    if n_tang + n_song > 0:
        print(f"[step] 尝试下载 chinese-poetry 数据（唐诗 {n_tang} + 宋词 {n_song}）...")
        try:
            extra = try_download_chinese_poetry(num_tang_files=n_tang, num_song_files=n_song)
            if extra:
                text = text + extra
                print(f"  网络语料: 新增 {len(extra)} 字符")
        except Exception as e:
            print(f"  [fallback] 下载失败，使用内置语料：{e}")

    bad = set("\r\t")
    text = "".join(ch for ch in text if ch not in bad)

    def strip_annotations(s: str) -> str:
        for _ in range(5):
            new = re.sub(r"[（(][^（）()]{0,200}[）)]", "", s)
            new = re.sub(r"《[^《》]{0,80}》", "", new)
            new = re.sub(r"【[^【】]{0,80}】", "", new)
            new = re.sub(r"\[[^\[\]]{0,80}\]", "", new)
            if new == s:
                break
            s = new
        for ch in "（）()《》【】[]":
            s = s.replace(ch, "")
        return s.strip()
    text = "\n".join(strip_annotations(l) for l in text.split("\n"))

    try:
        from opencc import OpenCC
        before = len(set(text))
        text = OpenCC("t2s").convert(text)
        after = len(set(text))
        print(f"[step] 繁简转换: vocab {before} -> {after}")
    except ImportError:
        print("[warn] 未安装 OpenCC，跳过繁简转换。建议: pip install OpenCC")

    lines = [l for l in text.split("\n") if l.strip()]
    before_n = len(lines)
    seen, unique_lines = set(), []
    for l in lines:
        l = l.replace("\n", "").replace("\r", "").strip()
        if l and l not in seen:
            seen.add(l)
            unique_lines.append(l)
    print(f"[step] 去重: {before_n} -> {len(unique_lines)} 首")

    cnt = Counter()
    for l in unique_lines:
        cnt.update(l)
    min_freq = int(os.environ.get("POETRY_MIN_FREQ", "3"))
    rare = {ch for ch, c in cnt.items() if c < min_freq}
    placeholder = "□"
    if rare:
        unique_lines = [
            "".join(placeholder if ch in rare else ch for ch in l)
            for l in unique_lines
        ]
        print(f"[step] 低频字过滤 (freq<{min_freq}): 移除 {len(rare)} 个稀有字符")

    def keep_line(l: str) -> bool:
        if not l:
            return False
        p_ratio = l.count(placeholder) / len(l)
        return p_ratio < 0.2 and 12 <= len(l) <= 120
    before_n = len(unique_lines)
    unique_lines = [l for l in unique_lines if keep_line(l)]
    print(f"[step] 过滤噪声诗: {before_n} -> {len(unique_lines)} 首")

    _write_v6(out_abs, unique_lines)


if __name__ == "__main__":
    main()

"""数据准备脚本

策略：
1. 优先尝试从公开来源下载更多唐诗语料
2. 网络不通时，使用内置精选语料
3. 输出到 data/poetry.txt

数据来源说明：
- 内置语料为公有领域作品（如《全唐诗》《唐诗三百首》等的经典篇目）
- 不存在版权风险（公有领域古籍，MIT 整理数据）
"""
from __future__ import annotations
import os
import sys

OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "poetry.txt")


# ----------------- 语料分组 -----------------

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
        "鹅鹅鹅，曲项向天歌。白毛浮绿水，红掌拨清波。",
        "鸣筝金粟柱，素手玉房前。欲得周郎顾，时时误拂弦。",
        "迟日江山丽，春风花草香。泥融飞燕子，沙暖睡鸳鸯。",
        "江碧鸟逾白，山青花欲燃。今春看又过，何日是归年。",
        "渡远荆门外，来从楚国游。山随平野尽，江入大荒流。",
        "明月松间照，清泉石上流。竹喧归浣女，莲动下渔舟。",
        "野旷天低树，江清月近人。移舟泊烟渚，日暮客愁新。",
        "墙角数枝梅，凌寒独自开。遥知不是雪，为有暗香来。",
        "好雨知时节，当春乃发生。随风潜入夜，润物细无声。",
    ]


def _seven_char_quatrains() -> list:
    """七言绝句与七律精选"""
    return [
        "两个黄鹂鸣翠柳，一行白鹭上青天。窗含西岭千秋雪，门泊东吴万里船。",
        "黄四娘家花满蹊，千朵万朵压枝低。留连戏蝶时时舞，自在娇莺恰恰啼。",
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
        "大漠孤烟直，长河落日圆。萧关逢候骑，都护在燕然。",
        "曲径通幽处，禅房花木深。山光悦鸟性，潭影空人心。",
        "相见时难别亦难，东风无力百花残。春蚕到死丝方尽，蜡炬成灰泪始干。",
        "君问归期未有期，巴山夜雨涨秋池。何当共剪西窗烛，却话巴山夜雨时。",
        "锦瑟无端五十弦，一弦一柱思华年。庄生晓梦迷蝴蝶，望帝春心托杜鹃。",
        "山外青山楼外楼，西湖歌舞几时休。暖风熏得游人醉，直把杭州作汴州。",
        "去年今日此门中，人面桃花相映红。人面不知何处去，桃花依旧笑春风。",
        "孤山寺北贾亭西，水面初平云脚低。几处早莺争暖树，谁家新燕啄春泥。",
        "乱花渐欲迷人眼，浅草才能没马蹄。最爱湖东行不足，绿杨阴里白沙堤。",
        "稻花香里说丰年，听取蛙声一片。七八个星天外，两三点雨山前。",
        "凤凰台上凤凰游，凤去台空江自流。吴宫花草埋幽径，晋代衣冠成古丘。",
        "三山半落青天外，二水中分白鹭洲。总为浮云能蔽日，长安不见使人愁。",
        "停车坐爱枫林晚，霜叶红于二月花。远上寒山石径斜，白云生处有人家。",
        "千锤万凿出深山，烈火焚烧若等闲。粉骨碎身浑不怕，要留清白在人间。",
        "咬定青山不放松，立根原在破岩中。千磨万击还坚劲，任尔东西南北风。",
        "梅须逊雪三分白，雪却输梅一段香。",
        "无言独上西楼，月如钩。寂寞梧桐深院锁清秋。",
        "风急天高猿啸哀，渚清沙白鸟飞回。无边落木萧萧下，不尽长江滚滚来。",
        "万里悲秋常作客，百年多病独登台。艰难苦恨繁霜鬓，潦倒新停浊酒杯。",
        "丞相祠堂何处寻，锦官城外柏森森。映阶碧草自春色，隔叶黄鹂空好音。",
        "三顾频烦天下计，两朝开济老臣心。出师未捷身先死，长使英雄泪满襟。",
        "正是江南好风景，落花时节又逢君。岐王宅里寻常见，崔九堂前几度闻。",
        "海内存知己，天涯若比邻。无为在歧路，儿女共沾巾。",
        "海上生明月，天涯共此时。情人怨遥夜，竟夕起相思。",
        "灭烛怜光满，披衣觉露滋。不堪盈手赠，还寝梦佳期。",
    ]


def _long_poems_and_ci() -> list:
    """长诗与词作"""
    return [
        "君不见黄河之水天上来，奔流到海不复回。君不见高堂明镜悲白发，朝如青丝暮成雪。"
        "人生得意须尽欢，莫使金樽空对月。天生我材必有用，千金散尽还复来。"
        "烹羊宰牛且为乐，会须一饮三百杯。岑夫子，丹丘生，将进酒，杯莫停。",
        "蜀道之难，难于上青天。蚕丛及鱼凫，开国何茫然。尔来四万八千岁，不与秦塞通人烟。"
        "西当太白有鸟道，可以横绝峨眉巅。地崩山摧壮士死，然后天梯石栈相钩连。",
        "云想衣裳花想容，春风拂槛露华浓。若非群玉山头见，会向瑶台月下逢。",
        "举杯邀明月，对影成三人。月既不解饮，影徒随我身。暂伴月将影，行乐须及春。",
        "今人不见古时月，今月曾经照古人。古人今人若流水，共看明月皆如此。",
        "欲渡黄河冰塞川，将登太行雪满山。闲来垂钓碧溪上，忽复乘舟梦日边。"
        "行路难，行路难，多歧路，今安在。长风破浪会有时，直挂云帆济沧海。",
        "抽刀断水水更流，举杯消愁愁更愁。人生在世不称意，明朝散发弄扁舟。",
        "明月几时有，把酒问青天。不知天上宫阙，今夕是何年。"
        "我欲乘风归去，又恐琼楼玉宇，高处不胜寒。起舞弄清影，何似在人间。"
        "转朱阁，低绮户，照无眠。不应有恨，何事长向别时圆。"
        "人有悲欢离合，月有阴晴圆缺，此事古难全。但愿人长久，千里共婵娟。",
        "十年生死两茫茫，不思量，自难忘。千里孤坟，无处话凄凉。"
        "纵使相逢应不识，尘满面，鬓如霜。夜来幽梦忽还乡，小轩窗，正梳妆。"
        "相顾无言，惟有泪千行。料得年年肠断处，明月夜，短松冈。",
        "枯藤老树昏鸦，小桥流水人家，古道西风瘦马。夕阳西下，断肠人在天涯。",
        "怒发冲冠，凭栏处，潇潇雨歇。抬望眼，仰天长啸，壮怀激烈。"
        "三十功名尘与土，八千里路云和月。莫等闲，白了少年头，空悲切。"
        "靖康耻，犹未雪。臣子恨，何时灭。驾长车，踏破贺兰山缺。"
        "壮志饥餐胡虏肉，笑谈渴饮匈奴血。待从头，收拾旧山河，朝天阙。",
        "去年元夜时，花市灯如昼。月上柳梢头，人约黄昏后。"
        "今年元夜时，月与灯依旧。不见去年人，泪湿春衫袖。",
        "众里寻他千百度，蓦然回首，那人却在灯火阑珊处。",
        "采菊东篱下，悠然见南山。山气日夕佳，飞鸟相与还。"
        "此中有真意，欲辨已忘言。",
        "结庐在人境，而无车马喧。问君何能尔，心远地自偏。",
        "三万里河东入海，五千仞岳上摩天。遗民泪尽胡尘里，南望王师又一年。",
        "死去元知万事空，但悲不见九州同。王师北定中原日，家祭无忘告乃翁。",
        "僵卧孤村不自哀，尚思为国戍轮台。夜阑卧听风吹雨，铁马冰河入梦来。",
        "山重水复疑无路，柳暗花明又一村。莫笑农家腊酒浑，丰年留客足鸡豚。",
        "国破山河在，城春草木深。感时花溅泪，恨别鸟惊心。"
        "烽火连三月，家书抵万金。白头搔更短，浑欲不胜簪。",
        "岱宗夫如何，齐鲁青未了。造化钟神秀，阴阳割昏晓。"
        "荡胸生层云，决眦入归鸟。会当凌绝顶，一览众山小。",
        "前不见古人，后不见来者。念天地之悠悠，独怆然而涕下。",
        "落红不是无情物，化作春泥更护花。",
        "身无彩凤双飞翼，心有灵犀一点通。",
        "在天愿作比翼鸟，在地愿为连理枝。天长地久有时尽，此恨绵绵无绝期。",
        "千呼万唤始出来，犹抱琵琶半遮面。转轴拨弦三两声，未成曲调先有情。",
        "天生丽质难自弃，一朝选在君王侧。回眸一笑百媚生，六宫粉黛无颜色。",
        "迟迟钟鼓初长夜，耿耿星河欲曙天。鸳鸯瓦冷霜华重，翡翠衾寒谁与共。",
    ]


def _frontier_and_misc() -> list:
    """边塞、田园、其他主题"""
    return [
        "渭水东流去，何时到雍州。凭添两行泪，寄向故园流。",
        "故关衰草遍，离别自堪悲。路出寒云外，人归暮雪时。",
        "天阶夜色凉如水，卧看牵牛织女星。",
        "银烛秋光冷画屏，轻罗小扇扑流萤。",
        "玉颜不及寒鸦色，犹带昭阳日影来。",
        "秋阴不散霜飞晚，留得枯荷听雨声。",
        "细雨鱼儿出，微风燕子斜。城中十万户，此地两三家。",
        "孤帆一片日边来，长风万里送秋雁，对此可以酣高楼。",
        "白日放歌须纵酒，青春作伴好还乡。即从巴峡穿巫峡，便下襄阳向洛阳。",
        "莫等闲，白了少年头，空悲切。",
        "请君试问东流水，别意与之谁短长。",
        "云青青兮欲雨，水澹澹兮生烟。",
        "桃花一簇开无主，可爱深红爱浅红。",
        "千秋万岁名，寂寞身后事。",
        "宁可枝头抱香死，何曾吹落北风中。",
        "不是花中偏爱菊，此花开尽更无花。",
        "纸上得来终觉浅，绝知此事要躬行。",
        "问渠那得清如许，为有源头活水来。",
        "横看成岭侧成峰，远近高低各不同。不识庐山真面目，只缘身在此山中。",
        "等闲识得东风面，万紫千红总是春。",
        "胜日寻芳泗水滨，无边光景一时新。",
        "二月春风似剪刀，碧玉妆成一树高。",
        "不知细叶谁裁出，二月春风似剪刀。",
        "草长莺飞二月天，拂堤杨柳醉春烟。",
        "儿童散学归来早，忙趁东风放纸鸢。",
        "篱落疏疏一径深，树头花落未成阴。",
        "儿童急走追黄蝶，飞入菜花无处寻。",
        "梅子金黄杏子肥，麦花雪白菜花稀。",
        "日长篱落无人过，惟有蜻蜓蛱蝶飞。",
        "毕竟西湖六月中，风光不与四时同。",
        "接天莲叶无穷碧，映日荷花别样红。",
        "泉眼无声惜细流，树阴照水爱晴柔。",
        "小荷才露尖尖角，早有蜻蜓立上头。",
        "千门万户曈曈日，总把新桃换旧符。",
        "爆竹声中一岁除，春风送暖入屠苏。",
        "清明时节雨纷纷，路上行人欲断魂。",
        "借问酒家何处有，牧童遥指杏花村。",
        "南朝四百八十寺，多少楼台烟雨中。",
        "千里莺啼绿映红，水村山郭酒旗风。",
        "商女不知亡国恨，隔江犹唱后庭花。",
        "烟笼寒水月笼沙，夜泊秦淮近酒家。",
        "春风又绿江南岸，明月何时照我还。",
        "京口瓜洲一水间，钟山只隔数重山。",
        "不识庐山真面目，只缘身在此山中。",
        "醉里挑灯看剑，梦回吹角连营。",
        "了却君王天下事，赢得生前身后名。可怜白发生。",
        "醉翁之意不在酒，在乎山水之间也。",
    ]


def builtin_corpus() -> str:
    """合并所有内置语料"""
    poems = []
    poems += _five_char_quatrains()
    poems += _seven_char_quatrains()
    poems += _long_poems_and_ci()
    poems += _frontier_and_misc()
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
    # 全唐诗：poet.tang.0.json ... poet.tang.57000.json，间隔 1000
    for i in range(num_tang_files):
        folders_files.append(("全唐诗", f"poet.tang.{i * 1000}.json", "tang"))
    # 宋词：ci.song.0.json ...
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


def main() -> None:
    out_abs = os.path.abspath(OUT_PATH)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    print("[step] 加载内置精选语料...")
    text = builtin_corpus()
    print(f"  内置语料: {len(text)} 字符, {text.count(chr(10))} 首")

    # 默认下载 60 个唐诗 + 30 个宋词文件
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

    # 清理诗后注释（《》【】（） 内的内容往往是出处/异体字提示，对生成无益）
    import re
    def strip_annotations(s: str) -> str:
        # 反复移除最内层括号，处理嵌套
        for _ in range(5):
            new = re.sub(r"[（(][^（）()]{0,200}[）)]", "", s)
            new = re.sub(r"《[^《》]{0,80}》", "", new)
            new = re.sub(r"【[^【】]{0,80}】", "", new)
            new = re.sub(r"\[[^\[\]]{0,80}\]", "", new)
            if new == s:
                break
            s = new
        # 残留的孤立括号字符
        for ch in "（）()《》【】[]":
            s = s.replace(ch, "")
        # 移除前后空白
        return s.strip()
    text = "\n".join(strip_annotations(l) for l in text.split("\n"))

    # 繁简转换（Apache-2.0 OpenCC）
    try:
        from opencc import OpenCC
        before = len(set(text))
        text = OpenCC("t2s").convert(text)
        after = len(set(text))
        print(f"[step] 繁简转换: vocab {before} -> {after}")
    except ImportError:
        print("[warn] 未安装 OpenCC，跳过繁简转换。建议: pip install OpenCC")

    # 数据去重：按行去重，避免训练/验证集泄漏
    lines = [l for l in text.split("\n") if l.strip()]
    # 清理每行内部可能残留的换行/回车 + 去重
    before_n = len(lines)
    seen, unique_lines = set(), []
    for l in lines:
        l = l.replace("\n", "").replace("\r", "").strip()
        if l and l not in seen:
            seen.add(l)
            unique_lines.append(l)
    print(f"[step] 去重: {before_n} -> {len(unique_lines)} 首")

    # v3: 字符过滤 —— 出现次数 < min_freq 的字符替换为占位符 □，进一步压缩词表
    from collections import Counter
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

    # v4: 过滤 □ 占位符过多的诗（>20% 字符是占位符），它们噪声太大
    def keep_line(l: str) -> bool:
        if not l:
            return False
        p_ratio = l.count(placeholder) / len(l)
        return p_ratio < 0.2 and 12 <= len(l) <= 120
    before_n = len(unique_lines)
    unique_lines = [l for l in unique_lines if keep_line(l)]
    print(f"[step] 过滤噪声诗: {before_n} -> {len(unique_lines)} 首")

    # v4 关键改动：用 <BOS>/<EOS> 包裹每首诗，并用 <EOS><BOS> 直接连接
    # 不再使用 \n 分隔 → \n 不会进入词表 → 模型不可能在诗内部生成换行
    from tokenizer import BOS_TOKEN, EOS_TOKEN
    wrapped = [BOS_TOKEN + l + EOS_TOKEN for l in unique_lines]
    text = "".join(wrapped)  # 直接拼接，不加 \n

    with open(out_abs, "w", encoding="utf-8") as f:
        f.write(text)
    n_chars = len(text)
    n_vocab = len(set(text))
    print(f"\n[ok] 已写入 {out_abs}")
    print(f"[ok] 字符数: {n_chars:,}, 行数: {len(unique_lines):,}, 不同字符数: {n_vocab:,}")
    print(f"[ok] 已为每首诗包裹 <BOS>/<EOS> 边界 token")


if __name__ == "__main__":
    main()

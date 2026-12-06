"""命令行交互界面 —— 给 prompt 续写

用法：
    python src/chat.py
然后按提示输入开头文本。
特殊指令：
    :q              退出
    :temp 0.8       设置温度
    :k 10           设置 top-k（设 0 表示关闭）
    :p 0.9          设置 top-p（设 0 表示关闭）
    :len 80         设置生成长度
    :show           显示当前参数
"""
from __future__ import annotations
import os
import sys
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from config import ModelConfig, TrainConfig, device_info
from tokenizer import CharTokenizer
from model import MiniGPT
from format_poem import pretty


def main():
    tcfg = TrainConfig()
    tok_path = os.path.join(os.path.dirname(tcfg.ckpt_path), "tokenizer.json")
    tokenizer = CharTokenizer.load(tok_path)
    ckpt = torch.load(tcfg.ckpt_path, map_location=tcfg.device, weights_only=False)
    mcfg = ModelConfig(**ckpt["model_config"])
    model = MiniGPT(mcfg).to(tcfg.device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    print(f"Device: {device_info(tcfg.device)}")
    print(f"Loaded checkpoint @ step={ckpt.get('step')}, val_loss={ckpt.get('val_loss'):.4f}")
    print("输入 :q 退出，:show 查看参数，:help 查看说明\n")

    state = {"temp": 0.9, "k": 20, "p": 0.0, "len": 80, "rep": 1.15}

    def show():
        print(f"  temperature={state['temp']} | top_k={state['k']} | top_p={state['p']} | "
              f"rep_penalty={state['rep']} | len={state['len']}")

    show()
    use_bos_eos = "\uE000" in tokenizer.stoi and "\uE001" in tokenizer.stoi

    while True:
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in (":q", ":quit", ":exit"):
            break
        if line == ":help":
            print(__doc__)
            continue
        if line == ":show":
            show()
            continue
        if line.startswith(":temp "):
            state["temp"] = float(line.split()[1]); show(); continue
        if line.startswith(":k "):
            state["k"] = int(line.split()[1]); show(); continue
        if line.startswith(":p "):
            state["p"] = float(line.split()[1]); show(); continue
        if line.startswith(":rep "):
            state["rep"] = float(line.split()[1]); show(); continue
        if line.startswith(":len "):
            state["len"] = int(line.split()[1]); show(); continue

        if use_bos_eos:
            input_ids = [tokenizer.bos_id] + tokenizer.encode(line)
        else:
            input_ids = tokenizer.encode(line)
        ids = torch.tensor([input_ids], dtype=torch.long, device=tcfg.device)
        kwargs = dict(temperature=state["temp"], repetition_penalty=state["rep"])
        if state["k"] > 0:
            kwargs["top_k"] = state["k"]
        if 0 < state["p"] < 1:
            kwargs["top_p"] = state["p"]
        if use_bos_eos:
            kwargs["eos_id"] = tokenizer.eos_id
            kwargs["min_new_tokens"] = 12
        out = model.generate(ids, max_new_tokens=state["len"], **kwargs)
        text = tokenizer.decode(out[0].tolist())
        print(pretty(text, max_line=20))


if __name__ == "__main__":
    main()

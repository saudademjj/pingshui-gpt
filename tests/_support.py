"""测试公共支撑：把 src/ 加入 import 路径。

所有测试模块在最顶部 `from _support import SRC` 或直接 `import _support`
即可让 `import tokenizer` 等源码模块可用。无需安装为包，零额外依赖。
"""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(_HERE, "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

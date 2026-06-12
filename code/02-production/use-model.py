"""
企业级 LLM 调用示例。

主逻辑在 ask_llm_stream()，本文件只负责启动和打印。
配置 / 重试 / 日志 细节见 settings.py、llm_factory.py。
"""

import logging
import sys

from llm_factory import ask_llm_stream
from settings import Settings


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def main() -> int:
    settings = Settings()
    setup_logging(settings.log_level)

    for token in ask_llm_stream("用一句话介绍你自己", settings):
        print(token, end="", flush=True)
    print()

    return 0


def run() -> int:
    """外层兜底：把异常翻译成退出码，不污染主逻辑。"""
    try:
        return main()
    except ValueError as exc:
        print(f"配置错误: {exc}", file=sys.stderr)
        return 1
    except Exception:
        logging.exception("调用失败")
        return 2


if __name__ == "__main__":
    raise SystemExit(run())
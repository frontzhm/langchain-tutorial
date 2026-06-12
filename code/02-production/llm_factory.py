"""LLM 客户端工厂：统一创建、重试、日志，业务层只关心 invoke / stream。"""

import logging
import time
from collections.abc import Iterator
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from settings import Settings

logger = logging.getLogger(__name__)


def create_chat_model(settings: Settings) -> BaseChatModel:
    """企业场景优先 ChatOpenAI：参数显式、多服务商并存、行为可预期。"""
    api_key, base_url = settings.api_key_and_base_url()

    logger.info(
        "init llm provider=%s model=%s base_url=%s key=%s",
        settings.llm_provider.value,
        settings.model,
        base_url,
        settings.masked_api_key(),
    )

    return ChatOpenAI(
        api_key=api_key,
        base_url=base_url,
        model=settings.model,
        temperature=settings.temperature,
        timeout=settings.timeout,
        max_retries=settings.max_retries,
    )


class LLMService:
    def __init__(self, llm: BaseChatModel, settings: Settings) -> None:
        self._llm = llm
        self._settings = settings

    @retry(
        retry=retry_if_exception_type((TimeoutError, ConnectionError, OSError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    def invoke(self, prompt: str, **kwargs: Any) -> str:
        started = time.perf_counter()
        logger.info("llm request start model=%s prompt_len=%d", self._settings.model, len(prompt))

        try:
            response = self._llm.invoke([HumanMessage(content=prompt)], **kwargs)
            content = response.content if isinstance(response.content, str) else str(response.content)
        except Exception:
            logger.exception("llm request failed model=%s", self._settings.model)
            raise

        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "llm request success model=%s elapsed_ms=%.1f response_len=%d",
            self._settings.model,
            elapsed_ms,
            len(content),
        )
        return content

    def stream(self, prompt: str, **kwargs: Any) -> Iterator[str]:
        started = time.perf_counter()
        logger.info("llm stream start model=%s prompt_len=%d", self._settings.model, len(prompt))

        total_len = 0
        try:
            for chunk in self._llm.stream([HumanMessage(content=prompt)], **kwargs):
                text = chunk.content if isinstance(chunk.content, str) else str(chunk.content or "")
                if text:
                    total_len += len(text)
                    yield text
        except Exception:
            logger.exception("llm stream failed model=%s", self._settings.model)
            raise

        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "llm stream success model=%s elapsed_ms=%.1f response_len=%d",
            self._settings.model,
            elapsed_ms,
            total_len,
        )


def ask_llm(prompt: str, settings: Settings | None = None) -> str:
    """一次性返回完整答案。"""
    cfg = settings or Settings()
    llm = create_chat_model(cfg)
    service = LLMService(llm, cfg)
    return service.invoke(prompt)


def ask_llm_stream(prompt: str, settings: Settings | None = None) -> Iterator[str]:
    """流式返回答案，逐 token 产出。"""
    cfg = settings or Settings()
    llm = create_chat_model(cfg)
    service = LLMService(llm, cfg)
    yield from service.stream(prompt)
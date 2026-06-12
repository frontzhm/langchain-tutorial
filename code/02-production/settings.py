"""集中管理配置：密钥从环境变量读取，启动时校验，禁止硬编码。"""

from enum import Enum

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Provider(str, Enum):
    SILICON = "silicon"
    BAILIAN = "bailian"
    DEEPSEEK = "deepseek"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: Provider = Field(default=Provider.SILICON, alias="LLM_PROVIDER")

    SILICON_API_KEY: str | None = Field(default=None, alias="SILICON_API_KEY")
    silicon_base_url: str = Field(
        default="https://api.siliconflow.cn/v1",
        alias="SILICON_BASE_URL",
    )

    dashscope_key: str | None = Field(default=None, alias="DASHSCOPE_KEY")
    deepseek_key: str | None = Field(default=None, alias="DEEPSEEK_KEY")

    model: str = Field(default="deepseek-ai/DeepSeek-V3", alias="LLM_MODEL")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0, alias="LLM_TEMPERATURE")
    timeout: float = Field(default=60.0, gt=0, alias="LLM_TIMEOUT")
    max_retries: int = Field(default=3, ge=0, le=10, alias="LLM_MAX_RETRIES")

    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    @field_validator("llm_provider", mode="before")
    @classmethod
    def normalize_provider(cls, value: str | Provider) -> Provider:
        if isinstance(value, Provider):
            return value
        return Provider(value.strip().lower())

    def api_key_and_base_url(self) -> tuple[str, str]:
        match self.llm_provider:
            case Provider.SILICON:
                if not self.SILICON_API_KEY:
                    raise ValueError("缺少 SILICON_API_KEY，请配置环境变量或 .env")
                return self.SILICON_API_KEY, self.silicon_base_url
            case Provider.BAILIAN:
                if not self.dashscope_key:
                    raise ValueError("缺少 DASHSCOPE_KEY，请配置环境变量或 .env")
                return (
                    self.dashscope_key,
                    "https://dashscope.aliyuncs.com/compatible-mode/v1",
                )
            case Provider.DEEPSEEK:
                if not self.deepseek_key:
                    raise ValueError("缺少 DEEPSEEK_KEY，请配置环境变量或 .env")
                return self.deepseek_key, "https://api.deepseek.com/v1"

    def masked_api_key(self) -> str:
        key, _ = self.api_key_and_base_url()
        if len(key) <= 8:
            return "***"
        return f"{key[:4]}...{key[-4:]}"
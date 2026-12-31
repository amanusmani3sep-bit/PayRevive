import os
from dataclasses import dataclass


def _parse_origins(raw: str) -> list[str]:
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


@dataclass(frozen=True)
class Settings:
    app_name: str = os.getenv("APP_NAME", "PayRevive API")
    app_version: str = os.getenv("APP_VERSION", "0.1.0")
    environment: str = os.getenv("ENVIRONMENT", "development")
    cors_origins: tuple[str, ...] = tuple(
        _parse_origins(os.getenv("CORS_ORIGINS", "http://localhost:3000"))
    )


settings = Settings()

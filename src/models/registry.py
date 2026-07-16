from typing import Optional

from src.models.base import BaseModelProvider


class ModelRegistry:
    _providers: dict[str, type[BaseModelProvider]] = {}
    _loaded: dict[str, BaseModelProvider] = {}

    @classmethod
    def register(cls, name: str, provider_cls: type[BaseModelProvider]) -> None:
        cls._providers[name] = provider_cls

    @classmethod
    def get_provider(cls, name: str) -> Optional[type[BaseModelProvider]]:
        return cls._providers.get(name)

    @classmethod
    def list_providers(cls) -> list[str]:
        return list(cls._providers.keys())

    @classmethod
    def list_loaded(cls) -> list[str]:
        return list(cls._loaded.keys())

    @classmethod
    def is_loaded(cls, model_id: str) -> bool:
        return model_id in cls._loaded

    @classmethod
    async def load(cls, model_id: str, provider_name: str, model_path: str, device: str = "auto") -> BaseModelProvider:
        if model_id in cls._loaded:
            return cls._loaded[model_id]
        provider_cls = cls._providers.get(provider_name)
        if provider_cls is None:
            msg = f"Unknown provider: {provider_name}"
            raise ValueError(msg)
        instance = provider_cls()
        await instance.load(model_path, device=device)
        cls._loaded[model_id] = instance
        return instance

    @classmethod
    def get(cls, model_id: str) -> Optional[BaseModelProvider]:
        return cls._loaded.get(model_id)

    @classmethod
    def get_first_loaded(cls) -> Optional[tuple[str, BaseModelProvider]]:
        for mid, inst in cls._loaded.items():
            return mid, inst
        return None

    @classmethod
    async def unload(cls, model_id: str) -> None:
        instance = cls._loaded.pop(model_id, None)
        if instance is not None:
            await instance.unload()

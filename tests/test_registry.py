import tempfile

import pytest

from src.models.base import BaseModelProvider
from src.models.registry import ModelRegistry


class DummyProvider(BaseModelProvider):
    async def load(self, model_path: str, device: str = "auto") -> None:
        pass

    async def infer(self, frame):
        return None

    async def unload(self) -> None:
        pass

    @property
    def config_schema(self) -> dict:
        return {}


@pytest.fixture(autouse=True)
def clean_registry():
    ModelRegistry._providers.clear()
    ModelRegistry._loaded.clear()


def test_register_and_list():
    ModelRegistry.register("dummy", DummyProvider)
    assert "dummy" in ModelRegistry.list_providers()


def test_get_provider():
    ModelRegistry.register("test_provider", DummyProvider)
    cls = ModelRegistry.get_provider("test_provider")
    assert cls is DummyProvider


def test_get_unknown_provider():
    assert ModelRegistry.get_provider("nonexistent") is None


@pytest.mark.asyncio
async def test_load_unload():
    ModelRegistry.register("load_test", DummyProvider)
    with tempfile.NamedTemporaryFile(suffix=".pt") as f:
        provider = await ModelRegistry.load("load_test_id", "load_test", f.name)
        assert isinstance(provider, DummyProvider)
        assert ModelRegistry.is_loaded("load_test_id")
        await ModelRegistry.unload("load_test_id")
        assert not ModelRegistry.is_loaded("load_test_id")

from dataclasses import dataclass, field

from src.utils.resize import ResizeConfig

resize_config = ResizeConfig()
task_configs: dict[str, dict] = {}


@dataclass
class EngineConfig:
    mode: str = "threaded"


engine_config = EngineConfig()

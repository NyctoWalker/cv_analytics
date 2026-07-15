from dataclasses import dataclass, asdict
from pathlib import Path
from urllib.request import urlretrieve

MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"


@dataclass
class ModelInfo:
    id: str
    provider: str
    family: str
    variant: str
    task: str
    params_m: float
    filename: str


MODEL_CATALOG: list[ModelInfo] = [
    # YOLOv8 Detection (n, s, m, l, x)
    ModelInfo(id="yolov8n",      provider="ultralytics", family="YOLOv8 Detection",      variant="nano",       task="detect",  params_m=3.2,  filename="yolov8n.pt"),
    ModelInfo(id="yolov8s",      provider="ultralytics", family="YOLOv8 Detection",      variant="small",      task="detect",  params_m=11.2, filename="yolov8s.pt"),
    ModelInfo(id="yolov8m",      provider="ultralytics", family="YOLOv8 Detection",      variant="medium",     task="detect",  params_m=25.9, filename="yolov8m.pt"),
    ModelInfo(id="yolov8l",      provider="ultralytics", family="YOLOv8 Detection",      variant="large",      task="detect",  params_m=43.7, filename="yolov8l.pt"),
    ModelInfo(id="yolov8x",      provider="ultralytics", family="YOLOv8 Detection",      variant="xlarge",     task="detect",  params_m=68.2, filename="yolov8x.pt"),
    # YOLOv8 Segmentation (n, s, m, l, x)
    ModelInfo(id="yolov8n-seg",  provider="ultralytics", family="YOLOv8 Segmentation",   variant="nano",       task="segment", params_m=3.4,  filename="yolov8n-seg.pt"),
    ModelInfo(id="yolov8s-seg",  provider="ultralytics", family="YOLOv8 Segmentation",   variant="small",      task="segment", params_m=11.8, filename="yolov8s-seg.pt"),
    ModelInfo(id="yolov8m-seg",  provider="ultralytics", family="YOLOv8 Segmentation",   variant="medium",     task="segment", params_m=27.3, filename="yolov8m-seg.pt"),
    ModelInfo(id="yolov8l-seg",  provider="ultralytics", family="YOLOv8 Segmentation",   variant="large",      task="segment", params_m=46.0, filename="yolov8l-seg.pt"),
    ModelInfo(id="yolov8x-seg",  provider="ultralytics", family="YOLOv8 Segmentation",   variant="xlarge",     task="segment", params_m=71.8, filename="yolov8x-seg.pt"),
    # YOLOv8 Pose (n, s, m, l, x)
    ModelInfo(id="yolov8n-pose", provider="ultralytics", family="YOLOv8 Pose",           variant="nano",       task="pose",    params_m=3.3,  filename="yolov8n-pose.pt"),
    ModelInfo(id="yolov8s-pose", provider="ultralytics", family="YOLOv8 Pose",           variant="small",      task="pose",    params_m=11.6, filename="yolov8s-pose.pt"),
    ModelInfo(id="yolov8m-pose", provider="ultralytics", family="YOLOv8 Pose",           variant="medium",     task="pose",    params_m=26.4, filename="yolov8m-pose.pt"),
    ModelInfo(id="yolov8l-pose", provider="ultralytics", family="YOLOv8 Pose",           variant="large",      task="pose",    params_m=44.4, filename="yolov8l-pose.pt"),
    ModelInfo(id="yolov8x-pose", provider="ultralytics", family="YOLOv8 Pose",           variant="xlarge",     task="pose",    params_m=69.4, filename="yolov8x-pose.pt"),
    # YOLOv11 Detection (n, s, m, l, x)
    ModelInfo(id="yolov11n",      provider="ultralytics", family="YOLOv11 Detection",    variant="nano",       task="detect",  params_m=2.6,  filename="yolo11n.pt"),
    ModelInfo(id="yolov11s",      provider="ultralytics", family="YOLOv11 Detection",    variant="small",      task="detect",  params_m=9.4,  filename="yolo11s.pt"),
    ModelInfo(id="yolov11m",      provider="ultralytics", family="YOLOv11 Detection",    variant="medium",     task="detect",  params_m=20.1, filename="yolo11m.pt"),
    ModelInfo(id="yolov11l",      provider="ultralytics", family="YOLOv11 Detection",    variant="large",      task="detect",  params_m=38.1, filename="yolo11l.pt"),
    ModelInfo(id="yolov11x",      provider="ultralytics", family="YOLOv11 Detection",    variant="xlarge",     task="detect",  params_m=56.9, filename="yolo11x.pt"),
    # YOLOv11 Segmentation (n, s, m, l, x)
    ModelInfo(id="yolov11n-seg",  provider="ultralytics", family="YOLOv11 Segmentation", variant="nano",       task="segment", params_m=2.9,  filename="yolo11n-seg.pt"),
    ModelInfo(id="yolov11s-seg",  provider="ultralytics", family="YOLOv11 Segmentation", variant="small",      task="segment", params_m=10.1, filename="yolo11s-seg.pt"),
    ModelInfo(id="yolov11m-seg",  provider="ultralytics", family="YOLOv11 Segmentation", variant="medium",     task="segment", params_m=22.0, filename="yolo11m-seg.pt"),
    ModelInfo(id="yolov11l-seg",  provider="ultralytics", family="YOLOv11 Segmentation", variant="large",      task="segment", params_m=52.0, filename="yolo11l-seg.pt"),
    ModelInfo(id="yolov11x-seg",  provider="ultralytics", family="YOLOv11 Segmentation", variant="xlarge",     task="segment", params_m=63.0, filename="yolo11x-seg.pt"),
    # YOLOv12 Detection (n, s, m, l, x)
    ModelInfo(id="yolo12n",       provider="ultralytics", family="YOLOv12 Detection",     variant="nano",       task="detect",  params_m=2.6,  filename="yolo12n.pt"),
    ModelInfo(id="yolo12s",       provider="ultralytics", family="YOLOv12 Detection",     variant="small",      task="detect",  params_m=9.4,  filename="yolo12s.pt"),
    ModelInfo(id="yolo12m",       provider="ultralytics", family="YOLOv12 Detection",     variant="medium",     task="detect",  params_m=20.2, filename="yolo12m.pt"),
    ModelInfo(id="yolo12l",       provider="ultralytics", family="YOLOv12 Detection",     variant="large",      task="detect",  params_m=38.2, filename="yolo12l.pt"),
    ModelInfo(id="yolo12x",       provider="ultralytics", family="YOLOv12 Detection",     variant="xlarge",     task="detect",  params_m=57.0, filename="yolo12x.pt"),
    # YOLOv12 Segmentation (n, s, m, l, x)
    ModelInfo(id="yolo12n-seg",   provider="ultralytics", family="YOLOv12 Segmentation",  variant="nano",       task="segment", params_m=2.9,  filename="yolo12n-seg.pt"),
    ModelInfo(id="yolo12s-seg",   provider="ultralytics", family="YOLOv12 Segmentation",  variant="small",      task="segment", params_m=10.2, filename="yolo12s-seg.pt"),
    ModelInfo(id="yolo12m-seg",   provider="ultralytics", family="YOLOv12 Segmentation",  variant="medium",     task="segment", params_m=22.1, filename="yolo12m-seg.pt"),
    ModelInfo(id="yolo12l-seg",   provider="ultralytics", family="YOLOv12 Segmentation",  variant="large",      task="segment", params_m=52.1, filename="yolo12l-seg.pt"),
    ModelInfo(id="yolo12x-seg",   provider="ultralytics", family="YOLOv12 Segmentation",  variant="xlarge",     task="segment", params_m=63.1, filename="yolo12x-seg.pt"),
    # YOLOv26 Detection (n, s, m, l, x)
    ModelInfo(id="yolo26n",       provider="ultralytics", family="YOLOv26 Detection",     variant="nano",       task="detect",  params_m=2.7,  filename="yolo26n.pt"),
    ModelInfo(id="yolo26s",       provider="ultralytics", family="YOLOv26 Detection",     variant="small",      task="detect",  params_m=9.5,  filename="yolo26s.pt"),
    ModelInfo(id="yolo26m",       provider="ultralytics", family="YOLOv26 Detection",     variant="medium",     task="detect",  params_m=20.3, filename="yolo26m.pt"),
    ModelInfo(id="yolo26l",       provider="ultralytics", family="YOLOv26 Detection",     variant="large",      task="detect",  params_m=38.3, filename="yolo26l.pt"),
    ModelInfo(id="yolo26x",       provider="ultralytics", family="YOLOv26 Detection",     variant="xlarge",     task="detect",  params_m=57.1, filename="yolo26x.pt"),
    # YOLOv26 Segmentation (n, s, m, l, x)
    ModelInfo(id="yolo26n-seg",   provider="ultralytics", family="YOLOv26 Segmentation",  variant="nano",       task="segment", params_m=3.0,  filename="yolo26n-seg.pt"),
    ModelInfo(id="yolo26s-seg",   provider="ultralytics", family="YOLOv26 Segmentation",  variant="small",      task="segment", params_m=10.3, filename="yolo26s-seg.pt"),
    ModelInfo(id="yolo26m-seg",   provider="ultralytics", family="YOLOv26 Segmentation",  variant="medium",     task="segment", params_m=22.2, filename="yolo26m-seg.pt"),
    ModelInfo(id="yolo26l-seg",   provider="ultralytics", family="YOLOv26 Segmentation",  variant="large",      task="segment", params_m=52.2, filename="yolo26l-seg.pt"),
    ModelInfo(id="yolo26x-seg",   provider="ultralytics", family="YOLOv26 Segmentation",  variant="xlarge",     task="segment", params_m=63.2, filename="yolo26x-seg.pt"),
]

_ULTRAYTICS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/{filename}"


class ModelDownloader:
    @classmethod
    def get_path(cls, filename: str) -> Path:
        return MODELS_DIR / filename

    @classmethod
    def ensure(cls, filename: str) -> Path:
        path = cls.get_path(filename)
        if path.exists():
            return path
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        url = _ULTRAYTICS_URL.format(filename=filename)
        print(f"Downloading {filename}...")
        urlretrieve(url, path)
        print(f"Downloaded {filename} to {path}")
        return path

    @classmethod
    def get_catalog(cls) -> list[dict]:
        return [asdict(m) for m in MODEL_CATALOG]

    @classmethod
    def find(cls, model_id: str) -> ModelInfo | None:
        return next((m for m in MODEL_CATALOG if m.id == model_id), None)

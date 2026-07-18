# Video Analytics Platform

Real-time video analysis server with MJPEG streaming, multi-engine pipeline (threaded/async/multiprocessing), YOLO model inference (detection/segmentation/pose/tracking), and web UI.

## Phases

| Phase | Status |
|-------|--------|
| Skeleton - server, streaming, player controls | Done |
| Model system, task types, class filtering, trackers | Done |
| Multi-engine pipeline (threaded, async, MP), live engine switch | MP inference broken |
| Other providers (SAM, MediaPipe, ONNX and other weights, custom models) | Not started |
| Whole video processing with output, charts, benchmarks | Not started |


---

# Платформа видеоаналитики

Real-time сервер для анализа видео с MJPEG стримом, альтернативными движками мультипроцессинга (threaded/async/multiprocessing), инференсом YOLO (детекция/сегментация/позы/трекинг) и веб-интерфейсом.

## Этапы

| Этап | Статус |
|------|--------|
| Фундамент - сервер, стриминг видеопотока, управление плеером | Готово |
| Модели, типы задач, фильтр классов, трекеры | Готово |
| Движки мультипроцессинга (threaded, async, MP), смена движка на лету | Мультипроцессинг не поддерживает инференс |
| Альтернативные провайдеры (SAM, MediaPipe, ONNX и другие веса, свои модели) | Не начато |
| Обработка целого видео с выводом результата, графики, бенчмарки  | Не начато |

---

*WIP — Work in progress / В разработке*

from enum import Enum
from threading import Lock
from typing import Optional


class PlayerState(Enum):
    STOPPED = "stopped"
    PLAYING = "playing"
    PAUSED = "paused"


class Player:
    def __init__(self) -> None:
        self._state = PlayerState.STOPPED
        self._position_sec: float = 0.0
        self._lock = Lock()

    @property
    def state(self) -> PlayerState:
        with self._lock:
            return self._state

    def play(self) -> None:
        with self._lock:
            self._state = PlayerState.PLAYING

    def pause(self) -> None:
        with self._lock:
            if self._state == PlayerState.PLAYING:
                self._state = PlayerState.PAUSED

    def resume(self) -> None:
        with self._lock:
            if self._state == PlayerState.PAUSED:
                self._state = PlayerState.PLAYING

    def stop(self) -> None:
        with self._lock:
            self._state = PlayerState.STOPPED
            self._position_sec = 0.0

    def seek(self, timestamp_sec: float) -> None:
        with self._lock:
            self._position_sec = max(0.0, timestamp_sec)

    @property
    def position_sec(self) -> float:
        with self._lock:
            return self._position_sec

    @position_sec.setter
    def position_sec(self, value: float) -> None:
        with self._lock:
            self._position_sec = max(0.0, value)

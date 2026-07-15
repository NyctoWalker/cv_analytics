import time

from src.utils.stats import Timer


def test_timer_measures_elapsed():
    t = Timer()
    with t:
        time.sleep(0.01)
    assert t.elapsed >= 0.01


def test_timer_elapsed_ms():
    t = Timer()
    with t:
        time.sleep(0.01)
    assert t.elapsed_ms >= 10.0

from src.video.player import Player, PlayerState


def test_initial_state():
    p = Player()
    assert p.state == PlayerState.STOPPED


def test_play():
    p = Player()
    p.play()
    assert p.state == PlayerState.PLAYING


def test_pause():
    p = Player()
    p.play()
    p.pause()
    assert p.state == PlayerState.PAUSED


def test_resume():
    p = Player()
    p.play()
    p.pause()
    p.resume()
    assert p.state == PlayerState.PLAYING


def test_stop():
    p = Player()
    p.play()
    p.stop()
    assert p.state == PlayerState.STOPPED
    assert p.position_sec == 0.0


def test_seek():
    p = Player()
    p.seek(10.5)
    assert p.position_sec == 10.5


def test_seek_negative():
    p = Player()
    p.seek(-5.0)
    assert p.position_sec == 0.0

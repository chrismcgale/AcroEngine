import numpy as np

from acro.liftoff.race import Gate, Route, Track, load_track, passages

ITEM = """<TrackBlueprint><itemID>{}</itemID><position><x>{}</x><y>0</y><z>{}</z></position>
<rotation><x>0</x><y>{}</y><z>0</z></rotation></TrackBlueprint>"""


def circle_track(radius=20.0):
    """Cones on a circle that starts at the origin along +x, with a gate each quarter turn."""
    angles = np.linspace(0, 2 * np.pi, 33)[1:-1]
    marks = np.array([[radius * np.sin(a), radius * (1 - np.cos(a)), 0.0] for a in angles])
    gates = [Gate(marks[i], np.array([np.cos(angles[i]), np.sin(angles[i]), 0.0]))
             for i in (7, 15, 23)]
    return Track(gates, marks)


def test_track_positions_and_gate_direction(tmp_path):
    items = ITEM.format("AirgateX", 3.0, 20.0, 90.0) + ITEM.format("DiscConeX", 0.0, 5.0, 0.0)
    (tmp_path / "t.xml").write_text(f"<Track><blueprints>{items}</blueprints></Track>")
    track = load_track(tmp_path / "t.xml")
    assert np.allclose(track.gates[0].centre, [20.0, -3.0, 0.0])  # Unity z ahead, x to the right
    assert np.allclose(track.gates[0].normal, [0.0, -1.0, 0.0])
    assert np.allclose(track.marks, [[5.0, 0.0, 0.0]])


def test_route_goes_through_the_gates_in_order():
    track = circle_track()
    route = Route(track, np.zeros(3), 0.0, speed=6.0, height=1.5, lateral=3.0)
    times = np.arange(0.0, route.duration, 0.02)
    p, v, _ = (np.array(x) for x in zip(*[route(t) for t in times], strict=True))
    got = passages(track, times, p, 0.0, 1.5, 3.0)
    assert [g for _, g, _, _ in got] == [0, 1, 2]
    speed = np.linalg.norm(v[:, :2], axis=1)
    assert speed.max() < 6.1
    lateral = speed**2 / 20.0
    assert lateral.max() < 3.3
    assert np.linalg.norm(v[-1]) < 0.05

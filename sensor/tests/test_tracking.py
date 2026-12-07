import pytest

import tracking
from tracking import TrackManager

DOOR = 2
MAIN = 0


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(tracking.time, "monotonic", c)
    return c


def door_tracker(**kwargs):
    kwargs.setdefault("door_handoff", True)
    return TrackManager([], lost_after=3.0, checkin_camera=DOOR, handoff_sec=10.0, **kwargs)


def ids_at_door(tm):
    return [p["person_id"] for p in tm.checkin_reply()["people"]]


def test_person_at_door_is_in_checkin_reply(clock):
    tm = door_tracker()
    tm.update_door(DOOR, [7])
    reply = tm.checkin_reply()
    assert len(reply["people"]) == 1
    assert reply["people"][0]["in_checkin_zone"] is True
    assert reply["tracks"][0]["camera_id"] == DOOR
    assert reply["tracks"][0]["track_id"] == 7


def test_door_people_are_not_on_the_map(clock):
    tm = door_tracker()
    tm.update_door(DOOR, [7])
    assert tm.people() == []
    assert tm.snapshot() == []


def test_with_door_camera_checkin_query_answers_who_is_at_the_door(clock):
    spot = [[400, 200], [600, 200], [600, 400], [400, 400]]
    tm = TrackManager(spot, lost_after=3.0, checkin_camera=DOOR)
    tm.update(MAIN, [(1, 500, 300)])
    # The map camera still marks people on the check-in spot...
    assert tm.people()[0]["in_checkin_zone"] is True
    # ...but checkin:query answers with the people at the door
    assert tm.checkin_reply()["people"] == []
    tm.update_door(DOOR, [7])
    assert len(tm.checkin_reply()["people"]) == 1


def test_person_is_handed_off_to_main_camera(clock):
    tm = door_tracker()
    tm.update_door(DOOR, [7])
    [door_pid] = ids_at_door(tm)

    clock.now += 4  # door camera lost them
    lost, gone = tm.pop_lost()
    assert gone == []  # not reported as lost while waiting

    clock.now += 2
    tm.update(MAIN, [(1, 500, 300)])
    assert tm.people()[0]["person_id"] == door_pid


def test_person_lost_if_nobody_takes_over(clock):
    tm = door_tracker()
    tm.update_door(DOOR, [7])
    [door_pid] = ids_at_door(tm)

    clock.now += 4
    tm.pop_lost()
    clock.now += 11  # hand-off window over
    _, gone = tm.pop_lost()
    assert gone == [door_pid]

    tm.update(MAIN, [(1, 500, 300)])
    assert tm.people()[0]["person_id"] != door_pid


def test_handoff_keeps_arrival_order(clock):
    tm = door_tracker()
    tm.update_door(DOOR, [7])
    clock.now += 1
    tm.update_door(DOOR, [7, 8])  # second person arrives while the first is still there
    first, second = ids_at_door(tm)

    clock.now += 3.5  # first one lost, second still seen 3.5 s ago -> lost too
    tm.pop_lost()

    tm.update(MAIN, [(1, 100, 100)])
    tm.update(MAIN, [(2, 900, 500)])
    by_track = {t["track_id"]: t["person_id"] for t in tm.snapshot()}
    assert by_track == {1: first, 2: second}


def test_no_handoff_while_still_at_door(clock):
    tm = door_tracker()
    tm.update_door(DOOR, [7])
    [door_pid] = ids_at_door(tm)
    tm.update(MAIN, [(1, 500, 300)])
    assert tm.people()[0]["person_id"] != door_pid


def test_entry_zone_limits_handoff(clock):
    tm = door_tracker(entry_zone=[[0, 0], [100, 0], [100, 100], [0, 100]])
    tm.update_door(DOOR, [7])
    [door_pid] = ids_at_door(tm)
    clock.now += 4
    tm.pop_lost()

    tm.update(MAIN, [(1, 500, 300)])  # outside the entry zone
    tm.update(MAIN, [(2, 50, 50)])    # inside
    by_track = {t["track_id"]: t["person_id"] for t in tm.snapshot()}
    assert by_track[1] != door_pid
    assert by_track[2] == door_pid


def test_new_track_id_at_same_spot_keeps_person(clock):
    tm = door_tracker()
    tm.update(MAIN, [(1, 500, 300)])
    [pid] = [p["person_id"] for p in tm.people()]

    clock.now += 0.5
    tm.update(MAIN, [(9, 520, 310)])  # tracker switched the id
    assert {t["person_id"] for t in tm.snapshot()} == {pid}


def test_person_comes_back_after_being_lost(clock):
    tm = door_tracker()
    tm.update(MAIN, [(1, 500, 300)])
    [pid] = [p["person_id"] for p in tm.people()]

    clock.now += 4
    _, gone = tm.pop_lost()
    assert gone == []  # not reported yet

    clock.now += 1
    tm.update(MAIN, [(9, 540, 320)])
    assert tm.people()[0]["person_id"] == pid
    clock.now += 5
    _, gone = tm.pop_lost()
    assert gone == []


def test_lost_person_is_reported_after_reid_window(clock):
    tm = door_tracker()
    tm.update(MAIN, [(1, 500, 300)])
    [pid] = [p["person_id"] for p in tm.people()]
    clock.now += 4
    tm.pop_lost()
    clock.now += 6
    _, gone = tm.pop_lost()
    assert gone == [pid]


def test_far_away_new_track_is_a_new_person(clock):
    tm = door_tracker()
    tm.update(MAIN, [(1, 500, 300)])
    clock.now += 0.5
    tm.update(MAIN, [(9, 900, 50)])
    assert len({t["person_id"] for t in tm.snapshot()}) == 2


def test_switched_track_id_does_not_steal_door_person(clock):
    tm = door_tracker()
    tm.update(MAIN, [(1, 500, 300)])  # someone already in the room
    [room_pid] = [p["person_id"] for p in tm.people()]
    tm.update_door(DOOR, [7])
    [door_pid] = ids_at_door(tm)
    clock.now += 4
    tm.update(MAIN, [(1, 500, 300)])
    tm.pop_lost()  # door person now waiting for hand-off

    clock.now += 0.5
    tm.update(MAIN, [(9, 510, 300)])  # room person's id switched
    tm.update(MAIN, [(10, 100, 500)])  # the newcomer
    by_track = {t["track_id"]: t["person_id"] for t in tm.snapshot()}
    assert by_track[9] == room_pid
    assert by_track[10] == door_pid


def test_without_door_camera_the_checkin_zone_is_used(clock):
    tm = TrackManager([[0, 0], [100, 0], [100, 100], [0, 100]], lost_after=3.0)
    tm.update(MAIN, [(1, 50, 50), (2, 500, 300)])
    reply = tm.checkin_reply()
    assert [t["track_id"] for t in reply["tracks"]] == [1]


def test_new_track_id_at_door_keeps_person(clock):
    tm = door_tracker()
    tm.update_door(DOOR, [7])
    [pid] = ids_at_door(tm)
    clock.now += 0.5
    tm.update_door(DOOR, [12])  # tracker switched the id
    assert ids_at_door(tm) == [pid]


def test_short_gap_at_door_keeps_person(clock):
    tm = door_tracker()
    tm.update_door(DOOR, [7])
    [pid] = ids_at_door(tm)
    clock.now += 4
    tm.pop_lost()  # door camera lost them for a moment
    clock.now += 2
    tm.update_door(DOOR, [12])
    assert ids_at_door(tm) == [pid]
    clock.now += 20
    tm.update_door(DOOR, [12])
    _, gone = tm.pop_lost()
    assert pid not in gone


def test_new_person_at_door_after_a_while_gets_new_id(clock):
    tm = door_tracker()
    tm.update_door(DOOR, [7])
    [pid] = ids_at_door(tm)
    clock.now += 4
    tm.pop_lost()
    clock.now += 6  # longer than reid_sec
    tm.update_door(DOOR, [12])
    assert ids_at_door(tm) != [pid]


def test_main_camera_sees_person_before_door_lets_go(clock):
    tm = door_tracker()
    tm.update_door(DOOR, [7])
    [door_pid] = ids_at_door(tm)

    clock.now += 1
    tm.update_door(DOOR, [7])         # still seen at the door
    tm.update(MAIN, [(1, 950, 580)])  # and already on the main camera
    [anon] = [p["person_id"] for p in tm.people()]
    assert anon != door_pid

    clock.now += 4  # door camera lets go
    tm.update(MAIN, [(1, 900, 550)])
    _, gone = tm.pop_lost()
    assert gone == []
    assert tm.people()[0]["person_id"] == door_pid


def test_person_in_room_long_before_is_not_taken_over(clock):
    tm = door_tracker()
    tm.update(MAIN, [(1, 500, 300)])  # sitting in the room
    [room_pid] = [p["person_id"] for p in tm.people()]
    clock.now += 30
    tm.update(MAIN, [(1, 500, 300)])
    tm.update_door(DOOR, [7])
    clock.now += 4
    tm.update(MAIN, [(1, 500, 300)])
    tm.pop_lost()
    assert tm.people()[0]["person_id"] == room_pid


def test_long_overlap_between_door_and_main_camera(clock):
    tm = door_tracker()
    tm.update_door(DOOR, [7])
    [door_pid] = ids_at_door(tm)

    clock.now += 1
    tm.update(MAIN, [(1, 950, 580)])  # main camera picks them up...
    for _ in range(10):               # ...while the door camera still sees them for 10 s
        clock.now += 1
        tm.update_door(DOOR, [7])
        tm.update(MAIN, [(1, 900, 550)])
        tm.pop_lost()

    clock.now += 4  # door camera finally lets go
    tm.update(MAIN, [(1, 800, 500)])
    tm.pop_lost()
    assert tm.people()[0]["person_id"] == door_pid


def test_handoff_while_main_camera_briefly_lost_them(clock):
    tm = door_tracker()
    tm.update_door(DOOR, [7])
    [door_pid] = ids_at_door(tm)

    clock.now += 1
    tm.update_door(DOOR, [7])
    tm.update(MAIN, [(1, 950, 580)])

    clock.now += 4  # main camera lost the track and the door camera let go
    tm.pop_lost()

    clock.now += 1
    tm.update(MAIN, [(2, 940, 570)])  # picked up again with a new track id
    assert tm.people()[0]["person_id"] == door_pid


def test_without_handoff_door_people_never_reach_the_map(clock):
    tm = TrackManager([], lost_after=3.0, checkin_camera=DOOR)  # door_handoff off by default
    tm.update_door(DOOR, [7])
    [door_pid] = ids_at_door(tm)
    clock.now += 4
    _, gone = tm.pop_lost()
    assert gone == []
    tm.update(MAIN, [(1, 500, 300)])
    assert tm.people()[0]["person_id"] != door_pid
    clock.now += 20
    tm.update(MAIN, [(1, 500, 300)])
    _, gone = tm.pop_lost()
    assert door_pid not in gone

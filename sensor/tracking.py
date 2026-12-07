import threading
import time

import cv2
import numpy as np

from payload import iso_timestamp

# Tarkistaa, onko piste alueen sisällä
def in_polygon(x, y, polygon):
    if not polygon:
        return False
    contour = np.array(polygon, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(contour, (float(x), float(y)), False) >= 0


class TrackManager:
    """
    Keeps one person id per person across cameras.

    Two ways to check in:
    - No check-in camera: a person standing in the check-in zone (polygon on the map).
    - Check-in camera (door camera): the door camera answers "who is at the door"
      (checkin:query). The door camera is not on the map. The map cameras still
      mark who stands in the check-in zone (the check-in spot), so the backend can
      link the login to the person who stands still there.
      With door_handoff=True, a person leaving the door camera is instead handed
      to the next new person a map camera sees (timing based, less reliable).

    The tracker sometimes gives a person a new track id (after a short occlusion,
    for example). A new track that appears within reid_distance of a person this
    camera just lost (or stopped seeing) keeps that person's id, so a checked-in
    person does not turn anonymous. A person is only reported as lost after
    reid_sec seconds without being picked up again.
    """

    # How long a new anonymous person on a map camera can still be matched to
    # someone leaving the door (cameras that overlap see them before the door lets go)
    FRESH_KEEP_SEC = 60.0

    def __init__(self, checkin_polygon, lost_after, merge_distance=35,
                 checkin_camera=None, handoff_sec=10.0, entry_zone=None,
                 reid_distance=150.0, reid_sec=5.0, door_handoff=False):
        self.checkin_polygon = checkin_polygon
        self.lost_after = lost_after
        self.merge_distance = merge_distance
        self.checkin_camera = checkin_camera
        self.handoff_sec = handoff_sec
        self.entry_zone = entry_zone or []
        self.reid_distance = reid_distance
        self.reid_sec = reid_sec
        self.door_handoff = door_handoff
        self._tracks = {}
        self._person_of = {}
        self._door = {}      # (camera_id, track_id) -> {"person_id", "last_seen"}
        self._pending = []   # [(person_id, expires_at)], oldest first
        self._recent = []    # [(person_id, camera_id, x, y, expires_at)] just lost by a map camera
        self._fresh = {}     # person_id -> (appeared_at, x, y): new anonymous people on map cameras
        self._arrived = {}   # person_id -> when they first appeared at the door
        self._next_person = 1
        self._lock = threading.Lock()

    # Päivittää sijainnit ja liittää jokaisen trackin henkilöön.
    def update(self, camera_id, people):
        now = time.monotonic()
        with self._lock:
            for track_id, x, y in people:
                self._tracks[(camera_id, track_id)] = {
                    "x": x,
                    "y": y,
                    "in_checkin_zone": in_polygon(x, y, self.checkin_polygon),
                    "last_seen": now,
                }
            for track_id, x, y in people:
                key = (camera_id, track_id)
                if key not in self._person_of:
                    self._person_of[key] = self._find_or_new_person(camera_id, x, y, now)

    # Door camera: only track ids, no map position.
    def update_door(self, camera_id, track_ids):
        now = time.monotonic()
        with self._lock:
            new_ids = []
            for track_id in track_ids:
                key = (camera_id, track_id)
                if key in self._door:
                    self._door[key]["last_seen"] = now
                else:
                    new_ids.append(track_id)
            for track_id in new_ids:
                pid = self._same_door_person(camera_id, now)
                if pid is not None:
                    print(f"[door] person {pid} still at the door (new track {track_id})")
                else:
                    pid = self._new_person()
                    self._arrived[pid] = now
                    print(f"[door] person {pid} at the door (track {track_id})")
                self._door[(camera_id, track_id)] = {"person_id": pid, "last_seen": now}

    # The tracker gave the person at the door a new track id: keep their person id.
    # Either their old track is no longer seen, or they "left" less than reid_sec ago.
    def _same_door_person(self, camera_id, now):
        stale = [(d["last_seen"], k) for k, d in self._door.items()
                 if k[0] == camera_id and d["last_seen"] < now]
        if stale:
            _, key = max(stale)
            return self._door.pop(key)["person_id"]
        for i in range(len(self._pending) - 1, -1, -1):
            pid, exp = self._pending[i]
            left_at = exp - self.handoff_sec
            if now - left_at <= self.reid_sec:
                self._pending.pop(i)
                return pid
        return None

    def _new_person(self):
        pid = self._next_person
        self._next_person += 1
        return pid

    # Oldest person id still waiting for a hand-off, or None
    def _take_pending(self, x, y, now):
        self._pending = [(pid, exp) for pid, exp in self._pending if exp > now]
        if not self._pending:
            return None
        if self.entry_zone and not in_polygon(x, y, self.entry_zone):
            return None
        pid, _ = self._pending.pop(0)
        return pid

    # Etsii toisen kameran trackin läheltä, sitten odottavan ovikameran henkilön,
    # muuten luo uuden henkilön.
    def _find_or_new_person(self, camera_id, x, y, now):
        taken = {pid for (cam, _), pid in self._person_of.items() if cam == camera_id}
        best, best_d = None, self.merge_distance
        for key, pid in self._person_of.items():
            if key[0] == camera_id or pid in taken or key not in self._tracks:
                continue
            t = self._tracks[key]
            d = np.hypot(x - t["x"], y - t["y"])
            if d < best_d:
                best, best_d = pid, d
        if best is not None:
            return best
        same_person = self._reidentify(camera_id, x, y, now)
        if same_person is not None:
            return same_person
        handed_off = self._take_pending(x, y, now)
        if handed_off is not None:
            print(f"[handoff] person {handed_off} -> camera {camera_id} at ({x:.0f},{y:.0f})")
            return handed_off
        pid = self._new_person()
        if self.checkin_camera is not None and self.door_handoff:
            self._fresh[pid] = (now, x, y)
            print(f"[main] new anonymous person {pid} on camera {camera_id} at ({x:.0f},{y:.0f})")
        return pid

    # Person ids still tracked, or just lost and still waiting to be picked up again
    def _alive(self):
        return set(self._person_of.values()) | {r[0] for r in self._recent}

    # The map camera may pick someone up before the door camera lets go of them
    # (the cameras overlap). Give the door person's id to the first anonymous
    # person a map camera picked up after they arrived at the door.
    def _claim_fresh(self, door_pid):
        alive = self._alive()
        arrived = self._arrived.get(door_pid, float("-inf"))
        candidates = [
            (appeared, pid) for pid, (appeared, x, y) in self._fresh.items()
            if pid in alive
            # Nobody walks in from the door before they have been at the door
            and appeared > arrived
            and (not self.entry_zone or in_polygon(x, y, self.entry_zone))
        ]
        if not candidates:
            return False
        _, old_pid = min(candidates)
        del self._fresh[old_pid]
        for key, pid in self._person_of.items():
            if pid == old_pid:
                self._person_of[key] = door_pid
        self._recent = [(door_pid if r[0] == old_pid else r[0], *r[1:]) for r in self._recent]
        print(f"[handoff] person {door_pid} -> already seen on the map as person {old_pid}, taking over")
        return True

    # Same camera: a person whose track just stopped or was just lost, close by
    def _reidentify(self, camera_id, x, y, now):
        in_frame = {
            pid for key, pid in self._person_of.items()
            if key[0] == camera_id and self._tracks.get(key, {}).get("last_seen") == now
        }
        best, best_d, best_recent = None, self.reid_distance, None
        for key, pid in self._person_of.items():
            t = self._tracks.get(key)
            if key[0] != camera_id or pid in in_frame or t is None or t["last_seen"] == now:
                continue
            d = np.hypot(x - t["x"], y - t["y"])
            if d < best_d:
                best, best_d, best_recent = pid, d, None
        for i, (pid, cam, rx, ry, exp) in enumerate(self._recent):
            if cam != camera_id or exp <= now or pid in in_frame:
                continue
            d = np.hypot(x - rx, y - ry)
            if d < best_d:
                best, best_d, best_recent = pid, d, i
        if best_recent is not None:
            self._recent.pop(best_recent)
        if best is not None:
            print(f"[main] person {best} picked up again on camera {camera_id} at ({x:.0f},{y:.0f})")
        return best

    # Poistaa trackit, joita ei ole nähty riittävän pitkään.
    def pop_lost(self):
        now = time.monotonic()
        with self._lock:
            lost = [k for k, t in self._tracks.items() if now - t["last_seen"] > self.lost_after]
            for key in lost:
                t = self._tracks.pop(key)
                pid = self._person_of.pop(key, None)
                if pid is not None and pid not in self._person_of.values():
                    # Wait a moment: the person may come back with a new track id
                    self._recent.append((pid, key[0], t["x"], t["y"], now + self.reid_sec))
            active = set(self._person_of.values())
            gone = [pid for pid, _, _, _, exp in self._recent if exp <= now and pid not in active]
            self._recent = [r for r in self._recent if r[4] > now]

            # Left the door camera: wait for a map camera to take the person over
            left = sorted(
                (d["last_seen"], k) for k, d in self._door.items() if now - d["last_seen"] > self.lost_after
            )
            for _, key in left:
                pid = self._door.pop(key)["person_id"]
                if not self.door_handoff:
                    continue  # door ids never reach the map; nothing to hand over
                if self._claim_fresh(pid):
                    continue
                self._pending.append((pid, now + self.handoff_sec))
                print(f"[door] person {pid} left the door, waiting {self.handoff_sec:g}s for the main camera")

            # Only recent newcomers can still be matched to someone leaving the door
            alive = self._alive()
            self._fresh = {
                pid: v for pid, v in self._fresh.items()
                if v[0] >= now - self.FRESH_KEEP_SEC and pid in alive
            }

            # Nobody took them over in time
            expired = [pid for pid, exp in self._pending if exp <= now]
            for pid in expired:
                print(f"[handoff] person {pid} not picked up in time -> lost")
            if self.checkin_camera is not None:
                for pid in gone:
                    print(f"[main] person {pid} lost by the main camera")
            gone += expired
            self._pending = [(pid, exp) for pid, exp in self._pending if exp > now]
            still_needed = {d["person_id"] for d in self._door.values()} | {pid for pid, _ in self._pending}
            self._arrived = {pid: t for pid, t in self._arrived.items() if pid in still_needed}
        return lost, gone

    # People the check-in camera sees right now (person_id, track_id, camera_id)
    def door_people(self):
        with self._lock:
            return [
                {"camera_id": cam, "track_id": tid, "person_id": d["person_id"]}
                for (cam, tid), d in self._door.items()
            ]

    # Lista kaikista trackeista
    def snapshot(self):
        with self._lock:
            return [
                {
                    "camera_id": camera_id,
                    "track_id": track_id,
                    "person_id": self._person_of.get((camera_id, track_id)),
                    "x": round(float(t["x"]), 2),
                    "y": round(float(t["y"]), 2),
                    "in_checkin_zone": t["in_checkin_zone"],
                }
                for (camera_id, track_id), t in self._tracks.items()
            ]

    # Yksi rivi per henkilö (molempien kameroiden trackit yhdistetty).
    def people(self):
        with self._lock:
            groups = {}
            for key, t in self._tracks.items():
                pid = self._person_of.get(key)
                if pid is not None:
                    groups.setdefault(pid, []).append(t)
            return [
                {
                    "person_id": pid,
                    "x": round(float(np.mean([t["x"] for t in ts])), 2),
                    "y": round(float(np.mean([t["y"] for t in ts])), 2),
                    "in_checkin_zone": any(t["in_checkin_zone"] for t in ts),
                }
                for pid, ts in groups.items()
            ]

    # Poistaa kaikki seurannassa olevat henkilöt.
    def clear(self):
        with self._lock:
            self._tracks.clear()
            self._person_of.clear()
            self._door.clear()
            self._pending.clear()
            self._recent.clear()
            self._fresh.clear()
            self._arrived.clear()

    # Answer to the backend's checkin:query: who is checking in right now
    def checkin_reply(self):
        if self.checkin_camera is None:
            return {
                "people": [p for p in self.people() if p["in_checkin_zone"]],
                "tracks": [t for t in self.snapshot() if t["in_checkin_zone"]],
            }
        # The door is not on the map, so these people have no real position
        at_door = self.door_people()
        return {
            "people": [
                {"person_id": d["person_id"], "x": 0.0, "y": 0.0, "in_checkin_zone": True}
                for d in at_door
            ],
            "tracks": [{**d, "x": 0.0, "y": 0.0, "in_checkin_zone": True} for d in at_door],
        }

    # Hakee Check-In -alueella olevat henkilöt.
    def register(self, sio):
        @sio.on("checkin:query")
        def on_checkin_query(*args):
            return self.checkin_reply()

def emit_tracks(sio, tracks, people):
    if not getattr(sio, "connected", False):
        return
    sio.emit("tracks:update", {"timestamp": iso_timestamp(), "tracks": tracks, "people": people})

def emit_lost(sio, key):
    if not getattr(sio, "connected", False):
        return
    camera_id, track_id = key
    sio.emit("track:lost", {"camera_id": camera_id, "track_id": track_id})

def emit_person_lost(sio, person_id):
    if not getattr(sio, "connected", False):
        return
    sio.emit("person:lost", {"person_id": person_id})
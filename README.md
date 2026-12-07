# Smart Human Presence Digital Twin

This project uses a camera to see where people are in a room and shows them on a map.

The sensor finds people in the camera image, works out where they stand on the floor, and sends that to the backend.

## Setup

You only need to do this once.

```bash
python3 -m venv yolov8-env
source yolov8-env/bin/activate
pip install -r sensor/requirements.txt
cp sensor/.env.example sensor/.env
```

Open `sensor/.env` and check the settings. The main ones are:

- `BACKEND_URL` - where the backend is running
- `CAMERA_INDEX` - which camera to use (0 is usually the built-in one)

## Calibrate the camera

The sensor needs to know how the camera image matches the map. The backend must be running for this step.

```bash
python sensor/calibrate.py --camera 0
```

1. Click at least 4 points on the floor in the camera image.
2. For each point, type its x,y position on the map in the terminal.
3. Press `s` to save, `r` to start over, or `q` to quit.

Do this again if you move the camera or change the map.

## Run the sensor

```bash
python sensor/presence_sensor.py
```

Add `--preview` to see the camera view with the detected people.

No camera? Run this instead to send fake data:

```bash
python sensor/fake_sensor.py
```

## Check in with a door camera

Instead of a check-in zone on the map, a second camera can watch the door.

1. Point the second camera at the door. It does not need to be calibrated.
2. In `sensor/.env`, set `CHECKIN_CAMERA` to its camera index, for example `CHECKIN_CAMERA=2`.
3. Start the sensor as usual. It opens both cameras.

How it works:

- A person who logs in while standing alone in front of the door camera is linked to that login.
- When they walk away from the door, the next new person the main camera sees takes over their place.
- If the main camera does not pick anyone up within `HANDOFF_SEC` seconds (default 10), the person is marked as lost.
- To only take over people who appear near the entrance, set `ENTRY_ZONE` to that area on the map, for example `ENTRY_ZONE='[[0,500],[150,500],[150,600],[0,600]]'`.

Leave `CHECKIN_CAMERA` empty to use the check-in zone on the map instead.

## Run the tests

```bash
pytest
```

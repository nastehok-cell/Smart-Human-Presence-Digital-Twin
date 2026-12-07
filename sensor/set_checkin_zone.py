"""
Set the check-in zone in sensor/.env.

Give the centre of the zone in map coordinates. The zone is a square around it.

  python sensor/set_checkin_zone.py 520 224            # 100 x 100 square
  python sensor/set_checkin_zone.py 520 224 --size 150

Restart presence_sensor.py afterwards so it picks up the new zone.
"""
import argparse
import json
import re

from common import SENSOR_DIR

ENV_PATH = SENSOR_DIR / ".env"


def square(x, y, size):
    h = size / 2
    return [[x - h, y - h], [x + h, y - h], [x + h, y + h], [x - h, y + h]]


def write_zone(polygon, env_path=ENV_PATH):
    # Whole numbers stay whole: 470 instead of 470.0
    pts = [[int(v) if float(v).is_integer() else v for v in p] for p in polygon]
    line = f"CHECKIN_ZONE='{json.dumps(pts, separators=(',', ':'))}'"

    text = env_path.read_text() if env_path.exists() else ""
    if re.search(r"^CHECKIN_ZONE=.*$", text, flags=re.M):
        text = re.sub(r"^CHECKIN_ZONE=.*$", line, text, flags=re.M)
    else:
        text = text.rstrip("\n") + "\n" + line + "\n"
    env_path.write_text(text)
    return line


def main():
    parser = argparse.ArgumentParser(description="Set the check-in zone (map coordinates)")
    parser.add_argument("x", type=float, help="centre x on the map")
    parser.add_argument("y", type=float, help="centre y on the map")
    parser.add_argument("--size", type=float, default=100, help="side length of the square (default 100)")
    args = parser.parse_args()

    line = write_zone(square(args.x, args.y, args.size))
    print(f"Wrote {line} to {ENV_PATH}")
    print("Restart presence_sensor.py to use the new zone.")


if __name__ == "__main__":
    main()

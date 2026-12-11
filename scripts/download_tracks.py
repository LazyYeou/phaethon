"""Download circuit centerlines and reference racelines from the TUMFTM racetrack-database
(LGPL-3.0, https://github.com/TUMFTM/racetrack-database). The data is not committed.

Usage: uv run python scripts/download_tracks.py
Writes data/tracks/tracks/<Name>.csv and data/tracks/racelines/<Name>.csv.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

# Pinned so every checkout trains on identical geometry.
COMMIT = "e59595d1f3573b30d1ded6a08984935b957688e0"
BASE = f"https://raw.githubusercontent.com/TUMFTM/racetrack-database/{COMMIT}"
NAMES = [
    "Austin", "BrandsHatch", "Budapest", "Catalunya", "Hockenheim", "IMS", "Melbourne",
    "MexicoCity", "Montreal", "Monza", "MoscowRaceway", "Norisring", "Nuerburgring",
    "Oschersleben", "Sakhir", "SaoPaulo", "Sepang", "Shanghai", "Silverstone", "Sochi",
    "Spa", "Spielberg", "Suzuka", "YasMarina", "Zandvoort",
]  # fmt: skip
OUT = Path(__file__).resolve().parents[1] / "data" / "tracks"


def main() -> None:
    for kind, columns in (("tracks", 4), ("racelines", 2)):
        folder = OUT / kind
        folder.mkdir(parents=True, exist_ok=True)
        for name in NAMES:
            path = folder / f"{name}.csv"
            if path.exists():
                continue
            with urllib.request.urlopen(f"{BASE}/{kind}/{name}.csv", timeout=30) as resp:
                text = resp.read().decode("utf-8")
            rows = [line for line in text.splitlines() if line and not line.startswith("#")]
            if len(rows) < 100 or any(len(r.split(",")) != columns for r in rows):
                raise ValueError(f"{kind}/{name}.csv: unexpected format")
            path.write_text(text, encoding="utf-8", newline="\n")
            print(f"{kind}/{name}.csv: {len(rows)} points")


if __name__ == "__main__":
    main()

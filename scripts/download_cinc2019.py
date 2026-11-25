"""Download PhysioNet/CinC 2019 sepsis data (open access, ODbL licence).

Fetches every patient .psv file for hospital A (training_setA) and B (training_setB)
into data/raw/cinc2019/<set>/. Already-downloaded files are skipped, so it can be
re-run safely after an interruption.

Usage:  python scripts/download_cinc2019.py [--workers 8]
"""
import argparse
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

BASE = "https://physionet.org/files/challenge-2019/1.0.0/training"
SETS = ["training_setA", "training_setB"]
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "cinc2019"


def fetch(client: httpx.Client, url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    for attempt in range(5):
        try:
            r = client.get(url)
            r.raise_for_status()
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(r.content)
            tmp.replace(dest)
            return True
        except httpx.HTTPError:
            time.sleep(2 ** attempt)
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    with httpx.Client(timeout=60, follow_redirects=True) as client:
        for s in SETS:
            listing = client.get(f"{BASE}/{s}/").text
            names = sorted(set(re.findall(r'href="(p\d+\.psv)"', listing)))
            dest_dir = OUT / s
            dest_dir.mkdir(parents=True, exist_ok=True)
            print(f"{s}: {len(names)} files", flush=True)

            failed, done = [], 0
            with ThreadPoolExecutor(args.workers) as pool:
                futs = {pool.submit(fetch, client, f"{BASE}/{s}/{n}", dest_dir / n): n for n in names}
                for f in as_completed(futs):
                    done += 1
                    if not f.result():
                        failed.append(futs[f])
                    if done % 2000 == 0:
                        print(f"  {done}/{len(names)}", flush=True)
            print(f"{s}: done, {len(failed)} failed", flush=True)
            if failed:
                print("  re-run the script to retry:", failed[:10], flush=True)


if __name__ == "__main__":
    main()

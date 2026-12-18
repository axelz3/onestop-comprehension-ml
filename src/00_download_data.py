"""Download the OneStop Eye Movements Ordinary Reading IA report from OSF."""
from pathlib import Path
import urllib.request

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    # Word-level (interest area) report: one row per word per trial
    "ia_Paragraph_ordinary.csv.zip": "https://osf.io/download/xkgfz/",
    # Fixation-level report: one row per fixation per trial (scanpath, saccades, pupil)
    "fixations_Paragraph_ordinary.csv.zip": "https://osf.io/download/ne4az/",
}


def download_file(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Already exists: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {dest.name} from {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        chunk_size = 1024 * 1024
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if total and downloaded % (25 * chunk_size) < chunk_size:
                print(f"  {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB ({100 * downloaded / total:.1f}%)")
    tmp.replace(dest)
    print(f"Saved: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    for name, url in FILES.items():
        download_file(url, RAW_DIR / name)

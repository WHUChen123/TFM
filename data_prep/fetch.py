"""Fetch only files listed in the pinned release configuration."""

import argparse
import concurrent.futures as futures
import hashlib
import json
import subprocess
from pathlib import Path
from urllib.parse import urlparse

CONFIG = json.loads(Path(__file__).with_name("datasets.json").read_text())
CHECKSUMS = json.loads(Path(__file__).with_name("checksums.json").read_text())


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as src:
        for block in iter(lambda: src.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        args = [
            "curl",
            "--location",
            "--fail",
            "--silent",
            "--show-error",
            "--connect-timeout",
            "25",
            "--speed-time",
            "90",
            "--speed-limit",
            "128",
            "--retry",
            "2",
            "--retry-delay",
            "2",
            "--output",
            str(tmp),
            url,
        ]
        if tmp.exists():
            args[1:1] = ["--continue-at", "-"]
        subprocess.run(args, check=True)
        tmp.replace(path)
    return {"url": url, "filename": path.name, "bytes": path.stat().st_size, "sha256": digest(path)}


def fetch(root, slug):
    config = CONFIG["datasets"][slug]
    raw = Path(root) / slug / "raw"
    files = []
    if config["format"] == "openml":
        did = config["openml_id"]
        url = f"https://www.openml.org/api/v1/json/data/{did}"
        files.append(download(url, raw / "description.json"))
        desc = json.loads((raw / "description.json").read_text())["data_set_description"]
        if int(desc["id"]) != did:
            raise ValueError("Wrong OpenML dataset ID")
        arff = raw / f"{did}_{desc['file_id']}.arff"
        fileurl = (
            f"https://data.openml.org/datasets/{did // 10000:04d}/{did:04d}/dataset_{did}.arff"
        )
        try:
            files.append(download(fileurl, arff))
        except subprocess.CalledProcessError:
            fallback = desc["url"].replace("http://", "https://")
            files.append(download(fallback, arff))
        if desc.get("md5_checksum") and digest(arff, "md5") != desc["md5_checksum"]:
            raise ValueError(f"OpenML MD5 mismatch: {arff}")
    else:
        mirror = config.get("fallback")
        if not (mirror and (raw / Path(urlparse(mirror["url"]).path).name).exists()):
            try:
                for url in config["urls"]:
                    files.append(download(url, raw / Path(urlparse(url).path).name))
            except subprocess.CalledProcessError:
                if not mirror:
                    raise
                files.clear()
        if not files and mirror:
            archive = raw / Path(urlparse(mirror["url"]).path).name
            files.append(download(mirror["url"], archive))
            if digest(archive, "md5") != mirror["md5"]:
                raise ValueError(f"Mirror checksum mismatch: {archive}")
    for item in files:
        expected = CHECKSUMS[slug].get(item["filename"])
        if expected and expected != item["sha256"]:
            raise ValueError("Raw file SHA-256 mismatch: " + item["filename"])
    (raw / "sources.json").write_text(json.dumps(files, indent=2) + "\n")
    return files


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("dataset", choices=CONFIG["datasets"], nargs="+")
    parser.add_argument("--root", default="data")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    with futures.ThreadPoolExecutor(args.jobs) as pool:
        jobs = {pool.submit(fetch, args.root, slug): slug for slug in args.dataset}
        failed = []
        for job in futures.as_completed(jobs):
            try:
                print(jobs[job], job.result(), flush=True)
            except Exception as ex:
                failed.append(jobs[job])
                print(jobs[job], str(ex), flush=True)
    return bool(failed)


if __name__ == "__main__":
    raise SystemExit(main())

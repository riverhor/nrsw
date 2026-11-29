"""Prepare the fixed IDSpace split used to fit and evaluate the example detector."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path, PurePosixPath
import tarfile
from tempfile import NamedTemporaryFile


HERE = Path(__file__).resolve().parent
REVISION = "a3de23b950d55a39fbd36cfaee16bd260c4d457d"
ARCHIVES = {
    "SVK_template.tar.gz": "2ef411ce08069ed5bf859a2aa294ff951ef8c1fa908ad16d91ba52f0ba9142c7",
    "SVK_scan.tar.gz": "fe12457c293480aafbe82d743872207041fd8c0148ee3dc21ea1e24f2869a99f",
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def extract(archive_paths, wanted, folder):
    for path in archive_paths:
        if digest(path) != ARCHIVES[path.name]:
            raise ValueError(f"Unexpected publisher archive checksum: {path.name}")
        with tarfile.open(path, "r|gz") as archive:
            for item in archive:
                name = item.name.removeprefix("./")
                if name not in wanted:
                    continue
                destination = folder.joinpath(*PurePosixPath(name).parts)
                if not destination.resolve().is_relative_to(folder) or not item.isfile() or item.size > 64*1024**2:
                    raise ValueError(f"Invalid image member: {name}")
                if destination.is_file() and digest(destination) == wanted[name]:
                    continue
                stream = archive.extractfile(item)
                payload = stream.read(item.size+1)
                if len(payload) != item.size or sha256(payload).hexdigest() != wanted[name]:
                    raise ValueError(f"Unexpected image checksum: {name}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(dir=destination.parent,delete=False) as tmp:
                    tmp.write(payload)
                Path(tmp.name).replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="directory for manifest and layout files")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--images", type=Path, help="existing extracted IDSpace image root")
    source.add_argument("--archives", type=Path, help="existing directory containing both publisher archives")
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    records = [json.loads(row) for row in (HERE/"split.jsonl").read_text("utf-8").splitlines()]
    wanted = {row["image"]:row["sha256"] for row in records}
    images = args.images.resolve() if args.images else work/"images"
    if not args.images:
        if args.archives:
            archives = [args.archives / filename for filename in ARCHIVES]
        else:
            from huggingface_hub import hf_hub_download
            archives = [Path(hf_hub_download("cactuslab/IDSpace", filename, repo_type="dataset", revision=REVISION)) for filename in ARCHIVES]
        extract(archives, wanted, images)
    for row in records:
        path = images / row["image"]
        if not path.is_file() or digest(path) != row["sha256"]:
            raise ValueError(f"Missing or incorrect image: {row['image']}")
        row["image"] = str(path)
    layout = json.loads((HERE/"layout.json").read_bytes())
    for ref in layout["references"]:
        ref["image"] = str(images / ref["image"])
    (work/"roles.jsonl").write_text("".join(json.dumps(row)+"\n" for row in records),"utf-8")
    (work/"layout.json").write_text(json.dumps(layout,indent=2)+"\n","utf-8")
    print(f"Verified {len(records)} images; manifest and layout are in {work}.")


if __name__ == "__main__":
    main()

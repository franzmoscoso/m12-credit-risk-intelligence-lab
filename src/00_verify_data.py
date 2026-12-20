from pathlib import Path
import hashlib
import sys

ROOT = Path.cwd()

print("Python:", sys.version)
print("Working directory:", ROOT)

for filename in [
    "application_record.csv",
    "credit_record.csv"
]:
    path = ROOT / "data" / "bronze" / filename
    assert path.exists(), f"Missing dataset: {path}"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(filename, digest)

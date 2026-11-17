"""Verify project and frozen WBC files without importing Isaac, torch or ROS."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parent

def main():
    total=0
    for manifest,base in [('SHA256.json',ROOT),('WBC_REFERENCE_SHA256.json',ROOT/'wbc_reference')]:
        saved=json.loads((ROOT/manifest).read_text())
        for name,expected in saved.items():
            path=base/name
            actual=hashlib.sha256(path.read_bytes()).hexdigest()
            if actual!=expected:raise SystemExit(f'Checksum mismatch: {path}')
            total+=1
    registry=json.loads((ROOT/'WBC_REGISTRY.json').read_text())
    for version,entry in registry['versions'].items():
        base=ROOT/entry['reference']
        for name,expected in json.loads((ROOT/entry['hashes']).read_text()).items():
            if hashlib.sha256((base/name).read_bytes()).hexdigest()!=expected:
                raise SystemExit(f'WBC reference mismatch: {version}/{name}')
            total+=1
    print(f'Verified {total} project/reference files. No simulation started.')
if __name__=='__main__':main()

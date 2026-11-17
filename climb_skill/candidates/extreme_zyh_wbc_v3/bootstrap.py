"""Select source-matched WBC observations/control before policy or Isaac imports."""
from pathlib import Path
import importlib.util
import json
import os
import sys

ROOT=Path(__file__).resolve().parent
REFERENCE=ROOT/'wbc_reference'
REFERENCE_HASHES={}
EXPECTED_CONTRACT={}
REFERENCE_VERSION=None


def _cli_value(name):
    for index,value in enumerate(sys.argv[1:],1):
        if value==name and index+1<len(sys.argv):return sys.argv[index+1]
        if value.startswith(name+'='):return value.split('=',1)[1]
    return None


def select_reference(checkpoint=None, reference=None):
    registry=json.loads((ROOT/'WBC_REGISTRY.json').read_text())
    actual=None
    if checkpoint is not None:
        path=Path(checkpoint).expanduser().resolve()
        if not path.is_file():raise FileNotFoundError(path)
        actual=json.loads((path.parent/'params/policy_contract.json').read_text())
    reference=reference or os.environ.get('CLIMB_WBC_REFERENCE')
    if reference:
        ref=Path(reference).expanduser().resolve()
        module_spec=importlib.util.spec_from_file_location('_climb_external_wbc_contract',ref/'policy_contract.py')
        module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
        expected=json.loads(json.dumps(module.manifest()))
        if actual is not None and actual!=expected:
            raise ValueError('Explicit WBC reference does not match checkpoint contract')
        # Same complete package layout as the bundled references, including assets.
        names=json.loads((ROOT/'WBC_REFERENCE_SHA256.json').read_text())
        import hashlib
        hashes={name:hashlib.sha256((ref/name).read_bytes()).hexdigest() for name in names}
        return 'external',ref,expected,hashes
    for version,entry in registry['versions'].items():
        expected=json.loads((ROOT/entry['contract']).read_text())
        if (actual is not None and actual==expected) or (actual is None and version==registry['default']):
            return version,ROOT/entry['reference'],expected,json.loads((ROOT/entry['hashes']).read_text())
    raise ValueError('No source-matched WBC reference for this checkpoint. Set CLIMB_WBC_REFERENCE to its matching frozen source directory; changing the schema alone is insufficient.')


def activate(checkpoint=None, reference=None):
    global REFERENCE,REFERENCE_HASHES,EXPECTED_CONTRACT,REFERENCE_VERSION
    checkpoint=checkpoint or _cli_value('--init-from') or _cli_value('--adapt-from') or _cli_value('--resume') or _cli_value('--checkpoint')
    version,ref,contract,hashes=select_reference(checkpoint,reference)
    for key,value in [('input_size',300),('critic_size',333),('output_size',12)]:
        if contract.get(key)!=value:
            raise ValueError(f'Climb requires {key}={value}; this WBC needs an explicit observation/action adapter')
    if 'policy_contract' in sys.modules:
        loaded=Path(sys.modules['policy_contract'].__file__).resolve().parent
        if loaded!=ref.resolve():raise RuntimeError('WBC source must be selected before importing policy modules')
    REFERENCE_VERSION,REFERENCE,EXPECTED_CONTRACT,REFERENCE_HASHES=version,ref,contract,hashes
    sys.path[:0]=[str(ROOT),str(ref),str(ref/'source/locomanipulation_teleop_isaaclab')]
    return ROOT

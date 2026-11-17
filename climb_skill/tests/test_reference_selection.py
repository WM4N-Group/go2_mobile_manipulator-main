import copy,json,tempfile,unittest
from pathlib import Path
from bootstrap import ROOT,select_reference

class ReferenceSelectionTests(unittest.TestCase):
    def test_all_bundled_contracts_and_arbitrary_checkpoint_names(self):
        registry=json.loads((ROOT/'WBC_REGISTRY.json').read_text())
        with tempfile.TemporaryDirectory() as td:
            run=Path(td);(run/'params').mkdir();checkpoint=run/'model_12345.pt';checkpoint.write_bytes(b'not_loaded')
            for version,entry in registry['versions'].items():
                contract=json.loads((ROOT/entry['contract']).read_text())
                (run/'params/policy_contract.json').write_text(json.dumps(contract))
                selected,reference,expected,hashes=select_reference(checkpoint)
                self.assertEqual(selected,version)
                self.assertEqual(expected,contract)
                self.assertTrue((reference/'policy_contract.py').is_file())
                self.assertGreater(len(hashes),0)
    def test_unmatched_pd_rejected_and_explicit_matching_source_supported(self):
        registry=json.loads((ROOT/'WBC_REGISTRY.json').read_text());entry=registry['versions']['v5']
        contract=json.loads((ROOT/entry['contract']).read_text())
        with tempfile.TemporaryDirectory() as td:
            run=Path(td);(run/'params').mkdir();checkpoint=run/'model.pt';checkpoint.write_bytes(b'not_loaded')
            manifest=run/'params/policy_contract.json';manifest.write_text(json.dumps(contract))
            selected,_,expected,_=select_reference(checkpoint,ROOT/entry['reference'])
            self.assertEqual(selected,'external');self.assertEqual(expected,contract)
            changed=copy.deepcopy(contract);changed['leg_pd'][0]+=1;manifest.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError,'No source-matched'):select_reference(checkpoint)
            with self.assertRaisesRegex(ValueError,'does not match'):select_reference(checkpoint,ROOT/entry['reference'])

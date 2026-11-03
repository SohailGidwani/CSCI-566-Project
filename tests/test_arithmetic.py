import json
from pathlib import Path
import tempfile
import unittest

import yaml

from scripts.analyze_decoy import PAIRED_SOURCE_FILES, analyze
from src.runtime import load_config


class DecoyAnalysisTests(unittest.TestCase):
    def write_run(self, root, operator, *, commit='same-commit', device='mps', source_hash='same-source',
                  package_version='test', changed_example=False):
        folder = root/operator
        folder.mkdir()
        config = load_config(f'configs/arithmetic_{operator}.yaml')
        (folder/'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
        record = dict(status='ok', device=device, dtype='float32', commit_sha=commit,
                      source_files={path: source_hash for path in PAIRED_SOURCE_FILES})
        (folder/'run.json').write_text(json.dumps(record))
        (folder/'environment.json').write_text(json.dumps(dict(
            python='Python test', packages={'torch': package_version}, hardware={'chip_type': 'Apple M4 Pro'})))
        offset = 0.1 if operator == 'sub' else 0.0
        accuracy = [0.5 + offset] * 16
        info = dict(
            selection={'best_step': 1000, 'best_loss': 1.2 + offset},
            training_accuracy_by_loop=[0.4 + offset] * 16,
            validation_id={
                'accuracy_by_loop':[0.45 + offset] * 16,
                'accuracy_by_depth': {'1': accuracy, '2': accuracy},
            },
            validation_pseudo_ood={'accuracy_by_depth': {'5': [0.3 + offset] * 16}},
        )
        (folder/'metrics.json').write_text(json.dumps(dict(execution_passed=True, conditions={operator: info})))
        examples = [dict(example_id='example-1', group_id='family-1', split='validation', depth=1,
                          generator_version='test-generator', path_edge_ids=[0], condition=operator,
                          answer=1 if operator == 'add' else 2, table_hash=f'{operator}-table')]
        if changed_example:
            examples[0]['example_id'] = 'different-example'
        (folder/'manifest.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in examples))
        return folder

    def test_reports_paired_accuracy_differences_and_no_compute_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            add = self.write_run(root, 'add')
            sub = self.write_run(root, 'sub')
            result = analyze(add, sub)
            self.assertTrue(result['shared_input_manifest_verified'])
            self.assertAlmostEqual(result['sub_minus_add']['selected_id_accuracy_cap8'], 0.1)
            self.assertAlmostEqual(result['sub_minus_add']['selected_train_accuracy_cap8'], 0.1)
            for delta in result['sub_minus_add']['selected_id_accuracy_cap8_by_depth'].values():
                self.assertAlmostEqual(delta, 0.1)
            self.assertIsNone(result['decoy_compute_difference_sub_minus_add'])

    def test_rejects_unmatched_code_hardware_environment_or_inputs(self):
        cases = [
            dict(commit='different-commit'),
            dict(device='cpu'),
            dict(source_hash='different-source'),
            dict(package_version='different-version'),
            dict(changed_example=True),
        ]
        for mutation in cases:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                add = self.write_run(root, 'add')
                sub = self.write_run(root, 'sub', **mutation)
                with self.assertRaises(ValueError):
                    analyze(add, sub)


if __name__ == '__main__':
    unittest.main()

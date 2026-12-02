"""Dedicated unittest integration subprocess for .venv-gpu, no extra packages.

Actual Mock loader, actual pretrained-encoder UNet, eager FP32 batch=1 ONLY.
No loss/backward/optimizer, persistent candidate, JIT or TensorRT.
"""

from dataclasses import replace
import gc
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import weakref

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from backend.app.ai.dense_feature_extractor import SharedDenseResNet18
from backend.app.ai.mock_model_baseline import _seal_loader_batch, build_mock_baseline, capture_baseline_batch, forward_mock_baseline, tensor_sha256
from backend.app.ai.mock_segmentation_dataset import MockDatasetSource, make_mock_dataloader
from scripts.check_mock_gpu_environment import _normalization_guards, _warm_cublas, cleanup, memory


def state_hashes(model):
    return {name: tensor_sha256(value) for name, value in model.state_dict().items()}


def on_cuda(batch):
    return replace(batch, image=batch.image.to('cuda'), mask=batch.mask.to('cuda'), valid_pixels=batch.valid_pixels.to('cuda'))


class ActualLoaderCudaIntegration(unittest.TestCase):
    observations = {}

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise RuntimeError('Required eager CUDA unavailable; do not skip or substitute CPU/TorchScript')
        if 'RTX 3050' not in torch.cuda.get_device_name(0) or torch.cuda.get_device_capability(0) != (8, 6):
            raise RuntimeError('Expected reviewed RTX 3050 / compute capability 8.6')
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        if torch.cuda.mem_get_info()[0] < 1024**3:
            raise RuntimeError('Insufficient safe free VRAM for required batch=1')
        cls.observations['cold_memory'] = cleanup()
        _warm_cublas()
        cls.warm_memory = cleanup()
        cls.source = MockDatasetSource(ROOT / 'Data/Mock_Data')
        cls.model = build_mock_baseline()
        cls.before = state_hashes(cls.model)
        cls.batch = capture_baseline_batch(cls.source.dataset('validation'))
        cls.model.to('cuda')
        torch.cuda.reset_peak_memory_stats()
        cls.guards = [patch.object(torch.Tensor, 'backward', side_effect=AssertionError('No Phase 3 backward')),
            patch('torch.autograd.backward', side_effect=AssertionError('No Phase 3 backward')),
            patch.object(torch.optim.AdamW, '__init__', side_effect=AssertionError('No Phase 3 optimizer'))]
        for guard in cls.guards:
            guard.start()
        cls.observations.update(backend='eager_pytorch', torch=torch.__version__, device=torch.cuda.get_device_name(0),
            dtype='float32', batch_size=1, batch_2_tested=False, batch_4_tested=False,
            split_sha256=cls.source.split_sha256, library_warmed_baseline=cls.warm_memory)

    def test_01_actual_partitions_cpu_and_cuda_raw_logits_valid_region(self):
        results = {}
        for partition in ('train', 'validation', 'test'):
            batch = capture_baseline_batch(self.source.dataset(partition))
            self.model.cpu()
            cpu = forward_mock_baseline(self.model, batch)
            self.model.cuda()
            gpu_batch = on_cuda(batch)
            output = forward_mock_baseline(self.model, gpu_batch)
            self.assertEqual(tuple(output.logits.shape), (1, 9, 256, 256))
            self.assertEqual(output.logits.dtype, torch.float32)
            self.assertTrue(bool(torch.isfinite(output.logits).all()))
            self.assertTrue(output.valid_pixels.equal(gpu_batch.valid_pixels))
            self.assertTrue(output.mask.equal(gpu_batch.mask))
            self.assertTrue(torch.allclose(cpu.logits, output.logits.cpu(), atol=1e-4, rtol=1e-4))
            results[partition] = {'sample_ids': list(batch.sample_ids), 'shape': list(output.logits.shape),
                'normalization_count': 1, 'valid_pixels_preserved': True, 'finite_raw_logits': True,
                'max_cpu_cuda_abs': float((cpu.logits - output.logits.cpu()).abs().max())}
        self.observations['actual_partition_forwards'] = results

    def test_02_both_fabrics_good_and_defect_actual_loader(self):
        covered = set()
        for raw in make_mock_dataloader(self.source.dataset('validation')):
            key = (raw['fabric_id'][0], bool(raw['is_good'][0]))
            if key in covered:
                continue
            batch = _seal_loader_batch(raw, self.source.split_sha256)
            output = forward_mock_baseline(self.model, on_cuda(batch))
            self.assertTrue(bool(torch.isfinite(output.logits).all()))
            expected = set(batch.mask.unique().tolist())
            self.assertEqual(expected, {0} if key[1] else {0, int(raw['class_id'][0])})
            self.assertTrue(output.valid_pixels.cpu().equal(batch.valid_pixels))
            covered.add(key)
            if len(covered) == 4:
                break
        self.assertEqual(covered, {('fabric_001', True), ('fabric_001', False), ('fabric_002', True), ('fabric_002', False)})
        self.observations['fabric_quality_combinations'] = [{'fabric_id': f, 'is_good': g} for f, g in sorted(covered)]

    def test_03_deterministic_eval_head_logits_and_normalization_guards(self):
        batch = on_cuda(self.batch)
        head = []
        with self.model.head.register_forward_hook(lambda module, args, output: head.append(output)):
            first = forward_mock_baseline(self.model, batch)
            second = forward_mock_baseline(self.model, batch)
        self.assertIs(first.logits, head[0])
        self.assertIs(second.logits, head[1])
        self.assertTrue(first.logits.equal(second.logits))
        self.observations['normalization_guards'] = _normalization_guards(self.batch)
        self.observations['repeat_bitwise_equal'] = True
        self.observations['raw_logits_equal_head_output'] = True

    def test_04_strict_state_dict_roundtrip_eager_cuda_temp_only(self):
        expected = forward_mock_baseline(self.model, on_cuda(self.batch)).logits.cpu()
        with TemporaryDirectory(prefix='fabric-mock-phase3-cuda-state-') as directory:
            path = Path(directory) / 'UNTRAINED_software_state.pt'
            torch.save(self.model.state_dict(), path)
            self.model.cpu()  # Do not keep two segmentation models on GPU.
            restored = build_mock_baseline(seed=43)
            restored.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
            restored.cuda()
            got = forward_mock_baseline(restored, on_cuda(self.batch)).logits.cpu()
            self.assertTrue(expected.equal(got))
            self.assertEqual(state_hashes(restored), self.before)
            restored.cpu()
            del restored
        self.model.cuda()
        self.observations['cuda_strict_state_dict_roundtrip_bitwise_equal'] = True
        self.observations['persistent_checkpoint_created'] = False

    def test_05_parameter_buffer_independence_from_isolated_anomaly(self):
        self.model.cpu()
        anomaly = SharedDenseResNet18(device='cpu', use_pretrained_weights=True)
        before = state_hashes(anomaly.model)
        addresses = {v.untyped_storage().data_ptr() for v in anomaly.model.state_dict().values()}
        self.assertFalse(any(v.untyped_storage().data_ptr() in addresses for v in self.model.state_dict().values()))
        forward_mock_baseline(self.model, self.batch)
        self.assertEqual(before, state_hashes(anomaly.model))
        del anomaly
        self.model.cuda()
        self.observations['all_anomaly_parameter_buffer_storages_independent'] = True
        self.observations['serving_anomaly_cache_accessed'] = False

    @classmethod
    def tearDownClass(cls):
        try:
            if cls.before != state_hashes(cls.model) or any(p.grad is not None for p in cls.model.parameters()):
                raise AssertionError('Model state or gradients changed')
            cls.observations['state_unchanged_and_all_grads_none'] = True
            cls.observations['memory_before_release'] = memory()
            refs = [weakref.ref(t) for t in [*cls.model.parameters(), *cls.model.buffers()]]
            del cls.model
            final = cleanup()
            if any(ref() is not None for ref in refs):
                raise AssertionError('Model parameter/buffer reference leaked')
            if final['allocated_bytes'] != cls.warm_memory['allocated_bytes'] or final['reserved_bytes'] > cls.warm_memory['reserved_bytes']:
                raise AssertionError('Allocator did not return to library-warmed baseline')
            cls.observations.update(final_cleanup=final, cleanup_verified=True, model_references_released=True)
        finally:
            for guard in reversed(cls.guards):
                guard.stop()


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ActualLoaderCudaIntegration)
    result = unittest.TestResult()
    suite.run(result)
    report = {'label': 'MOCK / SYNTHETIC DEVELOPMENT EXPERIMENT', 'disclaimer': 'NOT PRODUCTION EVIDENCE',
        'tests_run': result.testsRun, 'failures': [detail for _, detail in result.failures],
        'errors': [detail for _, detail in result.errors], 'skipped': len(result.skipped),
        'passed': result.wasSuccessful(), 'observations': ActualLoaderCudaIntegration.observations,
        'training_started': False, 'loss_implemented': False, 'optimizer_implemented': False,
        'phase4_started': False, 'torchscript_used': False, 'fp16_enabled': False,
        'model_metrics': {'recall': None, 'precision': None, 'f1': None, 'iou': None, 'dice': None}}
    print(json.dumps(report, indent=2))
    sys.exit(0 if result.wasSuccessful() and result.testsRun == 5 and not result.skipped else 1)

"""Differential checks against the actual private HybridRuntime.select method."""
import ast
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
import tempfile
import unittest

import torch

from candidate_width import install
from specforge.hybrid.ngram import NgramResult
from specforge.hybrid.selection import ChainSelection, estimate_ngram, select_chains

SOURCE = Path(__file__).resolve().parents[2]
FROZEN = '8a5128da0f657fde539ff4d1140f106798727395'


def frozen_sources(root):
    """The experiment measures its recorded source, including after later edits."""
    destination = root / 'specforge/hybrid'
    destination.mkdir(parents=True)
    for filename in ('config.py', 'sglang_runtime.py'):
        path = 'specforge/hybrid/' + filename
        raw = subprocess.check_output(['git', '-C', str(SOURCE), 'show', FROZEN + ':' + path])
        (destination / filename).write_bytes(raw)


def extracted_select(path):
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "HybridRuntime")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "select")
    scope = dict(torch=torch, ChainSelection=ChainSelection, estimate_ngram=estimate_ngram,
                 select_chains=select_chains, write_history=lambda *a: None,
                 scan=lambda *a, **k: scope["ngram"])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), str(path), "exec"), scope)
    return scope["select"], scope


class CandidateWidthContract(unittest.TestCase):
    def test_selected_chain_is_exact_prefix_for_every_width(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            frozen_sources(root)
            original, original_scope = extracted_select(root / "specforge/hybrid/sglang_runtime.py")
            install(root, root / "receipt.json")
            actual, scope = extracted_select(root / "specforge/hybrid/sglang_runtime.py")
            gen = torch.Generator().manual_seed(92011)
            for batch in (1, 3, 8):
                for seed in range(16):
                    tokens = torch.randint(0, 100, (batch, 15), generator=gen)
                    mtp = torch.randint(0, 100, (batch, 5), generator=gen)
                    if seed % 2:
                        tokens[:, :5] = mtp
                    lengths = torch.randint(0, 16, (batch,), generator=gen, dtype=torch.int32)
                    lengths[0] = 15
                    ngram = NgramResult(tokens, lengths,
                        torch.randint(5, 16, (batch,), generator=gen, dtype=torch.int32),
                        torch.randint(0, 2, (batch,), generator=gen, dtype=torch.int32),
                        torch.randint(15, 257, (batch,), generator=gen, dtype=torch.int32))
                    confidence = .5 + torch.rand(batch, 5, generator=gen) * .49
                    coeffs = dict(intercepts=torch.linspace(.3, 2., 15), match=torch.tensor([.1, .05]),
                        agreement=torch.tensor(.05), full=torch.tensor([.1, .2]), copy=torch.tensor([.3, .1]))
                    config = SimpleNamespace(min_match=5, max_match=15, max_draft=15, contains=True, mode="hybrid")
                    runtime = SimpleNamespace(config=config, history=None, lengths=None, coefficients=coeffs)
                    inputs = (torch.arange(batch), torch.full((batch,), 100), torch.zeros(batch, 1), mtp, confidence, 0.)
                    scope["ngram"] = original_scope["ngram"] = ngram
                    expected = original(runtime, *inputs)
                    for width in (8, 9, 16):
                        config.verify_width = width
                        observed = actual(runtime, *inputs)
                        self.assertTrue(torch.equal(observed.tokens, expected.tokens[:, :width-1]))
                        self.assertTrue(torch.equal(observed.survival, expected.survival[:, :width-1]))
                        self.assertTrue(torch.equal(observed.lengths, expected.lengths.clamp(max=width-1)))
                        self.assertTrue(torch.equal(observed.source, expected.source))
                        self.assertTrue(observed.tokens.is_contiguous())
                        self.assertTrue(observed.survival.is_contiguous())

    def test_config_retains_mtp_and_calibration_horizons(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            frozen_sources(root)
            install(root, root / "receipt.json")
            path = root / "specforge/hybrid/config.py"
            scope = {}
            exec(compile(path.read_text(), str(path), "exec"), scope)
            for width in (8, 9, 16):
                config = scope["HybridConfig"](experimental_verify_rows=width, uncalibrated_acceptance=.9)
                self.assertEqual(config.verify_width, width)
                self.assertEqual(config.model_horizon, 5)
                self.assertEqual(config.max_draft, 15)
                self.assertEqual(len(config.coefficients()["intercepts"]), 15)


if __name__ == "__main__":
    unittest.main()

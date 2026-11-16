"""Run-private verifier-width ablation, leaving the native MTP head at five.

The n-gram search and calibrated chain selection remain at fifteen candidates.
Only the selected chain is truncated. Native ``speculative_num_draft_tokens``
counts the mandatory anchor, so eight verifier rows admit seven draft tokens.
"""
import ast
import hashlib
import json
from pathlib import Path


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("candidate-width source anchor drifted: " + repr(old[:100]))
    return source.replace(old, new)


def install(trainer, receipt):
    trainer = Path(trainer)
    changes = []
    path = trainer / "specforge/hybrid/config.py"
    before = path.read_text()
    after = replace_once(before, "    compact_verify: bool = False\n",
        "    compact_verify: bool = False\n"
        "    experimental_verify_rows: int = 16\n")
    after = replace_once(after, "    @property\n    def verify_width(self):\n        return self.max_draft + 1\n",
        "    @property\n    def verify_width(self):\n"
        "        if self.experimental_verify_rows not in (8, 9, 16):\n"
        "            raise ValueError('experimental verifier rows must be 8, 9 or 16')\n"
        "        return self.experimental_verify_rows\n")
    ast.parse(after)
    path.write_text(after)
    changes.append(dict(path=str(path), before_sha256=hashlib.sha256(before.encode()).hexdigest(),
                        after_sha256=hashlib.sha256(after.encode()).hexdigest()))

    path = trainer / "specforge/hybrid/sglang_runtime.py"
    before = path.read_text()
    after = replace_once(before,
        "from .selection import estimate_ngram, select_chains, verify_lengths\n",
        "from .selection import ChainSelection, estimate_ngram, select_chains, verify_lengths\n")
    after = replace_once(after,
        "        return select_chains(mtp_tokens, confidence, ngram,\n"
        "                             estimate_ngram(ngram, self.coefficients),\n"
        "                             slot_price=slot_price, contains=self.config.contains, mode=self.config.mode)\n",
        "        selected = select_chains(mtp_tokens, confidence, ngram,\n"
        "                                 estimate_ngram(ngram, self.coefficients),\n"
        "                                 slot_price=slot_price, contains=self.config.contains, mode=self.config.mode)\n"
        "        if self.config.verify_width < self.config.max_draft + 1:\n"
        "            count = self.config.verify_width - 1\n"
        "            return ChainSelection(selected.tokens[:, :count].contiguous(),\n"
        "                                  selected.survival[:, :count].contiguous(),\n"
        "                                  selected.lengths.clamp(max=count), selected.source)\n"
        "        return selected\n")
    ast.parse(after)
    path.write_text(after)
    changes.append(dict(path=str(path), before_sha256=hashlib.sha256(before.encode()).hexdigest(),
                        after_sha256=hashlib.sha256(after.encode()).hexdigest()))
    Path(receipt).write_text(json.dumps(dict(changes=changes,
        semantics="verifier rows include anchor; eight rows = anchor + at most seven draft candidates",
        selection="same calibrated fifteen-candidate chain, truncated only after selection",
        model_horizon=5, ngram_horizon=15), indent=2) + "\n")

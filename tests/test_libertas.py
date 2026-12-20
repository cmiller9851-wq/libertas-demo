"""Structural tests for libertas-demo.

These do not import libertas_demo (which requires TensorFlow); they verify
the demo source parses, the example options are well-formed, and the trust
manifest policy invariants hold. Runtime TensorFlow behaviour is not
covered here.
"""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_demo_source_parses_and_defines_core():
    tree = ast.parse((ROOT / "libertas_demo.py").read_text(encoding="utf-8"))
    classes = {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    assert {"CoreValue", "SymbolicReasoner", "Libertas"} <= classes


def test_sample_options_well_formed():
    options = json.loads((ROOT / "examples" / "sample_options.json").read_text(encoding="utf-8"))
    assert isinstance(options, list) and options
    for opt in options:
        assert isinstance(opt["label"], str) and opt["label"]
        assert isinstance(opt["explanation"], str) and opt["explanation"]
        assert isinstance(opt["predicted_impact"], (int, float))
        assert 0.0 <= float(opt["control_score"]) <= 1.0


def test_trust_manifest_policy():
    manifest = json.loads((ROOT / "MASTER_TRUST_MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["fraud_filters"] == "ENABLED"
    assert manifest["inflow_policy"] == "ALLOW_LEGITIMATE_ONLY"


def test_requirements_declare_runtime_deps():
    reqs = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "tensorflow" in reqs
    assert "numpy" in reqs

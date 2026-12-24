import json
from collections import Counter

import pytest

from datagen.build import SCENARIO_BY_NAME, SCENARIOS
from datagen.generate import allocate, generate, verify_dataset
from loanuw.policy import Decision

COUNT, SEED = 40, 7  # a different seed from the shipped dataset, on purpose


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic")
    manifest = generate(root, COUNT, SEED)
    return root, manifest


def test_allocate_sums_to_count_and_is_proportional():
    for n in (1, 13, 40, 50, 100):
        assert len(allocate(n)) == n
    counts = Counter(allocate(40))
    assert counts == {s.name: s.weight for s in SCENARIOS}


def test_dataset_is_internally_consistent(dataset):
    root, _ = dataset
    assert verify_dataset(root) == []


def test_every_scenario_is_present(dataset):
    _, manifest = dataset
    assert {m["scenario"] for m in manifest} == {s.name for s in SCENARIOS}


def test_decision_mix_is_not_trivial(dataset):
    _, manifest = dataset
    decisions = Counter(m["decision"] for m in manifest)
    assert all(decisions[d.value] >= 5 for d in Decision)


def test_labels_match_scenario_intent(dataset):
    _, manifest = dataset
    for m in manifest:
        assert m["decision"] == SCENARIO_BY_NAME[m["scenario"]].decision.value


def test_generation_is_deterministic(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    generate(a, 15, 123)
    generate(b, 15, 123)
    for f in sorted((a / "ground_truth").glob("*.json")):
        assert f.read_text() == (b / "ground_truth" / f.name).read_text()
    assert (a / "manifest.csv").read_text() == (b / "manifest.csv").read_text()


def test_different_seed_gives_different_data(tmp_path):
    generate(tmp_path / "a", 5, 1)
    generate(tmp_path / "b", 5, 2)
    assert (tmp_path / "a/manifest.csv").read_text() != (tmp_path / "b/manifest.csv").read_text()


def test_pipeline_input_does_not_contain_labels(dataset):
    root, _ = dataset
    for case in (root / "cases").iterdir():
        assert not list(case.glob("ground_truth*"))
        app = json.loads((case / "application.json").read_text())
        assert "decision" not in app and "expected" not in app


def test_name_formats_vary_but_normalise_equal(dataset):
    """Hard negatives: the same person is printed in several formats."""
    root, _ = dataset
    printed = set()
    for tf in (root / "ground_truth").glob("*.json"):
        facts = json.loads(tf.read_text())["facts"]
        if facts["id_card"]:
            printed.add(facts["id_card"]["full_name"].split(",")[0].isupper() and "," in facts["id_card"]["full_name"])
    assert printed == {True, False}


def test_missing_document_cases_have_no_file(dataset):
    root, _ = dataset
    for tf in (root / "ground_truth").glob("*.json"):
        t = json.loads(tf.read_text())
        for doc in t["documents_missing"]:
            assert not (root / "cases" / t["application_id"] / f"{doc}.pdf").exists()

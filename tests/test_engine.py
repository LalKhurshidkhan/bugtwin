import numpy as np
import pytest

from bugtwin._engine import HnswIndex


def clustered(count, dim=64, seed=0):
    """Vectors in groups, like bug reports about shared topics."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(50, dim))
    vectors = centres[rng.integers(50, size=count)] + 0.5 * rng.normal(size=(count, dim))
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


def test_finds_the_true_neighbours_without_checking_everything():
    data = clustered(10_200)
    vectors, queries = data[:10_000], data[10_000:]
    index = HnswIndex(64)
    index.add(vectors)
    found = compared_total = 0
    for query in queries:
        hits, compared = index.search(query, k=10)
        found += len({i for i, _ in hits} & set(np.argsort(-(vectors @ query))[:10].tolist()))
        compared_total += compared
    assert found / (10 * len(queries)) >= 0.95
    assert compared_total / len(queries) < 0.25 * len(vectors)


def test_scores_are_cosine_similarity_best_first():
    index = HnswIndex(2)
    index.add(np.array([[0, 5], [3, 0], [1, 1]]))
    hits, _ = index.search(np.array([10, 0]), k=3)
    assert [i for i, _ in hits] == [1, 2, 0]
    assert [s for _, s in hits] == pytest.approx([1, 0.5**0.5, 0], abs=1e-6)


def test_identical_vectors_are_all_found():
    index = HnswIndex(8)
    index.add(np.ones((100, 8)))
    assert len(index.search(np.ones(8), k=20)[0]) == 20


def test_save_and_load_give_the_same_answers(tmp_path):
    vectors = clustered(1000)
    index = HnswIndex(64)
    index.add(vectors)
    index.save(str(tmp_path / "i"))
    loaded = HnswIndex.load(str(tmp_path / "i"))
    assert len(loaded) == 1000
    for v in vectors[:20]:
        assert loaded.search(v) == index.search(v)
    loaded.add(vectors[:5])
    assert len(loaded) == 1005


def test_damaged_files_are_rejected(tmp_path):
    index = HnswIndex(16)
    index.add(clustered(50, dim=16))
    index.save(str(tmp_path / "i"))
    good = (tmp_path / "i").read_bytes()
    bad = tmp_path / "bad"
    for data in (b"", b"nonsense" * 10, good[:-10], good[:-4] + b"\xff" * 4):
        bad.write_bytes(data)
        with pytest.raises(RuntimeError):
            HnswIndex.load(str(bad))


def test_bad_input():
    index = HnswIndex(4)
    assert index.search(np.ones(4)) == ([], 0)
    for bad in (np.ones((1, 3)), np.zeros((1, 4)), np.full((1, 4), np.nan)):
        with pytest.raises(ValueError):
            index.add(bad)
    assert len(index) == 0

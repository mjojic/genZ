import json
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from cache import CachedLLM
from data import MovieData, load, prepare, save
from learn import Settings, classify, numerical_split, run


def toy_data():
    rng = np.random.default_rng(12)
    bits = rng.integers(0, 2, (40, 4))
    targets = bits @ rng.normal(size=(4, 3)) + rng.normal(scale=.05, size=(40, 3))
    return MovieData([f"Movie {i} (2000)" for i in range(40)], targets,
                     np.arange(32), np.arange(32, 40), np.arange(1, 41))


class FakeAPI:
    """Synthetic transport for tests only, never presented as real LLM output."""
    def __init__(self):
        self.calls = 0
        self.proposals = 0
        self.fail_at = None

    def __call__(self, request):
        self.calls += 1
        if self.calls == self.fail_at:
            raise ConnectionError("Injected interrupted request")
        prompt = request["messages"][0]["content"]
        payload = json.loads(prompt.split("\n", 1)[1])
        if "group_A" in payload:
            self.proposals += 1
            return json.dumps({"description": f"Property {self.proposals}"})
        k = int(payload["property"].split()[-1])
        return json.dumps({"labels": [{"id": row["id"], "present": bool((row["id"] >> (k % 4)) & 1)}
                                     for row in payload["items"]]})


def llm(tmp_path, api, offline=False):
    return CachedLLM(tmp_path/"cache", "test-model", transport=api, backend="synthetic-test",
                     offline=offline)


SETTINGS = Settings(additions=3, removals=1, batch_size=9, targeted=False)


def test_resume_no_calls_and_complete_exports(tmp_path):
    data, api = toy_data(), FakeAPI()
    client = llm(tmp_path, api)
    state = run(data, tmp_path/"run", client, client, cycles=2, settings=SETTINGS)
    calls = api.calls
    assert any(e["action"] == "prune" and e.get("status") == "pruned" for e in state["history"])
    again = run(data, tmp_path/"run", client, client, cycles=2, settings=SETTINGS)
    assert again == state and api.calls == calls
    with np.load(tmp_path/"run"/"model.npz") as model:
        assert model["assignments"].shape == (40, len(state["active"]))
        assert model["predictions"].shape == data.targets.shape
    with pytest.raises(ValueError, match="changed"):
        run(data, tmp_path/"run", client, client, settings=Settings(seed=99))


def test_interrupted_classification_reuses_completed_batches(tmp_path):
    data, api = toy_data(), FakeAPI()
    api.fail_at = 4  # Naming and two batches succeed; the next batch fails.
    client = llm(tmp_path, api)
    with pytest.raises(ConnectionError):
        run(data, tmp_path/"run", client, client, settings=SETTINGS)
    assert len(list((tmp_path/"cache").glob("*.json"))) == 3
    api.fail_at = None
    run(data, tmp_path/"run", client, client, settings=SETTINGS)
    assert api.proposals == 3  # Interrupted proposal was not named twice.


def test_held_out_targets_do_not_affect_features(tmp_path):
    data = toy_data()
    a = FakeAPI()
    first = run(data, tmp_path/"a", llm(tmp_path/"a", a), llm(tmp_path/"a", a), settings=SETTINGS)
    changed = toy_data()
    changed.targets[changed.test] = 1e6
    b = FakeAPI()
    second = run(changed, tmp_path/"b", llm(tmp_path/"b", b), llm(tmp_path/"b", b), settings=SETTINGS)
    assert first["features"] == second["features"]
    assert first["active"] == second["active"]
    assert [e.get("positive_movie_ids") for e in first["history"]] == [
        e.get("positive_movie_ids") for e in second["history"]]


def test_strict_labels_and_offline_cache(tmp_path):
    bad = CachedLLM(tmp_path, "test", transport=lambda _: '{"labels": []}')
    with pytest.raises(ValueError, match="every item"):
        classify(bad, ["Movie"], "Feature", 10)
    assert not list(tmp_path.glob("*.json"))
    good = CachedLLM(tmp_path, "test", transport=lambda _: '{"labels":[{"id":0,"present":true}]}')
    assert classify(good, ["Movie"], "Feature", 10) == [1]
    offline = CachedLLM(tmp_path, "test", offline=True)
    assert classify(offline, ["Movie"], "Feature", 10) == [1]
    with pytest.raises(FileNotFoundError, match="Offline"):
        classify(offline, ["Another movie"], "Feature", 10)


def test_model_change_does_not_reuse_response(tmp_path):
    a = CachedLLM(tmp_path, "model-a", transport=lambda _: '{"labels":[{"id":0,"present":true}]}')
    assert classify(a, ["Movie"], "Feature", 10) == [1]
    with pytest.raises(FileNotFoundError, match="Offline"):
        classify(CachedLLM(tmp_path, "model-b", offline=True), ["Movie"], "Feature", 10)


def test_svd_movie_ids_and_resume_validation(tmp_path):
    dense = np.array([[5, 0, 3, 0, 0], [4, 2, 0, 0, 1],
                      [3, 0, 1, 4, 0], [2, 3, 0, 1, 0],
                      [5, 0, 2, 0, 1], [1, 4, 3, 0, 0]], dtype=np.float32)
    sparse.save_npz(tmp_path/"ratings.npz", sparse.csr_matrix(dense))
    titles = tmp_path/"titles.csv"
    titles.write_text("1,2000,Movie, with a comma\n2,NULL,Two\n3,2002,Three\n"
                      "4,2003,Four\n5,2004,Five\n")
    data = prepare(tmp_path/"ratings.npz", titles, tmp_path/"out.npz", dimensions=2, movies=5)
    assert data.items[0] == "Movie, with a comma (2000)"
    _, _, vt = np.linalg.svd(dense, full_matrices=False)
    expected = vt[:2, data.movie_ids-1].T
    np.testing.assert_allclose(data.targets @ data.targets.T, expected @ expected.T, atol=1e-5)
    same = prepare(tmp_path/"ratings.npz", titles, tmp_path/"out.npz", dimensions=2, movies=5)
    assert same.identity() == data.identity()
    with pytest.raises(ValueError, match="different"):
        prepare(tmp_path/"ratings.npz", titles, tmp_path/"out.npz", dimensions=1, movies=5)


def test_numerical_split_improves_fit():
    y = np.r_[np.full((20, 2), -2.), np.full((20, 2), 2.)]
    h = np.ones((40, 1))
    q = numerical_split(h, y, seed=3, iterations=30)
    assert (q[:20] > .5).all() != (q[20:] > .5).all()
    assert np.isfinite(q).all()


def test_data_validation(tmp_path):
    d = toy_data()
    save(tmp_path/"data.npz", d)
    assert load(tmp_path/"data.npz").identity() == d.identity()
    d.test = d.train[:8]
    with pytest.raises(ValueError, match="partition"):
        d.validate()

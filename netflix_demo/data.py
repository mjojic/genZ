"""Load prepared targets or compute Vt movie coordinates from sparse ratings."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds

from cache import save_json


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class MovieData:
    items: list[str]
    targets: np.ndarray
    train: np.ndarray
    test: np.ndarray
    movie_ids: np.ndarray

    def validate(self):
        n = len(self.items)
        if (self.targets.ndim != 2 or self.targets.shape[0] != n
                or self.targets.shape[1] < 1 or not np.isfinite(self.targets).all()):
            raise ValueError("Targets must be a finite movies-by-dimensions matrix.")
        if len(self.movie_ids) != n or len(np.unique(self.movie_ids)) != n:
            raise ValueError("Movie IDs must be unique and aligned with the targets.")
        if any(not isinstance(t, str) or not t.strip() for t in self.items):
            raise ValueError("Every movie needs a title/year string.")
        for indices in (self.train, self.test):
            if indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices):
                raise ValueError("Train and test indices must be nonempty integer vectors.")
        joined = np.concatenate([self.train, self.test])
        if not np.array_equal(np.sort(joined), np.arange(n)):
            raise ValueError("Train/test indices must partition the movies exactly.")

    def identity(self):
        self.validate()
        digest = hashlib.sha256()
        digest.update(json.dumps(self.items, ensure_ascii=False).encode())
        for array in (self.targets, self.train, self.test, self.movie_ids):
            digest.update(str(array.shape).encode())
            digest.update(array.dtype.str.encode())
            digest.update(np.ascontiguousarray(array).tobytes())
        return digest.hexdigest()


def load(path):
    with np.load(path, allow_pickle=False) as d:
        result = MovieData(d["items"].tolist(), d["targets"], d["train"],
                           d["test"], d["movie_ids"])
    result.validate()
    return result


def save(path, data):
    data.validate()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # An interrupted preparation is not accepted as a completed data file.
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, items=np.asarray(data.items), targets=data.targets,
                            train=data.train, test=data.test, movie_ids=data.movie_ids)
    tmp.replace(path)


def download(manifest, directory):
    """Explicit, checksum-verified download; nothing is fetched on import."""
    info = json.loads(Path(manifest).read_text(encoding="utf-8"))
    destination = Path(directory) / "netflix_data.npz"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha256(destination) != info["sha256"]:
            raise ValueError(f"Existing file has the wrong checksum: {destination}")
        return destination
    partial = destination.with_suffix(".partial")
    try:
        urllib.request.urlretrieve(info["url"], partial)
        if sha256(partial) != info["sha256"]:
            raise ValueError("Downloaded Netflix matrix failed its SHA-256 check.")
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)
    return destination


def prepare(ratings_path, titles_path, output, *, dimensions=32, movies=512, seed=42):
    """Missing ratings are sparse zeros, matching the original experiment.

    Fit SVD on the full matrix (a fixed target representation), then split movies
    for supervised GenZ learning. This is not an inductive recommender benchmark.
    """
    if dimensions < 1 or movies < 3:
        raise ValueError("Need positive dimensions and at least three movies.")
    output = Path(output)
    spec = {"ratings_sha256": sha256(ratings_path), "titles_sha256": sha256(titles_path),
            "dimensions": dimensions, "movies": movies, "seed": seed,
            "method": "uncentered-sparse-SVD-Vt-v1"}
    metadata = output.with_suffix(".json")
    if output.exists():
        if not metadata.exists() or json.loads(metadata.read_text())["configuration"] != spec:
            raise ValueError("Prepared output belongs to different inputs/settings; use a new path.")
        return load(output)
    ratings = sparse.load_npz(ratings_path).tocsr()
    if (dimensions >= min(ratings.shape) or movies > ratings.shape[1]
            or not np.isfinite(ratings.data).all()
            or np.any((ratings.data < 1) | (ratings.data > 5))):
        raise ValueError("Invalid dimensions/movie count or ratings outside 1..5.")
    ratings.sum_duplicates()
    if np.any(ratings.data > 5):
        raise ValueError("Duplicate ratings produced values above five.")
    counts = np.asarray(ratings.getnnz(axis=0))
    indices = np.lexsort((np.arange(len(counts)), -counts))[:movies]
    if np.any(counts[indices] == 0):
        raise ValueError("Selected movies include unrated columns.")
    titles = {}
    with Path(titles_path).open(encoding="latin-1") as f:
        for line in f:
            movie_id, year, title = line.rstrip("\r\n").split(",", 2)
            ident = int(movie_id)
            if ident in titles:
                raise ValueError(f"Duplicate movie ID {ident}.")
            titles[ident] = f"{title} ({year})" if year != "NULL" else title
    items = [titles[int(i)+1] for i in indices]
    print(f"SVD on {ratings.shape}, {ratings.nnz:,} ratings; this may take several minutes.")
    # No dense users-by-movies matrix and no U factor are materialized.
    _, singular, vt = svds(ratings, k=dimensions, which="LM",
                           return_singular_vectors="vh", random_state=seed)
    order = np.argsort(singular)[::-1]
    vt, singular = vt[order], singular[order]
    # Canonicalize arbitrary signs for repeatable exports.
    signs = np.sign(vt[np.arange(dimensions), np.argmax(abs(vt), axis=1)])
    vt *= signs[:, None]
    permutation = np.random.default_rng(seed).permutation(movies)
    cut = int(round(.8 * movies))
    result = MovieData(items, vt[:, indices].T.astype(float),
                       permutation[:cut], permutation[cut:], indices+1)
    save(output, result)
    save_json(metadata, {"configuration": spec, "ratings_shape": list(ratings.shape),
                        "singular_values": singular.tolist(),
                        "target": "Vt.T, not Vt.T times singular values"})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratings", type=Path, required=True)
    parser.add_argument("--titles", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("prepared/netflix_512.npz"))
    parser.add_argument("--dimensions", type=int, default=32)
    parser.add_argument("--movies", type=int, default=512)
    args = parser.parse_args()
    prepare(args.ratings, args.titles, args.output, dimensions=args.dimensions, movies=args.movies)

"""Optional FAISS-based image retrieval: find images similar to a text query or another image."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import IMAGES_DIR, INDEX_PATH, DATA_DIR


def get_encoder():
    """CLIP model for image and text embeddings (same space)."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("clip-ViT-B-32")


def build_index(
    images_dir: Optional[Path] = None,
    index_path: Optional[Path] = None,
    extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp"),
) -> Tuple["faiss.Index", List[Path]]:
    """
    Encode all images in `images_dir` and build a FAISS index.
    Returns (faiss_index, list of image paths in same order as index).
    """
    import faiss

    images_dir = images_dir or IMAGES_DIR
    index_path = index_path or INDEX_PATH
    images_dir = Path(images_dir)
    images_dir.mkdir(parents=True, exist_ok=True)

    paths = [
        p
        for p in images_dir.rglob("*")
        if p.suffix.lower() in extensions and p.is_file()
    ]
    if not paths:
        raise FileNotFoundError(f"No images found in {images_dir}")

    model = get_encoder()
    # SentenceTransformer CLIP can encode list of image paths
    embeddings = model.encode([str(p) for p in paths], show_progress_bar=True)
    embeddings = np.asarray(embeddings).astype("float32")
    dim = embeddings.shape[1]

    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    index_path = Path(index_path)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    meta_path = index_path.with_suffix(index_path.suffix + ".paths.txt")
    with open(meta_path, "w") as f:
        f.write("\n".join(str(p.resolve()) for p in paths))

    return index, paths


def load_index(
    index_path: Optional[Path] = None,
) -> Tuple["faiss.Index", List[Path]]:
    """Load existing FAISS index and path list."""
    import faiss

    index_path = Path(index_path or INDEX_PATH)
    if not index_path.exists():
        raise FileNotFoundError(f"Index not found: {index_path}. Run build_index first.")
    index = faiss.read_index(str(index_path))
    meta_path = index_path.with_suffix(index_path.suffix + ".paths.txt")
    with open(meta_path) as f:
        paths = [Path(line.strip()) for line in f if line.strip()]
    return index, paths


def search(
    query: str,
    k: int = 5,
    index_path: Optional[Path] = None,
) -> List[Tuple[Path, float]]:
    """
    Search for images matching the text query.
    Returns list of (path, L2 distance) for top-k.
    """
    index, paths = load_index(index_path)
    model = get_encoder()
    q = model.encode([query], show_progress_bar=False)
    q = np.asarray(q).astype("float32")
    k = min(k, index.ntotal)
    distances, indices = index.search(q, k)
    return [(paths[i], float(distances[0][j])) for j, i in enumerate(indices[0])]


def search_by_image(
    image_path: Path,
    k: int = 5,
    index_path: Optional[Path] = None,
) -> List[Tuple[Path, float]]:
    """Search for images similar to the given image."""
    index, paths = load_index(index_path)
    model = get_encoder()
    emb = model.encode([str(image_path)], show_progress_bar=False)
    emb = np.asarray(emb).astype("float32")
    k = min(k, index.ntotal)
    distances, indices = index.search(emb, k)
    return [(paths[i], float(distances[0][j])) for j, i in enumerate(indices[0])]


if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    print("Building index from", IMAGES_DIR)
    idx, path_list = build_index()
    print("Indexed", len(path_list), "images. Saved to", INDEX_PATH)
    print("Example search:")
    for path, dist in search("a dog", k=3):
        print(" ", path.name, dist)

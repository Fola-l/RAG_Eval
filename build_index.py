"""
Builds the passage file and the two retrieval indexes used by shared.py:

  docs_100k.json    first 100,000 rows of the BeIR/nq corpus, in corpus order
                    (not a random sample); passage text only, titles dropped
  faiss_100k_v2.bin DPR context-encoder embeddings, not normalised,
                    in an exact inner-product index
  bm25_100k.pkl     BM25Okapi over lowercased, whitespace-split text

The passage and FAISS steps follow notebooks/build_index_colab.ipynb (run on
a GPU); the BM25 step is the one in shared.py. Encoding uses a GPU (CUDA or
Apple MPS) if there is one and is slow on CPU. Existing files are not
overwritten.

Usage: python build_index.py [--out DIR] [--batch-size N]
Lower the batch size if the GPU runs out of memory.
"""

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import pickle

import faiss
import numpy as np
import torch
from datasets import load_dataset
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

N_PASSAGES       = 100_000
DATASET_REVISION = "b7253e6c379163d024ddb1d6948152a91a2e3b46"
ENCODER          = "sentence-transformers/facebook-dpr-ctx_encoder-single-nq-base"
ENCODER_REVISION = "726b23c83299b365220795d7f481e49649f629c5"

parser = argparse.ArgumentParser()
parser.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
parser.add_argument("--batch-size", type=int, default=16)
args = parser.parse_args()
out_dir = args.out
os.makedirs(out_dir, exist_ok=True)

docs_path  = os.path.join(out_dir, "docs_100k.json")
faiss_path = os.path.join(out_dir, "faiss_100k_v2.bin")
bm25_path  = os.path.join(out_dir, "bm25_100k.pkl")

print("Loading BeIR/nq corpus...")
corpus = load_dataset("BeIR/nq", "corpus", split="corpus", revision=DATASET_REVISION)
subset = corpus.select(range(N_PASSAGES))
ids, texts = list(subset["_id"]), list(subset["text"])

if not os.path.exists(docs_path):
    with open(docs_path, "w") as f:
        json.dump({"ids": ids, "texts": texts}, f)
    print(f"Saved {docs_path}")

if not os.path.exists(bm25_path):
    print("Building BM25 index...")
    bm25 = BM25Okapi([t.lower().split() for t in texts])
    with open(bm25_path, "wb") as f:
        pickle.dump(bm25, f)
    print(f"Saved {bm25_path}")

if not os.path.exists(faiss_path):
    print("Encoding passages...")
    encoder = SentenceTransformer(ENCODER, revision=ENCODER_REVISION)
    # Encode in chunks and release cached memory after each one; without this,
    # Apple MPS runs out of memory partway through
    chunks = []
    for start in range(0, len(texts), 1000):
        chunks.append(encoder.encode(texts[start:start + 1000], batch_size=args.batch_size,
                                     show_progress_bar=False, convert_to_numpy=True))
        if encoder.device.type == "mps":
            torch.mps.empty_cache()
        print(f"  {start + len(chunks[-1]):,}/{len(texts):,}", flush=True)
    embeddings = np.concatenate(chunks)
    embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, faiss_path)
    print(f"Saved {faiss_path}")

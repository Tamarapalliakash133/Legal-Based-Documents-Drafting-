import hashlib
import json
import os
import pickle

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

import rag.config as config
from store_logs.db import collection
from rag.cache_file import get_cached_embeddings


def _file_signature(pdf_path):
    digest = hashlib.sha256()
    with open(pdf_path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    stat = os.stat(pdf_path)
    return {
        "pdf_path": os.path.abspath(pdf_path),
        "sha256": digest.hexdigest(),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "chunk_size": config.CHUNK_SIZE,
        "chunk_overlap": config.CHUNK_OVERLAP,
    }


def _index_is_current(pdf_path):
    if not all(os.path.exists(p) for p in (
        config.FAISS_DIR,
        config.BM25_DOCS_PATH,
        config.INDEX_MANIFEST_PATH,
    )):
        return False
    try:
        with open(config.INDEX_MANIFEST_PATH, "r", encoding="utf-8") as f:
            saved = json.load(f)
        current = _file_signature(pdf_path)
        return saved == current
    except (OSError, json.JSONDecodeError):
        return False

def load_and_chunk(pdf_path:str):
    if not os.path.exists(pdf_path):
        collection.insert_one({
            "file" : "not found",
            "file_name" : pdf_path
        })
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    loader = PyPDFLoader(pdf_path)
    pages = loader.load()

    #logs
    collection.insert_one({
        "loaded_pdf_path" : pdf_path,
        "length_of_pages" : len(pages)
    })

    splitter = RecursiveCharacterTextSplitter(
        chunk_size = config.CHUNK_SIZE,
        chunk_overlap = config.CHUNK_OVERLAP,
        separators = ["\n\n","\n","."," ",""]
    )

    chunks = splitter.split_documents(pages)

    #logs
    collection.insert_one({
        "no_of_chunks" : len(chunks),
        "chunk_size" : config.CHUNK_SIZE,
        "chunk_overlap" : config.CHUNK_OVERLAP
    })
    return chunks


def build_index(force_rebuild : bool = False):
    os.makedirs(config.STORE_DIR,exist_ok = True)

    if not force_rebuild and _index_is_current(config.PDF_PATH):
        with open(config.INDEX_MANIFEST_PATH, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        config.INDEX_SIGNATURE = manifest["sha256"]
        collection.insert_one({
            "found_file": "yes and skip rebuilding",
            "pdf_path": manifest["pdf_path"],
            "pdf_sha256": manifest["sha256"],
        })
        return

    chunks = load_and_chunk(config.PDF_PATH)
    embeddings = get_cached_embeddings()

    vectorstore = FAISS.from_documents(chunks,embeddings)
    vectorstore.save_local(config.FAISS_DIR)

    collection.insert_one({
        "semantic_store" : config.FAISS_DIR
    })

    with open(config.BM25_DOCS_PATH,"wb") as f:
        pickle.dump(chunks,f)

    manifest = _file_signature(config.PDF_PATH)
    with open(config.INDEX_MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f)
    config.INDEX_SIGNATURE = manifest["sha256"]

    collection.insert_one({
        "bm25_chunks": config.BM25_DOCS_PATH,
        "index_manifest": config.INDEX_MANIFEST_PATH,
        "pdf_path": manifest["pdf_path"],
        "pdf_sha256": manifest["sha256"],
    })

if __name__ == "__main__":
    build_index(force_rebuild = True)




import os, json, pathlib
from typing import List, Dict, Any

# Optional imports
try:
    from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, load_index_from_storage
    from llama_index.embeddings.openai import OpenAIEmbedding  # example provider
    _LLAMA_OK = True
except Exception:
    _LLAMA_OK = False



# ---------- RAG Helper (Qdrant-preferred with graceful fallback) ----------
import os, pathlib
from typing import List, Dict, Any

# Optional heavy deps
_LLAMA_OK = False
_QDRANT_OK = False
try:
    from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, load_index_from_storage, Settings
    from llama_index.embeddings.openai import OpenAIEmbedding  # example; swap if needed
    from llama_index.vector_stores.qdrant import QdrantVectorStore
    _LLAMA_OK = True
except Exception:
    pass
try:
    from qdrant_client import QdrantClient
    _QDRANT_OK = True
except Exception:
    pass

class RAGHelper:
    def __init__(self, base_dir: str = "rag_store"):
        self.base = pathlib.Path(base_dir)
        self.base.mkdir(exist_ok=True, parents=True)
        self.index = None
        # Qdrant config via env
        self.q_url = os.getenv("QDRANT_URL", None)
        self.q_api = os.getenv("QDRANT_API_KEY", None)
        self.q_collection = os.getenv("QDRANT_COLLECTION", "kafaa_oe_docs")

    def _qdrant_ctx(self):
        if not (_LLAMA_OK and _QDRANT_OK and self.q_url):
            return None
        client = QdrantClient(url=self.q_url, api_key=self.q_api) if self.q_api else QdrantClient(url=self.q_url)
        vs = QdrantVectorStore(client=client, collection_name=self.q_collection)
        return StorageContext.from_defaults(vector_store=vs)

    def index_paths(self, paths: List[str]) -> str:
        # If LlamaIndex not present: fallback to naive store
        if not _LLAMA_OK:
            txts = []
            for p in paths:
                try: txts.append(open(p, 'r', encoding='utf-8', errors='ignore').read())
                except Exception: pass
            (self.base / "fallback_corpus.txt").write_text("\n\n".join(txts), encoding="utf-8")
            return "fallback"
        # Build docs
        docs = []
        for p in paths:
            try:
                d = SimpleDirectoryReader(input_files=[p]).load_data()
                docs.extend(d)
            except Exception:
                pass
        if not docs:
            return "empty"
        # Prefer Qdrant vector store if configured
        sc = self._qdrant_ctx()
        if sc:
            self.index = VectorStoreIndex.from_documents(docs, storage_context=sc)
            # Qdrant persists in its DB; also drop a small marker locally
            (self.base / "qdrant_pointer.txt").write_text(f"{self.q_url}|{self.q_collection}", encoding="utf-8")
            return "qdrant"
        # Else, local storage
        self.index = VectorStoreIndex.from_documents(docs)
        self.index.storage_context.persist(persist_dir=str(self.base))
        return "local"

    def answer(self, question: str, extra_context: str = "") -> Dict[str, Any]:
        # LlamaIndex with local store or Qdrant pointer
        if _LLAMA_OK:
            try:
                sc = None
                if (self.base / "qdrant_pointer.txt").exists():
                    # use qdrant-backed context
                    sc = self._qdrant_ctx()
                elif (self.base / "storage.json").exists() or (self.base / "docstore.json").exists():
                    sc = StorageContext.from_defaults(persist_dir=str(self.base))
                if sc:
                    try:
                        index = load_index_from_storage(storage_context=sc)
                    except Exception:
                        index = None
                else:
                    index = None
                if index:
                    q = question + ("\nContext:\n"+extra_context if extra_context else "")
                    resp = index.as_query_engine().query(q)
                    text = str(resp)
                    sources = []
                    try:
                        for n in getattr(resp, "source_nodes", [])[:5]:
                            try:
                                sources.append(getattr(n, "node", n).get_content()[:400])
                            except Exception:
                                pass
                    except Exception:
                        pass
                    return {"answer": text, "source_nodes": sources}
            except Exception:
                pass
        # Fallback naive
        corpus = (self.base / "fallback_corpus.txt")
        snippet = ""
        if corpus.exists():
            t = corpus.read_text(encoding="utf-8", errors="ignore")
            snippet = t[:1200]
        return { "answer": f"(Ungrounded draft) {question}\n{extra_context[:400]}", "source_nodes": [snippet] }

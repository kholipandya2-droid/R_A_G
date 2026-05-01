import os
import json
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.document_loaders import TextLoader, PyPDFLoader, CSVLoader
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever

from langchain.retrievers.ensemble import EnsembleRetriever

from sentence_transformers import CrossEncoder
from typing import List, Optional
import argparse
from llm import get_llm


load_dotenv()
# ← change your question here

def clean_text(text: str) -> str:
    """
    Normalize whitespace while preserving content semantics.
    """
    return " ".join(text.split()).strip()


ALLOWED_EXTENSIONS = {".txt", ".pdf", ".csv"}


def _safe_path(path: str, base_dir: Optional[str] = None) -> str:
    """
    Resolve and validate a file path to prevent path traversal attacks.
    If base_dir is provided, ensures the resolved path stays within it.
    """
    resolved = Path(path).resolve()
    if base_dir is not None:
        base = Path(base_dir).resolve()
        try:
            resolved.relative_to(base)
        except ValueError:
            raise ValueError(f"Path traversal detected: {path}")
    if not resolved.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return str(resolved)


def load_inputs(paths: Optional[List[str]] = None, raw_texts: Optional[List[str]] = None) -> List[Document]:
    """
    Load TXT, PDF, CSV, and raw text into LangChain Document objects.
    """
    docs: List[Document] = []

    allowed_base = str(Path.cwd().resolve())
    for path in paths or []:
        safe = _safe_path(path, base_dir=allowed_base)
        ext = Path(safe).suffix.lower()

        if ext not in ALLOWED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {path}")

        if ext == ".txt":
            docs.extend(TextLoader(safe, encoding="utf-8").load())
        elif ext == ".pdf":
            docs.extend(PyPDFLoader(safe).load())
        elif ext == ".csv":
            docs.extend(CSVLoader(file_path=safe).load())

    for i, text in enumerate(raw_texts or []):
        docs.append(
            Document(
                page_content=text,
                metadata={"source": f"raw_text_{i}", "type": "raw_text"},
            )
        )

    return docs


def chunk_documents(
    docs: List[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> List[Document]:
    """
    Split documents into smaller chunks using LangChain's recursive splitter.
    """
    cleaned_docs = [
        Document(
            page_content=clean_text(doc.page_content),
            metadata=dict(doc.metadata or {}),
        )
        for doc in docs
    ]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(cleaned_docs)

    seen = set()
    unique_chunks = []
    for chunk in chunks:
        if chunk.page_content not in seen:
            seen.add(chunk.page_content)
            unique_chunks.append(chunk)

    for i, chunk in enumerate(unique_chunks):
        chunk.metadata = dict(chunk.metadata or {})
        chunk.metadata["chunk_id"] = i

    return unique_chunks


def save_docs_json(docs: List[Document], path: str) -> None:
    """
    Persist chunked documents to JSON for rebuilding BM25 on load.
    """
    safe = str(Path(path).resolve())
    payload = [
        {"page_content": doc.page_content, "metadata": doc.metadata}
        for doc in docs
    ]
    with open(safe, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_docs_json(path: str) -> List[Document]:
    """
    Load persisted chunked documents from JSON.
    """
    safe = str(Path(path).resolve())
    with open(safe, "r", encoding="utf-8") as f:
        payload = json.load(f)

    return [
        Document(page_content=item["page_content"], metadata=item["metadata"])
        for item in payload
    ]


class HybridRAG:
    """
    Minimal production-style Hybrid RAG:
    BM25 + Dense FAISS retrieval -> CrossEncoder reranking -> LLM answer
    """

    def __init__(
        self,
        persist_dir: str = "artifacts",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        dense_k: int = 10,
        sparse_k: int = 10,
        fused_k: int = 12,
        final_k: int = 5,
        dense_weight: float = 0.6,
        sparse_weight: float = 0.4,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
    ) -> None:
        self.persist_dir = persist_dir
        self.docs_json = os.path.join(persist_dir, "docs.json")
        self.faiss_dir = os.path.join(persist_dir, "faiss")

        self.dense_k = dense_k
        self.sparse_k = sparse_k
        self.fused_k = fused_k
        self.final_k = final_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
        self.reranker = CrossEncoder(reranker_model)
        self.llm = get_llm()

        self.docs: List[Document] = []
        self.vectorstore: Optional[FAISS] = None
        self.hybrid_retriever: Optional[EnsembleRetriever] = None

    def ingest(
        self,
        paths: Optional[List[str]] = None,
        raw_texts: Optional[List[str]] = None,
    ) -> None:
        """
        Load, split, persist documents, and build FAISS index.
        """
        os.makedirs(self.persist_dir, exist_ok=True)

        base_docs = load_inputs(paths=paths, raw_texts=raw_texts)
        chunks = chunk_documents(
            base_docs,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        if not chunks:
            raise ValueError("No chunks were created from input data.")

        self.docs = chunks
        save_docs_json(self.docs, self.docs_json)

        self.vectorstore = FAISS.from_documents(self.docs, self.embeddings)
        self.vectorstore.save_local(self.faiss_dir)

        print(f"[OK] Ingested {len(self.docs)} chunks into {self.persist_dir}")

    def load(self) -> None:
        """
        Load persisted docs and FAISS index, then rebuild hybrid retriever.
        """
        persist_base = str(Path(self.persist_dir).resolve())
        safe_docs_json = _safe_path(self.docs_json, base_dir=persist_base)
        safe_faiss_dir = _safe_path(self.faiss_dir, base_dir=persist_base)

        self.docs = load_docs_json(safe_docs_json)

        self.vectorstore = FAISS.load_local(
            safe_faiss_dir,
            self.embeddings,
            allow_dangerous_deserialization=True,
        )

        dense_retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": self.dense_k}
        )

        sparse_retriever = BM25Retriever.from_documents(self.docs)
        sparse_retriever.k = self.sparse_k

        self.hybrid_retriever = EnsembleRetriever(
            retrievers=[sparse_retriever, dense_retriever],
            weights=[self.sparse_weight, self.dense_weight],
        )

    def retrieve(self, query: str) -> List[Document]:
        """
        Run hybrid retrieval and rerank results with a CrossEncoder.
        """
        if self.hybrid_retriever is None:
            self.load()

        candidates = self.hybrid_retriever.invoke(query)[: self.fused_k]

        if not candidates:
            return []

        pairs = [(query, doc.page_content) for doc in candidates]
        scores = self.reranker.predict(pairs)

        ranked = sorted(
            zip(candidates, scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )

        top_docs: List[Document] = []
        for doc, score in ranked[: self.final_k]:
            metadata = dict(doc.metadata or {})
            metadata["rerank_score"] = float(score)

            top_docs.append(
                Document(
                    page_content=doc.page_content,
                    metadata=metadata,
                )
            )

        return top_docs

    def build_context(self, docs: List[Document]) -> str:
        """
        Format retrieved documents into final LLM context.
        """
        return "\n\n---\n\n".join(
            [
                (
                    f"[Doc {i + 1}]\n"
                    f"Source: {doc.metadata.get('source', 'unknown')}\n"
                    f"Chunk: {doc.metadata.get('chunk_id', 'n/a')}\n"
                    f"RerankScore: {doc.metadata.get('rerank_score', 'n/a')}\n"
                    f"Content:\n{doc.page_content}"
                )
                for i, doc in enumerate(docs)
            ]
        )

    def answer(self, query: str) -> dict:
        """
        Retrieve context and generate the final grounded answer.
        """
        docs = self.retrieve(query)
        context = self.build_context(docs)

        prompt = ChatPromptTemplate.from_template(
            """
You are a careful RAG assistant.

Use ONLY the retrieved context below to answer the question.

Rules:
1. If the answer is directly supported by the context, answer clearly and concisely.
2. If the context is insufficient, say:
   "I don't have enough evidence in the retrieved context to answer confidently."
3. Do not hallucinate.
4. Do not cite document numbers or mention the context in your answer.

Context:
{context}

Question:
{question}
            """.strip()
        )

        chain = prompt | self.llm | StrOutputParser()
        answer = chain.invoke({"context": context, "question": query})

        return {
            "question": query,
            "answer": answer,
            "documents": [
                {
                    "source": doc.metadata.get("source"),
                    "chunk_id": doc.metadata.get("chunk_id"),
                    "rerank_score": doc.metadata.get("rerank_score"),
                    "text": doc.page_content,
                }
                for doc in docs
            ],
        }


def build_parser() -> argparse.ArgumentParser:
    """
    CLI parser for ingest and query commands.
    """
    parser = argparse.ArgumentParser(
        description="Minimal production-style LangChain Hybrid RAG"
    )
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    ingest_parser = subparsers.add_parser("ingest")
    ingest_parser.add_argument("--inputs", nargs="*", default=[])
    ingest_parser.add_argument("--raw-text", nargs="*", default=[])
    ingest_parser.add_argument("--persist-dir", default="artifacts")
    ingest_parser.add_argument("--chunk-size", type=int, default=800)
    ingest_parser.add_argument("--chunk-overlap", type=int, default=120)

    query_parser = subparsers.add_parser("query")
    query_parser.add_argument("--question", required=True)
    query_parser.add_argument("--persist-dir", default="artifacts")

    return parser


INPUT_FILES = [
    "data/rag_large_context.txt",   # ← change to your file path
]

QUESTION = "summaries it"  


def main() -> None:
    """
    Entry point: ingest files and print only the LLM answer.
    """
    rag = HybridRAG()
    rag.ingest(paths=INPUT_FILES)
    result = rag.answer(QUESTION)
    print(result["answer"])


if __name__ == "__main__":
    main()
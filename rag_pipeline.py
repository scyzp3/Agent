import os
from pathlib import Path
from typing import Dict, List

from openai import OpenAI

from retriever import VectorStoreManager


DEFAULT_LLM_BASE_URL = "http://localhost:11434/v1"
DEFAULT_LLM_MODEL = "deepseek-r1:7b"


def _load_pdf_loader():
    """按 LangChain 版本加载 PDF 读取器。"""
    try:
        from langchain_community.document_loaders import PyPDFLoader
    except ImportError:
        from langchain.document_loaders import PyPDFLoader
    return PyPDFLoader


def _load_text_splitter():
    """按 LangChain 版本加载递归文本切分器。"""
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except ImportError:
        from langchain.text_splitter import RecursiveCharacterTextSplitter
    return RecursiveCharacterTextSplitter


class RAGPipeline:
    """RAG 主流程：PDF 加载 -> 切分 -> 入库 -> 检索 -> LLM 生成。"""

    def __init__(self):
        self.retriever = VectorStoreManager()
        # 使用 OpenAI-compatible API，既可连接 Ollama，也可连接 DashScope/OpenAI 等服务。
        self.client = OpenAI(
            base_url=os.getenv("LLM_BASE_URL", DEFAULT_LLM_BASE_URL),
            api_key=os.getenv("LLM_API_KEY", "ollama"),
        )
        self.model = os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL)

    @property
    def has_vector_store(self) -> bool:
        return self.retriever.has_store

    @property
    def indexed_document_count(self) -> int:
        if self.retriever.vector_store is None:
            return 0
        # LangChain FAISS 的 docstore 保存了每个 chunk 对应的 Document。
        return len(self.retriever.vector_store.docstore._dict)

    def ingest_pdf(self, pdf_path: Path) -> Dict:
        """读取 PDF，按 chunk_size/chunk_overlap 切块，然后写入 FAISS。"""
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        PyPDFLoader = _load_pdf_loader()
        RecursiveCharacterTextSplitter = _load_text_splitter()

        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=int(os.getenv("CHUNK_SIZE", "500")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "50")),
            # 先按段落和句子切，再退化到空格/字符，兼顾中文和英文文档。
            separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
        )
        chunks = splitter.split_documents(pages)

        for chunk in chunks:
            # 保留来源文件名，接口返回 sources 时可追溯答案依据。
            chunk.metadata["source_file"] = pdf_path.name

        added = self.retriever.add_documents(chunks)
        return {"pages": len(pages), "chunks": added}

    def retrieve(self, question: str, top_k: int = 3) -> List:
        """单独暴露检索能力，便于调试 Top-K 命中文本。"""
        return self.retriever.search(question, top_k=top_k)

    def ask(self, question: str, top_k: int = 3) -> Dict:
        """完整问答流程：先检索相关文本，再把上下文交给 LLM 生成答案。"""
        docs = self.retrieve(question, top_k=top_k)
        context = "\n\n".join(
            f"[Source {idx + 1}]\n{doc.page_content}" for idx, doc in enumerate(docs)
        )
        answer = self._generate_answer(question, context)
        return {
            "answer": answer,
            "sources": [
                {"content": doc.page_content, "metadata": doc.metadata} for doc in docs
            ],
        }

    def _generate_answer(self, question: str, context: str) -> str:
        """调用 LLM。提示词要求模型只基于检索上下文回答，降低幻觉。"""
        prompt = f"""请基于以下上下文回答问题。
如果上下文中没有答案，请明确说明“我无法从已上传文档中找到答案”，不要编造。

Context:
{context}

Question:
{question}
"""
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "你是一个严谨的企业知识库问答助手，回答必须基于检索到的文档内容。",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=float(os.getenv("LLM_TEMPERATURE", "0.2")),
        )
        return completion.choices[0].message.content or ""

    def list_documents(self) -> List[Dict]:
        """按源文件聚合当前索引里的 chunk 数量。"""
        if self.retriever.vector_store is None:
            return []

        seen = {}
        for doc in self.retriever.vector_store.docstore._dict.values():
            source = doc.metadata.get("source_file") or doc.metadata.get("source")
            if not source:
                continue
            seen.setdefault(source, 0)
            seen[source] += 1

        return [{"file": name, "chunks": count} for name, count in sorted(seen.items())]

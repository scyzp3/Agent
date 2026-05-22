from pathlib import Path
from typing import Iterable, List

from embeddings import get_embedding_model


VECTOR_STORE_DIR = Path("vector_store")


def _load_faiss_class():
    """按当前安装的 LangChain 版本加载 FAISS 封装类。"""
    try:
        from langchain_community.vectorstores import FAISS
    except ImportError:
        from langchain.vectorstores import FAISS
    return FAISS


class VectorStoreManager:
    """管理 FAISS 向量库的加载、写入、保存和相似度检索。"""

    def __init__(self, store_dir: Path = VECTOR_STORE_DIR):
        self.store_dir = store_dir
        self.store_dir.mkdir(parents=True, exist_ok=True)
        # Embedding 模型首次写入或加载索引时才初始化，避免服务启动过慢。
        self.embeddings = None
        self.vector_store = self._load_existing_store()

    @property
    def has_store(self) -> bool:
        return self.vector_store is not None

    def _load_existing_store(self):
        """如果本地已经有 FAISS 索引文件，则恢复已有知识库。"""
        index_file = self.store_dir / "index.faiss"
        pkl_file = self.store_dir / "index.pkl"
        if not index_file.exists() or not pkl_file.exists():
            return None

        FAISS = _load_faiss_class()
        return FAISS.load_local(
            str(self.store_dir),
            self._get_embeddings(),
            # FAISS 的 docstore 元数据由 pickle 保存，只加载本项目自己生成的索引。
            allow_dangerous_deserialization=True,
        )

    def _get_embeddings(self):
        """延迟创建 Embedding 模型，供索引构建和查询复用。"""
        if self.embeddings is None:
            self.embeddings = get_embedding_model()
        return self.embeddings

    def save(self) -> None:
        """将内存中的向量库持久化到 vector_store/。"""
        if self.vector_store is not None:
            self.vector_store.save_local(str(self.store_dir))

    def add_documents(self, documents: Iterable) -> int:
        """把切分后的 LangChain Document 写入 FAISS。"""
        docs = list(documents)
        if not docs:
            return 0

        FAISS = _load_faiss_class()
        if self.vector_store is None:
            self.vector_store = FAISS.from_documents(docs, self._get_embeddings())
        else:
            self.vector_store.add_documents(docs)

        self.save()
        return len(docs)

    def search(self, query: str, top_k: int = 3) -> List:
        """根据用户问题返回最相似的 top_k 个文本块。"""
        if self.vector_store is None:
            return []
        return self.vector_store.similarity_search(query, k=top_k)

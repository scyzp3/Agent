import os


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_embedding_model():
    """创建 FAISS 检索使用的 Embedding 模型。

    默认模型较小，适合本地 Demo。可以用环境变量 EMBEDDING_MODEL
    或 EMBEDDING_DEVICE 切换模型和运行设备。
    """
    try:
        # 新版本 LangChain 将 HuggingFace 集成拆到了独立包中。
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:
        # 兼容旧版本 LangChain。
        from langchain_community.embeddings import HuggingFaceEmbeddings

    model_name = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": os.getenv("EMBEDDING_DEVICE", "cpu")},
        # 归一化后，FAISS 的相似度检索更接近余弦相似度效果。
        encode_kwargs={"normalize_embeddings": True},
    )

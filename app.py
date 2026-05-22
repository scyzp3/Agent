from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag_pipeline import RAGPipeline


DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

# FastAPI 应用入口，负责暴露上传、问答、健康检查等 HTTP 接口。
app = FastAPI(
    title="AI Knowledge Assistant",
    description="A PDF-based RAG question answering API.",
    version="1.0.0",
)

# 开发阶段允许跨域访问，便于之后接前端页面或接口调试工具。
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局复用一套 RAG 流水线，避免每次请求都重新加载索引和模型配置。
pipeline = RAGPipeline()


class AskRequest(BaseModel):
    """提问接口的请求体。"""

    question: str = Field(..., min_length=1, description="User question")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of chunks to retrieve")


class Source(BaseModel):
    content: str
    metadata: dict


class AskResponse(BaseModel):
    """提问接口的返回体，sources 用于展示答案依据。"""

    answer: str
    sources: List[Source] = []


def _safe_pdf_name(filename: Optional[str]) -> str:
    """只保留文件名并限制 PDF 类型，避免用户传入路径穿越内容。"""
    name = Path(filename or "uploaded.pdf").name
    if not name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    return name


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "indexed_documents": pipeline.indexed_document_count,
        "has_vector_store": pipeline.has_vector_store,
    }


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)) -> dict:
    """上传 PDF，保存到 data/ 后立即切分并写入向量库。"""
    filename = _safe_pdf_name(file.filename)
    target = DATA_DIR / filename
    content = await file.read()

    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    target.write_bytes(content)
    result = pipeline.ingest_pdf(target)
    return {
        "message": "PDF uploaded and indexed successfully.",
        "file": filename,
        **result,
    }


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    """对已建立的知识库提问，并返回答案及命中的文本片段。"""
    if not pipeline.has_vector_store:
        raise HTTPException(
            status_code=400,
            detail="No vector store found. Upload a PDF first with POST /upload.",
        )

    result = pipeline.ask(request.question, top_k=request.top_k)
    return AskResponse(**result)


@app.get("/documents")
def documents() -> dict:
    """查看当前向量库中按文件聚合的文档索引情况。"""
    return {"documents": pipeline.list_documents()}

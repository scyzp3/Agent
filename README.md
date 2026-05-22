# AI Knowledge Assistant

基于 RAG 的 PDF 智能问答系统，支持上传 PDF、构建 FAISS 向量库，并通过本地 Ollama 或 OpenAI-compatible API 生成答案。

## 功能

- `POST /upload`：上传并索引 PDF
- `POST /ask`：基于已上传文档提问
- `GET /documents`：查看已索引文档
- `GET /health`：健康检查

## 启动

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

默认使用本地 Ollama OpenAI-compatible 接口：

```bash
set LLM_BASE_URL=http://localhost:11434/v1
set LLM_API_KEY=ollama
set LLM_MODEL=deepseek-r1:7b
```

如果使用其他兼容服务，修改以上环境变量即可。

## API 示例

上传 PDF：

```bash
curl -X POST "http://127.0.0.1:8000/upload" -F "file=@./data/example.pdf"
```

提问：

```bash
curl -X POST "http://127.0.0.1:8000/ask" ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"什么是 RAG？\",\"top_k\":3}"
```

## 项目结构

```text
app.py              FastAPI 接口
rag_pipeline.py     RAG 编排：加载、切分、检索、生成
embeddings.py       Embedding 模型配置
retriever.py        FAISS 向量库管理
data/               上传 PDF 存放目录
vector_store/       FAISS 索引目录
```

## Docker

```bash
docker build -t rag-assistant .
docker run -p 8000:8000 rag-assistant
```

容器内默认访问不到宿主机的 `localhost:11434`。如果 LLM 跑在宿主机 Ollama，Windows/macOS 可设置：

```bash
docker run -p 8000:8000 -e LLM_BASE_URL=http://host.docker.internal:11434/v1 rag-assistant
```

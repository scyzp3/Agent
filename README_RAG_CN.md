# AI知识助手（基于RAG的智能问答系统）

## 项目简介

AI知识助手是一个基于 Retrieval-Augmented Generation（RAG）架构开发的智能文档问答系统。

系统支持用户上传 PDF 文档，并通过自然语言进行提问。系统结合语义检索与大语言模型（LLM）生成能力，实现基于文档内容的智能问答。

该项目主要展示以下 AI 工程能力：

- 大模型应用开发
- RAG Pipeline 构建
- Embedding 与向量检索
- AI 系统工程化
- 后端 API 开发
- AI 应用部署

---

## 系统架构

```text
用户问题
    ↓
Embedding模型
    ↓
FAISS向量检索
    ↓
Top-K相关文本块
    ↓
Prompt构建
    ↓
大语言模型（LLM）
    ↓
生成答案
```

---

## 项目功能

- PDF 文档上传与解析
- 文本切分（Chunking）
- Embedding 向量生成
- FAISS 向量数据库检索
- Retrieval-Augmented Generation（RAG）
- FastAPI 后端接口
- Docker 容器化部署
- 智能问答交互

---

## 技术栈

### 后端

- Python
- FastAPI

### LLM 框架

- LangChain

### Embedding 模型

- HuggingFace Sentence Transformers

### 向量数据库

- FAISS

### 大语言模型

- Qwen2
- Llama3
- OpenAI API（可选）

### 部署

- Docker

---

## 项目结构

```text
project/
│
├── app.py
├── rag_pipeline.py
├── embeddings.py
├── retriever.py
├── requirements.txt
├── README.md
│
├── data/
│
├── vector_store/
│
└── docs/
```

---

## Pipeline 详解

### 1. 文档读取（Document Loader）

系统首先读取 PDF 文件，并提取文本内容。

示例代码：

```python
from langchain.document_loaders import PyPDFLoader
```

---

### 2. 文本切分（Chunking）

由于大语言模型存在上下文长度限制，因此需要将长文本切分成较小文本块。

推荐参数：

```python
chunk_size = 500
chunk_overlap = 50
```

为什么需要 Chunking？

- 避免上下文过长
- 提高检索精度
- 提高语义相关性
- 降低推理成本

为什么需要 overlap？

Overlap 可以避免文本上下文断裂。上一段结尾和下一段开头可能存在语义关联，因此需要保留部分重叠内容。

---

### 3. Embedding 生成

系统使用 Embedding 模型将文本转换为高维向量。

Embedding 本质上是文本的向量表示。语义相近的文本在向量空间中距离更近。

推荐模型：

```text
sentence-transformers/all-MiniLM-L6-v2
```

Embedding 的作用：

- 支持语义搜索
- 提高检索准确率
- 实现相似文本匹配

---

### 4. 向量数据库（Vector Database）

系统使用 FAISS 存储 Embedding 向量。

为什么需要向量数据库？

传统数据库通常只能做关键词搜索，而向量数据库支持语义级检索。即使关键词不同，只要语义相似，也可以检索到相关内容。

为什么选择 FAISS？

- 检索速度快
- 部署简单
- 轻量级
- 本地运行方便
- RAG 项目常用

---

### 5. Retriever（检索器）

当用户输入问题时，系统会执行以下流程：

```text
用户问题
↓
Embedding
↓
向量检索
↓
返回 Top-K 相关文本块
```

常用相似度计算方法：

- Cosine Similarity（余弦相似度）

Top-K 表示返回最相关的 K 个文本块，例如 Top-3 或 Top-5。

---

### 6. 大语言模型生成（LLM Generation）

系统将用户问题和检索结果共同发送给 LLM，然后生成最终答案。

Prompt 示例：

```text
请基于以下上下文回答问题。

Context:
{retrieved_context}

Question:
{user_question}
```

---

## 为什么 RAG 比 Fine-Tuning 更适合企业应用？

### 1. 成本更低

RAG 无需重新训练模型，开发和维护成本更低。

### 2. 更新更快

新增文档后即可直接检索，不需要重新训练模型。

### 3. 支持私有知识库

适用于企业内部文档、课程资料、技术手册、产品文档等场景。

### 4. 减少幻觉（Hallucination）

模型回答更加基于真实文档内容，能减少凭空编造答案的问题。

---

## API 示例

### 提问接口

Endpoint：

```http
POST /ask
```

请求示例：

```json
{
  "question": "什么是RAG？"
}
```

返回结果：

```json
{
  "answer": "RAG是一种结合检索系统与大语言模型的生成方法..."
}
```

---

## 项目安装

### 克隆项目

```bash
git clone https://github.com/yourname/ai-knowledge-assistant.git
cd ai-knowledge-assistant
```

### 安装依赖

```bash
pip install -r requirements.txt
```

### 启动项目

```bash
uvicorn app:app --reload
```

---

## Docker 部署

### 构建镜像

```bash
docker build -t rag-assistant .
```

### 启动容器

```bash
docker run -p 8000:8000 rag-assistant
```

---

## 后续可扩展方向

- 多文档检索
- Hybrid Search（BM25 + 向量检索）
- 流式输出
- 多轮对话记忆
- 多模态 RAG
- 云端部署

---

## 项目亮点（简历可写）

该项目展示了：

- RAG 系统构建能力
- LLM 应用开发能力
- Embedding 与向量检索能力
- AI 系统工程化能力
- FastAPI 后端开发能力
- Docker 部署能力

---

## Demo 流程

```text
上传PDF
    ↓
构建向量数据库
    ↓
用户提问
    ↓
检索相关文本
    ↓
LLM生成答案
```

---

## 简历关键词

- Generative AI
- LLM Applications
- RAG
- LangChain
- FastAPI
- FAISS
- Vector Database
- Semantic Search
- AI Systems
- Machine Learning Engineering

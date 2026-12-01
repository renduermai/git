# RAG 问答系统

基于 **ChromaDB** 向量数据库与 **大语言模型（LLM）** 构建的检索增强生成（Retrieval-Augmented Generation）问答系统，支持本地文档喂入、向量化存储与智能问答。

## 功能特性

- 文档加载与文本切分（支持自定义分隔符、分块大小与重叠）
- 文本向量化（支持阿里云百炼 DashScope 嵌入模型）
- ChromaDB 向量持久化存储与 Top-K 相似度检索
- 多平台大模型问答（阿里云百炼 / DeepSeek）

## 项目结构

## 环境要求

- Python 3.11
- 依赖：`openai`、`langchain-openai`、`langchain-community`、`chromadb`、`python-dotenv`、`dashscope`

## 安装与使用

## 使用说明

1. 启动后程序自动读取 `DATA/` 下的文档并向量化存储
2. 在交互界面输入问题，系统检索相关文档片段并交由大模型生成回答
3. 输入 `exit` / `quit` / `q` 退出

## 配置项（config.py）

| 配置 | 默认值 | 说明 |
|------|--------|------|
| `CHUNK_SIZE` | 150 | 文本切分块大小 |
| `CHUNK_OVERLAP` | 30 | 分块重叠长度 |
| `BATCH_SIZE` | 10 | 向量化批处理大小（防限流） |
| `TOP_K` | 5 | 检索返回文档数 |
| `TEMPERATURE` | 0 | 生成温度 |

## 联系方式 / Contact

- 邮箱 / Email：[1124742205@qq.com](mailto:1124742205@qq.com)
- 个人网站 / Website：[myrenduermai.com](https://myrenduermai.com)

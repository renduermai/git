"""
流程：
main函数启动--RAGPipeline--分模块执行

RAGPipeline：
客户视角：喂文档，提问，循环提问，退出
Pipeline：文档处理，问题，循环和退出
文档处理 ingest() ：文档拆分，文档向量化，文档存储
问题 query()：问题向量化，topk文档检索，文档拼接，AI问答
循环和退出 chat()：循环，退出，异常
---
模块：
文档处理 document_loader
向量化(文档和问题) embedding_client
文档存储 vector_store
AI问答 llm_client
"""
from document_loader import DocumentLoader
from embedding_client import EmbeddingClient
from llm_client import LLMClient
from vector_store import VectorStore


class RAGPipeline:
    def __init__(self):
        self.document_loader = DocumentLoader()
        self.embedding_client = EmbeddingClient()
        self.vector_store = VectorStore()
        self.llm_client = LLMClient()

    def ingest(self,file_path):
        #文档读取
        file_contents = self.document_loader.load_file(file_path)
        #文档拆分
        results = self.document_loader.text_splitter(file_contents)
        #文档向量化
        vector_chunks = self.embedding_client.embed_documents(results)
        #文档存储
        self.vector_store.add_documents(results,vector_chunks)


    def query(self,query):
        # 问题向量化
        vector_query = self.embedding_client.embed_query(query)
        # 检索问题相关的 topk 文档
        top_k_docs = self.vector_store.search(vector_query)
        documents = top_k_docs.get("documents",[[]])[0]


        # 打印检索到的文档及相关系数（可选模块）
        distances = top_k_docs.get("distances", [[]])[0]
        print("\n--- 检索到的文档 ---")
        for i, (doc, dist) in enumerate(zip(documents, distances), 1):
            print(f"[{i}] 相关系数(distance): {dist:.4f}")
            print(f"    内容: {doc[:200]}...")
        print("--------------------\n")

        # 检索结果拼接
        context = "\n".join(documents)
        # 问题+文档给AI
        answer = self.llm_client.rag_ask(query,context)
        return answer

    def chat(self):
        print("欢迎进入 AI-RAG 系统")

        while True:
            query = input("请输入问题：")
            if query.lower() in ["exit", "quit",'q']:
                print("感谢使用 AI-RAG 系统")
                break

            if not query:
                continue

            try:
                answer = self.query(query)
                print(f"AI 的回答是：{answer}")

            except Exception as e:
                print(f"错误：{e}")






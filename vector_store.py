# RAGPipeline
# 向量化存储,检索 top-k 相关文档
from chromadb import Settings

from config import COLLECTION_NAME, CHROMA_PATH,TOP_K
import chromadb

class VectorStore:
    def __init__(self,persist_path = CHROMA_PATH, space = "l2"):
        if persist_path:
            self.client = chromadb.PersistentClient(path = persist_path)
        else :
            self.client = chromadb.Client(Settings(allow_reset=True))

        self.collection = self.client.get_or_create_collection(
            name = COLLECTION_NAME,
            metadata = {"hnsw:space": space}
        )

    def add_documents(self, documents, embeddings, ids = None) :
        """批量添加文档及其对应的向量 (控制在 5 行内)"""

        # TODO: 若 ids 为 None，自动生成默认 ID 列表 (如 doc_0, doc_1...)
        if ids is None:
            ids = [f"id_{i}" for i in range(len(documents))]
        # TODO: 调用 self.collection.add() 存入数据并处理异常

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents
        )

    def search(self, query_vector, top_k=TOP_K):
        """在集合 collection 中找出和问题向量最相关的前 5 个文档"""
        results = self.collection.query(
            query_embeddings=query_vector,
            n_results=top_k
        )

        return results

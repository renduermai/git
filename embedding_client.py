# RAGPipeline
# 向量化（分块文档，问题）
import logging

from models import get_ali_embeddings

logger = logging.getLogger(__name__)
from config import BATCH_SIZE


class EmbeddingClient:
    def __init__(self, batch_size=BATCH_SIZE):
        self.batch_size = batch_size
        self.embedding_model = get_ali_embeddings()

    def embed_documents(self, texts):
        """批量向量化文档，自动切分批次调用 API"""
        """建一个空列表存向量化后的文档向量，叫all_vectors；
        用切片，从 0开始， 传入文档长度 len（）结束，batch_size是步长
        每一个批次的大小就是文档数量切片（document_loader已经切分了文档）
        用阿里的 embedding 函数里面的 embed_documents函数来向量化刚才的文档切片
        最后用 extend 添加到空列表 all_vectors
        """
        all_vectors = []

        for i in range(0,len(texts),self.batch_size):
            batch = texts[i:i+self.batch_size]
            vectors = self.embedding_model.embed_documents(batch)
            all_vectors.extend(vectors)

        return all_vectors


    def embed_query(self,text):
        vector = self.embedding_model.embed_query(text)
        return vector


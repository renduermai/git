# RAGPipeline
# 处理文档
import logging
logger = logging.getLogger(__name__)
from config import CHUNK_SIZE,CHUNK_OVERLAP,SEPARATORS
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentLoader:

    @staticmethod
    def load_file(file_path):
        """加载文件"""
        try:
            with open(file_path, "r") as f:
                contents = f.read()
                return contents

        except Exception as e:
            logger.error(f"Error loading file: {e}")

    @staticmethod
    def text_splitter(contents):
        """切分文档"""
        if not contents or not contents.strip():
            logger.error("输入文本为空")
            raise ValueError("输入文本为空")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=SEPARATORS
            )

        chunks = splitter.split_text(contents)
        return chunks





"""Rag Stat definiton for the langgraph"""
from typing import List
from pydantic import BaseModel
from langchain_core.documents import Document

class RAGState(BaseModel):
    """State Object for rag workflows"""
    question:str
    retrieved_docs:List[Document]=[]
    answer:str=""
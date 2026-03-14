from typing import List
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from typing import List,Union
from pathlib import Path
from langchain_community.document_loaders import (
    PyPDFDirectoryLoader,
    PyPDFLoader,
    WebBaseLoader,
    PyMuPDFLoader,
    TextLoader
)


class DocumentProcessor:
    """Handle Docuement loading and processing"""
    def __init__(self,chunk_size:int=500,chunk_overlap:int=50):
        """In Here we are initilizing the document processor 
        Args:
        chunk_size:Size fo text CHUnk
        chunk_overlap:Overlap between chunk
        """
        self.chunk_size=chunk_size
        self.chunk_overlap=chunk_overlap
        self.splitter=RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap

        )
    def load_form_url(self,url:str)->List[Document]:
        """Load document from url"""
        loader=WebBaseLoader(url)
        document=loader.load()
        return document
    def load_from_pdf(self,directory:Union[str,Path])->List[Document]:
        """Load the documents from all th  pdf inside the directory"""
        loader=PyPDFDirectoryLoader(str(directory))
        return loader.load()
    def load_from_text(self,file_path=Union[str,Path])->List[Document]:
        "Load the text in the form of text file for the tex that has been provided"
        loader=TextLoader(str(file_path),encoding="utf-8")
        return loader.load() 
    

    def load_documents(self,sources:List[str])->List[Document]:
        """
        Load documents from URLS PDF Directory,Or text files,
        args:
        Sources:List of URLS,pdf folder paths,or text files paths
        returns:
        list  of loaded documents
        """
        import os
        docs:List[Document]=[]
        for src in sources:
            if src.startswith("http"):
                docs.extend(self.load_form_url(src))
            elif src.endswith(".pdf"):
                if os.path.isdir(src):
                    docs.extend(self.load_from_pdf(src))
                else:
                    loader = PyPDFLoader(src)
                    docs.extend(loader.load())
            else:
                docs.extend(self.load_from_text(src))
        return docs
    def split_documents(self,documents:List[Document])->List[Document]:
        """
        Split documents into chunks
        args:
        documents:List of loaded documents
        returns:
        list  of split documents
        """
        return self.splitter.split_documents(documents)
    def process_url(self,url:List[str])->list[Document]:
        """
        Process URLS and return list of documents
        args:
        url:List of URLS
        returns:
        list  of documents
        """
        docs=self.load_documents(url)
        return self.split_documents(docs)
    def process_pdf(self,directory:Union[str,Path])->list[Document]:
        """
        Process PDFS and return list of documents
        args:
        directory:Path to PDF directory
        returns:
        list  of documents
        """
        docs=self.load_from_pdf(directory)
        return self.split_documents(docs)
    
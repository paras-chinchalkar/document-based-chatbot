"""Langraph nodes for RAG Workflow"""
from src.state.rag_state import RAGState


class Nodes:
    """Nodes for RAG Workflow"""
    def __init__(self,retriever,llm):
        """
        Initilize Nodes 
        Args:
        retriever:Docuement Retriever instance
        llm:Language model Instance
        """
        self.retriever=retriever
        self.llm=llm

    def retrieve_docs(self,state:RAGState)->RAGState:
        """
        Retrieve documents from the retriever
        Args:
        state:RAGState object
        Returns:
        RAGState object
        """
        docs=self.retriever.invoke(state.question)
        return RAGState(
            question=state.question,
            retrieved_docs=docs
        )

    def generate_answer(self,state:RAGState)->RAGState:
        """
        Generate answer from the retrieved documents
        Args:
        state:RAGState object
        Returns:
        RAGState object
        """
        context="\n\n".join([doc.page_content for doc in state.retrieved_docs])
        prompt=f"""
        Use the following context to answer the question
        Context: {context}
        Question: {state.question}
        Answer: 
        """
        response = self.llm.invoke(prompt)
        return RAGState(
            question=state.question,
            retrieved_docs=state.retrieved_docs,
            answer=response.content
        )
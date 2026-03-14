"Graph Builder for Langgraph workflow"
from langgraph.graph import StateGraph,START,END
from src.state.rag_state import RAGState
from src.nodes.nodes import Nodes


class GraphBuilder:
    """Builds and manages the langgraph workflows"""
    def __init__(self,retriever,llm):
        """
        Initilize Graph Builder 
        Args:
        retriever:Docuement Retriever instance
        llm:Language model Instance
        """
        self.nodes = Nodes(retriever, llm)
        self.graph = None

    def build(self):
        """
        Build the RAG workflow
        Returns:
        Graph object
        """
        builder=StateGraph(RAGState)
        builder.add_node("retriever",self.nodes.retrieve_docs)
        builder.add_node("responder",self.nodes.generate_answer)
        builder.set_entry_point("retriever")
        builder.add_edge("retriever","responder")
        builder.add_edge("responder",END)
        self.graph=builder.compile()
        return self.graph
    def run(self,question:str)->dict:
        """
        Run the RAG workflow
        Args:
        question:Question to be answered
        Returns:
        Dictionary containing the answer
        """
        if self.graph is not None:
            initial_state=RAGState(question=question)
            return self.graph.invoke(initial_state)
        else:
            raise ValueError("Graph not built")
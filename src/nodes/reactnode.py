"""Langraph nodes for RAG Workflows +React Agent inside generate_content"""
from typing import List,Optional
from src.state.rag_state import RAGState
from langchain_core.documents import Document
from langchain_core.tools import Tool
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent


from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools.wikipedia.tool import WikipediaQueryRun


class RAGNodes:
    def __init__(self,retriever,llm):
        self.retriever=retriever
        self.llm=llm
        self._agent=None

    def retrieve_docs(self,state:RAGState)->RAGState:
        """Classic retriever Node"""
        doc =self.retriever.invoke(state.question)
        return RAGState(
            question=state.question,
            retrieved_docs=docs
        )
    def _build_tools(self)->List[Tool]:
        """Build tools for the agent"""
        def retriever_tool_fn(query:str)->str:
            docs:List[Document]=self.retriever.invoke(query)
            if not docs:
                return "No Documents found"
            merged=[]
            for i,d in enumerate(docs[:8],start=1):
                meta=d.metadata if hasattr(d,"metadata") else {}
                title=meta.get("title") or meta.get("source") or f"doc_{i}"
                merged.append(f"[{i}] {title}\n")
                merged.append(d.page_content)
            return "\n\n".join(merged)
        retriever_tool=Tool(
            name="retriever",
            func=retriever_tool_fn,
            description="Use this tool to retrieve documents from the retriever"
        )
        wikipedia_tool=Tool(
            name="wikipedia",
            func=WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper()).invoke,
            description="Use this tool to get general knowledge from wikipedia"
        )
        return [retriever_tool,wikipedia_tool]

    def get_agent(self):
        if self._agent is None:
            tools = self._build_tools()
            self._agent = create_react_agent(self.llm, tools=tools)
        return self._agent

    def generate_answer(self, state: RAGState) -> RAGState:
        """Agentic generation step using React agent"""
        agent = self.get_agent()
        messages = [HumanMessage(content=state.question)]
        response = agent.invoke({"messages": messages})
        
        # Extract the last message content as the answer
        final_answer = response["messages"][-1].content
        
        return RAGState(
            question=state.question,
            retrieved_docs=state.retrieved_docs,
            answer=final_answer
        )
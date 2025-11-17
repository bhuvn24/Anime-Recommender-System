from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from src.prompt_template import get_anime_prompt


class AnimeRecommender:
    def __init__(self, retriever, api_key: str, model_name: str):
        self.llm = ChatGroq(api_key=api_key, model=model_name, temperature=0)
        self.prompt = get_anime_prompt()
        self.retriever = retriever
        self.qa_chain = self._create_chain()

    def _create_chain(self):
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        # Create chain using LCEL
        chain = (
            {"context": self.retriever | format_docs, "input": RunnablePassthrough()}
            | self.prompt
            | self.llm
            | StrOutputParser()
        )
        return chain

    def get_recommendation(self, query: str):
        # For LCEL chains, pass the query directly
        result = self.qa_chain.invoke(query)
        return result

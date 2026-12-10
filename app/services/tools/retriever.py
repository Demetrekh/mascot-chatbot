from dotenv import load_dotenv
load_dotenv()
import os
from langchain_core.tools import BaseTool, ArgsSchema
from qdrant_client import models as qmodels
from pydantic import Field
from google import genai
from google.genai import types


from app.dependencies import qdrant_client

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

ai = genai.Client(api_key="GEMINI_API_KEY")


class DataRetriever(BaseTool):
    name: str = "documents retriever"
    description: str = "Retrieve documents from the knowledge base"
    args_schema: ArgsSchema = ArgsSchema(name)
    top_k: int = 5
    embeddings_model: str = "gemini-embedding-2"

    def _run(
            self,
            query:str = Field(description="search query, which will be then transferred to vectors for vector search in database"),
            collection_name:str = Field(default="aimascot_gemini_embedding_2")
    ):
        """Run the tool with the given query."""
        raise NotImplementedError("You should not be doing this.")

    async def _arun(
            self,
            query: str = Field(
                description="search query, which will be then transferred to vectors for vector search in database"),
            collection_name: str = Field(default="aimascot_gemini_embedding_2", description="name of the collection which will be searched")
    ):
        """Run the tool with the given query."""
        gemini_res = await ai.aio.models.embed_content(model="gemini-embedding-2", contents=query,
                                      config=types.EmbedContentConfig(output_dimensionality=768))

        query_vec = gemini_res.embeddings[0].values

        search_result = await qdrant_client.query_points(
            collection_name="my_collection",
            query=query_vec,
            limit=self.top_k,
            with_payload=True,
        )

        return [{"title": p.payload.get("title"), "content": p.payload.get("content")} for p in search_result.points]



"""
rag_service.py - Interacts with Vertex AI RAG and Generative Models.
Uses:
- `vertexai.rag` for Corpus/File Management
- `google.genai` for Model Generation (as shown in new docs)
"""

import os
import time
import json
import tempfile
from typing import List, Optional, Tuple, Any, Dict

# google auth
from google.oauth2 import service_account

# --- Vertex AI SDK (for RAG Corpus Management) ---
try:
    import vertexai
    from vertexai import rag
except Exception as e:
    raise ImportError(f"Failed to import `vertexai` or `vertexai.rag`. Install `google-cloud-aiplatform`. Error: {e}")

# --- Google GenAI SDK (for Model Generation) ---
try:
    from google import genai
    from google.genai import types
    from google.genai.types import GenerateContentConfig, Retrieval, Tool, VertexRagStore
except Exception as e:
    raise ImportError(f"Failed to import `google.genai`. Install `google-genai`. Error: {e}")


# Global client for google.genai
# This will be initialized by init_vertex_and_genai()
GENAI_CLIENT: Optional[genai.Client] = None
PROJECT_ID: Optional[str] = None
LOCATION: Optional[str] = "us-east4" # Default location

def init_vertex_and_genai(creds_input: Optional[str] = None):
    """
    Initialize both vertexai (for RAG) and genai.Client (for generation).
    Uses ambient auth or provided credentials.
    """
    global GENAI_CLIENT, PROJECT_ID, LOCATION
    
    PROJECT_ID = os.environ.get("GCP_PROJECT")
    LOCATION = os.environ.get("GCP_LOCATION", "us-east4")
    staging_bucket = os.environ.get("STAGING_BUCKET")

    if not PROJECT_ID:
        raise ValueError("GCP_PROJECT environment variable not set.")

    creds = None
    if not creds_input:
        creds_input = os.environ.get("GCP_CREDENTIALS") or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")

    if creds_input:
        # If creds_input is a path to a file, use it directly.
        if os.path.isfile(creds_input):
            creds = service_account.Credentials.from_service_account_file(creds_input)
            creds_file_path = creds_input
        else:
            # creds_input may be the full JSON string. Parse it and write to a temp
            # file so other libraries that expect GOOGLE_APPLICATION_CREDENTIALS
            # to be a path will work correctly.
            try:
                info = json.loads(creds_input)
                tf = tempfile.NamedTemporaryFile(delete=False, suffix=".json")
                tf.write(json.dumps(info).encode("utf-8"))
                tf.flush()
                tf.close()
                creds_file_path = tf.name
                # Create credentials from the temp file and set the env var so
                # downstream libraries that rely on ADC will find it.
                creds = service_account.Credentials.from_service_account_file(creds_file_path)
                os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = creds_file_path
            except Exception:
                raise ValueError("Credentials input is not a file path or valid JSON string.")

    # 1. Initialize vertexai SDK (for RAG management)
    vertexai.init(project=PROJECT_ID, location=LOCATION, staging_bucket=staging_bucket, credentials=creds)
    
    # 2. Initialize genai.Client (for model generation)
    # We pass `vertexai=True` to bridge the SDKs
    GENAI_CLIENT = genai.Client(vertexai=True, project=PROJECT_ID, location=LOCATION)

    print(f"Initialized services for project={PROJECT_ID} in location={LOCATION}")


def create_or_get_corpus(display_name: str):
    """
    Create a new RAG corpus.
    NOTE: In production, you'd list and get first, but for this MVP
    we just create a new one with a unique name.
    """
    if not PROJECT_ID or not LOCATION:
        init_vertex_and_genai()
        
    embedding_model = "publishers/google/models/text-embedding-005"
    
    rag_corpus = rag.create_corpus(
        display_name=display_name,
        backend_config=rag.RagVectorDbConfig(
            rag_embedding_model_config=rag.RagEmbeddingModelConfig(
                vertex_prediction_endpoint=rag.VertexPredictionEndpoint(
                    publisher_model=embedding_model
                )
            )
        ),
    )
    return rag_corpus


def import_files_to_corpus(rag_corpus, gs_paths: List[str], chunk_size: int = 512, chunk_overlap: int = 100) -> str:
    """
    Import files into the given rag_corpus (list of gs:// paths).
    This triggers an asynchronous import on Vertex side.
    """
    response = rag.import_files(
        corpus_name=rag_corpus.name,
        paths=gs_paths,
        transformation_config=rag.TransformationConfig(
            chunking_config=rag.ChunkingConfig(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        ),
        max_embedding_requests_per_min=1000,
    )
    print(f"Import triggered: {response}")
    return rag_corpus.name


def check_rag_retrieval(rag_corpus_name: str, query_text: str = "test", top_k: int = 1) -> bool:
    """
    Runs a simple retrieval query. Returns True if it gets *any* results, False otherwise.
    This is our "status check."
    """
    print(f"Checking RAG retrieval for corpus={rag_corpus_name} with query='{query_text}'")
    response = rag.retrieval_query(
        rag_resources=[
            rag.RagResource(
                rag_corpus=rag_corpus_name,
            )
        ],
        rag_retrieval_config=rag.RagRetrievalConfig(top_k=top_k),
        text=query_text,
    )
    
    # Check if the response is not None and has contexts
    print(response, response.contexts, getattr(response.contexts, 'contexts', None))
    if response and response.contexts and response.contexts.contexts:
        return True
    return False


def generate_with_rag_tool(corpus_name: str, prompt: str, model_id: str = "gemini-2.0-flash-001") -> str:
    """
    Generates content using the google.genai client with a RAG tool.
    (As per the new Google Docs)
    """
    if not GENAI_CLIENT:
        raise Exception("GENAI_CLIENT not initialized. Call init_vertex_and_genai() first.")

    # 1. Create the RAG Retrieval Tool
    rag_retrieval_tool = Tool(
        retrieval=Retrieval(
            vertex_rag_store=VertexRagStore(
                rag_corpora=[corpus_name],
                similarity_top_k=5, # Find top 5 relevant chunks
            )
        )
    )

    # 2. Generate content
    response = GENAI_CLIENT.models.generate_content(
        model=model_id,
        contents=prompt,
        config=GenerateContentConfig(tools=[rag_retrieval_tool]),
    )
    
    try:
        return response.text
    except Exception:
        return f"Error parsing response: {str(response)}"


def generate_direct_with_model(prompt: str, model_id: str = "gemini-2.0-flash-001") -> str:
    """
    Generates content using the google.genai client *without* RAG.
    (As per the new Google Docs)
    """
    if not GENAI_CLIENT:
        raise Exception("GENAI_CLIENT not initialized. Call init_vertex_and_genai() first.")

    grounding_tool = types.Tool(
    google_search=types.GoogleSearch()
    )

    config = types.GenerateContentConfig(
        tools=[grounding_tool]
    )
    
    response = GENAI_CLIENT.models.generate_content(
        model=model_id,
        contents=prompt,
        config=config
    )   
    
    try:
        return response.text
    except Exception:
        return f"Error parsing response: {str(response)}"

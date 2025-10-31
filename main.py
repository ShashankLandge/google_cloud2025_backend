# """
# main.py - corrected FastAPI app for Vertex AI RAG MVP

# Endpoints:
# - POST /upload_pdf    : upload PDF -> extract text -> upload to GCS -> returns doc_id & gs_path
# - POST /summarize     : try RAG-grounded summary (poll retrieval); fallback to direct generation
# - POST /risks         : deterministic server-side risk extraction + LLM elaboration (fallback deterministic)
# - POST /chat          : RAG chat (try retrieval-grounded; fallback to direct generation)
# - GET  /debug_rag/{doc_id} : debug helper to inspect retrieval raw output
# """
# import os
# import uuid
# import tempfile
# import time
# import json
# from typing import List, Optional, Dict, Any

# from fastapi import FastAPI, UploadFile, File, HTTPException
# from pydantic import BaseModel
# from dotenv import load_dotenv

# load_dotenv()

# # Project helpers (ensure these modules exist in your project)
# from gcs_utils import upload_file_to_gcs
# from pdf_utils import extract_text_from_pdf
# from rag_service import (
#     init_vertex,
#     create_or_get_corpus,
#     import_files_to_corpus,
#     generate_summary_with_tool_and_check,
#     generate_direct_with_model,
#     check_rag_retrieval,
# )
# from prompts import SUMMARIZE_PROMPT, RISKS_PROMPT, CHAT_SYSTEM_PROMPT
# from fastapi.middleware.cors import CORSMiddleware


# class StatusResponse(BaseModel):
#     doc_id: str
#     status: str  # INDEXING | READY | FAILED
#     error: Optional[str] = None

# app = FastAPI(title="Legal RAG FastAPI (Vertex AI) - Corrected")

# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],  # add your frontend URLs
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# # In-memory store (for MVP). Persist in DB for production.
# DOC_STORE: Dict[str, Dict[str, Any]] = {}
# CHAT_SESSIONS: Dict[str, List[Dict[str, str]]] = {}

# # Credential handling: prefer full JSON in GCP_CREDENTIALS, else fall back to GOOGLE_APPLICATION_CREDENTIALS path
# _creds_env = os.environ.get("GCP_CREDENTIALS") or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")

# # Initialize Vertex (best-effort). We intentionally do not crash app if init fails.
# try:
#     init_vertex(_creds_env)
#     print("Vertex initialized (or attempted).")
# except Exception as e:
#     print("Vertex init failed or skipped:", e)


# class UploadResponse(BaseModel):
#     doc_id: str
#     gs_path: str
#     message: str
#     corpus_name: Optional[str] = None


# @app.post("/upload_pdf", response_model=UploadResponse)
# async def upload_pdf(file: UploadFile = File(...)):
#     # Validate PDF
#     if not file.filename.lower().endswith(".pdf"):
#         raise HTTPException(status_code=400, detail="Only PDF files are supported.")

#     # Save uploaded file temporarily
#     tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
#     contents = await file.read()
#     tmp.write(contents)
#     tmp.flush()
#     tmp.close()

#     # Extract text (page-level offsets included)
#     try:
#         text_info = extract_text_from_pdf(tmp.name)
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Failed to extract text from PDF: {e}")

#     # Upload to GCS
#     bucket_url = os.environ.get("STAGING_BUCKET")
#     if not bucket_url:
#         raise HTTPException(status_code=500, detail="STAGING_BUCKET not configured (set env var).")

#     bucket_name = bucket_url.replace("gs://", "").strip("/")
#     dest_name = f"uploads/{uuid.uuid4()}_{file.filename}"

#     # Support either full JSON credentials in GCP_CREDENTIALS or path in GOOGLE_APPLICATION_CREDENTIALS
#     creds_input = os.environ.get("GCP_CREDENTIALS") or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
#     # If creds_input looks like a path, ensure file exists for clearer error messages
#     if creds_input and os.path.isfile(creds_input) is False:
#         # If it isn't a file, we'll assume it's likely the full JSON content; don't error here.
#         # (The helper functions will attempt to parse it as JSON and will raise a helpful error if invalid.)
#         pass

#     try:
#         gs_path = upload_file_to_gcs(tmp.name, bucket_name, dest_name, creds_path=creds_input)
#     except FileNotFoundError as fnf:
#         raise HTTPException(status_code=500, detail=str(fnf))
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Failed to upload PDF to GCS: {e}")

#     # Create a corpus immediately (best-effort); we store corpus_name so later calls reuse it.
#     corpus_name = None
#     try:
#         display = f"legal_doc_{uuid.uuid4().hex[:8]}"
#         rag_corpus = create_or_get_corpus(display)
#         corpus_name = rag_corpus.name
#     except Exception as e:
#         # Non-fatal: keep going. Import will be attempted in /summarize.
#         print("Warning: create_or_get_corpus failed at upload:", e)
#         corpus_name = None

#     doc_id = str(uuid.uuid4())
#     DOC_STORE[doc_id] = {
#         "gs_path": gs_path,
#         "filename": file.filename,
#         "text_info": text_info,
#         "corpus_name": corpus_name,
#         "uploaded_at": time.time(),
#     }

#     return UploadResponse(doc_id=doc_id, gs_path=gs_path, message="Uploaded and extracted text.", corpus_name=corpus_name)


# class SummarizeRequest(BaseModel):
#     doc_id: str
#     display_name: Optional[str] = "legal_doc_corpus"


# @app.post("/summarize")
# def summarize(req: SummarizeRequest):
#     if req.doc_id not in DOC_STORE:
#         raise HTTPException(status_code=404, detail="doc_id not found.")
#     doc = DOC_STORE[req.doc_id]
#     gs_path = doc["gs_path"]

#     # Ensure corpus exists (reuse previously created one if available)
#     corpus_name = doc.get("corpus_name")
#     rag_corpus = None
#     if not corpus_name:
#         try:
#             rag_corpus = create_or_get_corpus(req.display_name + "_" + req.doc_id[:8])
#             corpus_name = rag_corpus.name
#             doc["corpus_name"] = corpus_name
#         except Exception as e:
#             print("Warning: could not create corpus:", e)
#             corpus_name = None

#     # Import file into corpus (best-effort). This triggers an async import on Vertex side.
#     if corpus_name and rag_corpus is None:
#         # If we only had name but not object, recreate rag_corpus object using create_or_get_corpus
#         try:
#             rag_corpus = create_or_get_corpus(req.display_name + "_" + req.doc_id[:8])
#         except Exception:
#             rag_corpus = None

#     if rag_corpus:
#         try:
#             import_files_to_corpus(rag_corpus, [gs_path])
#         except Exception as e:
#             print("Warning: import_files_to_corpus threw:", e)

#     # Try to generate RAG-grounded summary by polling retrieval/generation helper.
#     # generate_summary_with_tool_and_check returns (summary_text_or_None, debug_dict)
#     max_tries = 8
#     wait_seconds = 15
#     last_debug = None
#     for attempt in range(max_tries):
#         if corpus_name:
#             try:
#                 summary, debug = generate_summary_with_tool_and_check(corpus_name, SUMMARIZE_PROMPT + "\n\nSummarize the document and cite passages as [start:end].")
#             except Exception as e:
#                 summary = None
#                 debug = {"error": str(e)}
#         else:
#             summary = None
#             debug = {"error": "no corpus available"}

#         last_debug = debug
#         if summary:
#             return {"doc_id": req.doc_id, "summary": summary, "rag_corpus": corpus_name, "debug": debug, "fallback": False}
#         # not ready -> wait and retry
#         time.sleep(wait_seconds)

#     # After polling, no retrieval results: fallback to direct generation using extracted text
#     doc_text = doc["text_info"].get("full_text", "")
#     if not doc_text:
#         raise HTTPException(status_code=500, detail={"message": "No extracted text available and RAG retrieval returned no data.", "debug": last_debug})

#     max_chars = 15000
#     doc_excerpt = doc_text[:max_chars]
#     fallback_prompt = (
#         "Document:\n" + doc_excerpt + "\n\n"
#         + SUMMARIZE_PROMPT + "\n\n"
#         + "Using the document above, produce a concise summary (3-6 sentences), a bullet list "
#         + "of the most important obligations/clauses, and a one-paragraph plain-language explanation."
#     )
#     try:
#         fallback_summary = generate_direct_with_model(fallback_prompt)
#         return {"doc_id": req.doc_id, "summary": fallback_summary, "rag_corpus": corpus_name, "debug": last_debug, "fallback": True}
#     except Exception as e:
#         raise HTTPException(status_code=500, detail={"message": "RAG retrieval empty and fallback generation failed.", "debug": last_debug, "fallback_error": str(e)})


# class RisksRequest(BaseModel):
#     doc_id: str


# @app.post("/risks")
# def risks(req: RisksRequest):
#     if req.doc_id not in DOC_STORE:
#         raise HTTPException(status_code=404, detail="doc_id not found.")
#     text = DOC_STORE[req.doc_id]["text_info"]["full_text"]

#     # Deterministic rule-based risk extraction (regex-based)
#     import re
#     patterns = [
#         ("indemnif", "Indemnity / broad indemnify clause", 30),
#         ("penalt", "Penalties / liquidated damages", 25),
#         ("governing law", "Unfavorable governing law / jurisdiction", 20),
#         ("termination", "One-sided termination rights", 20),
#         ("warrant", "Broad or missing warranties", 15),
#         ("liabilit", "Limitation of liability / unlimited liability", 25),
#         ("confident", "Weak data protection / confidentiality", 20),
#         ("assign", "Assignment restrictions or transfers", 10),
#         ("notice", "Notice periods that are too short", 8),
#         ("automatic", "Automatic renewals", 12),
#     ]
#     found = []
#     for idx, (pat, label, weight) in enumerate(patterns):
#         for m in re.finditer(pat, text, flags=re.I):
#             start = m.start()
#             end = m.end()
#             snippet = text[max(0, start - 80): min(len(text), end + 80)]
#             found.append({
#                 "id": f"risk-{idx}-{start}",
#                 "label": label,
#                 "start": start,
#                 "end": end,
#                 "snippet": snippet,
#                 "score": weight
#             })

#     # Merge nearby hits and aggregate scores
#     found_sorted = sorted(found, key=lambda x: x["start"])
#     merged = []
#     for item in found_sorted:
#         if not merged:
#             merged.append(item.copy()); continue
#         last = merged[-1]
#         if item["start"] - last["end"] <= 200:
#             last["end"] = max(last["end"], item["end"])
#             last["snippet"] = text[max(0, last["start"] - 80): min(len(text), last["end"] + 80)]
#             last["score"] = min(100, last.get("score", 0) + item["score"])
#             last["label"] = last["label"] + " ; " + item["label"]
#         else:
#             merged.append(item.copy())

#     for r in merged:
#         sc = r["score"]
#         r["severity_score"] = sc
#         r["severity_level"] = "High" if sc >= 70 else ("Medium" if sc >= 40 else "Low")

#     server_provided = [
#         {
#             "id": r["id"],
#             "severity_level": r["severity_level"],
#             "severity_score": r["severity_score"],
#             "snippet": r["snippet"],
#             "label": r["label"],
#         }
#         for r in merged
#     ]

#     # Ask LLM to elaborate (deterministic prompt). Prefer direct generation using server_provided JSON.
#     prompt = RISKS_PROMPT + "\n\nServerRisks: " + json.dumps(server_provided, ensure_ascii=False)
#     try:
#         # Try direct generation (deterministic)
#         generated = generate_direct_with_model(prompt)
#         try:
#             parsed = json.loads(generated)
#             return {"doc_id": req.doc_id, "risks": parsed}
#         except Exception:
#             # LLM output not parseable -> return raw with server_provided
#             return {"doc_id": req.doc_id, "raw_llm_output": generated, "server_risks": server_provided}
#     except Exception as e:
#         # Fallback deterministic structured advice
#         fallback = []
#         for s in server_provided:
#             fallback.append({
#                 "id": s["id"],
#                 "severity_level": s["severity_level"],
#                 "severity_score": s["severity_score"],
#                 "short_risk": s.get("label", "Risk"),
#                 "explanation": "Detected snippet with keywords; review the clause near the provided snippet.",
#                 "recommendations": ["Narrow the clause", "Add caps/time limits", "Add explicit data-protection language"]
#             })
#         return {"doc_id": req.doc_id, "risks": fallback, "note": f"LLM attempt failed: {e}"}


# class ChatRequest(BaseModel):
#     doc_id: str
#     messages: List[Dict[str, str]]  # [{"role":"user","content":"..."}]
#     session_id: Optional[str] = None


# @app.post("/chat")
# def chat(req: ChatRequest):
#     if req.doc_id not in DOC_STORE:
#         raise HTTPException(status_code=404, detail="doc_id not found.")

#     doc = DOC_STORE[req.doc_id]
#     corpus_name = doc.get("corpus_name")

#     # Ensure corpus exists and import file (best-effort)
#     if not corpus_name:
#         try:
#             rag_corpus = create_or_get_corpus("chat_" + req.doc_id[:8])
#             corpus_name = rag_corpus.name
#             doc["corpus_name"] = corpus_name
#         except Exception as e:
#             print("Warning: could not create corpus for chat:", e)
#             corpus_name = None

#     if corpus_name:
#         try:
#             import_files_to_corpus(create_or_get_corpus("chat_" + req.doc_id[:8]), [doc["gs_path"]])
#         except Exception:
#             pass

#     # Use last user message as the query
#     last_user = req.messages[-1]["content"]
#     system_prompt = CHAT_SYSTEM_PROMPT
#     prompt = system_prompt + "\n\nConversation: " + last_user

#     # Try retrieval-grounded chat first
#     if corpus_name:
#         try:
#             summary, debug = generate_summary_with_tool_and_check(corpus_name, prompt)
#             if summary:
#                 return {"doc_id": req.doc_id, "response": summary, "debug": debug, "fallback": False}
#         except Exception as e:
#             print("Chat retrieval/generation error:", e)

#     # Fallback to direct generation using a doc excerpt
#     doc_text = DOC_STORE[req.doc_id]["text_info"].get("full_text", "")
#     doc_excerpt = doc_text[:8000]
#     fallback_prompt = "Document:\n" + doc_excerpt + "\n\n" + system_prompt + "\n\nConversation: " + last_user
#     try:
#         response = generate_direct_with_model(fallback_prompt)
#         return {"doc_id": req.doc_id, "response": response, "fallback": True}
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Chat fallback generation failed: {e}")


# @app.get("/debug_rag/{doc_id}")
# def debug_rag(doc_id: str):
#     """
#     Debug helper. Returns the raw retrieval response for the corpus associated with doc_id.
#     Useful to inspect whether the corpus was indexed and what retrieval returns.
#     """
#     if doc_id not in DOC_STORE:
#         raise HTTPException(status_code=404, detail="doc_id not found.")
#     corpus_name = DOC_STORE[doc_id].get("corpus_name")
#     if not corpus_name:
#         return {"doc_id": doc_id, "error": "No corpus_name recorded for this document."}
#     retrieval = check_rag_retrieval(corpus_name, query_text="debug retrieval", top_k=5)
#     return {"doc_id": doc_id, "rag_corpus": corpus_name, "retrieval_raw": str(retrieval)}


# @app.get("/status/{doc_id}", response_model=StatusResponse)
# def get_status(doc_id: str):
#     """
#     Returns a simple status for the uploaded document.
#     - INDEXING: corpus not yet producing retrieval results
#     - READY: retrieval returns results
#     - FAILED: retrieval helper raised an error
#     """
#     if doc_id not in DOC_STORE:
#         raise HTTPException(status_code=404, detail="doc_id not found.")

#     doc = DOC_STORE[doc_id]
#     corpus_name = doc.get("corpus_name")

#     # If we don't yet have a corpus name recorded, indexing hasn't been started/completed
#     if not corpus_name:
#         return StatusResponse(doc_id=doc_id, status="INDEXING")

#     try:
#         # Try a lightweight retrieval check. If retrieval returns any items, consider READY.
#         retrieval = check_rag_retrieval(corpus_name, query_text="status check", top_k=1)

#         ready = False
#         if retrieval:
#             # retrieval can be list-like or dict-like depending on implementation
#             if isinstance(retrieval, list) and len(retrieval) > 0:
#                 ready = True
#             elif isinstance(retrieval, dict):
#                 # check common keys
#                 for key in ("documents", "results", "items"):
#                     if key in retrieval and retrieval[key]:
#                         ready = True
#                         break

#         return StatusResponse(doc_id=doc_id, status=("READY" if ready else "INDEXING"))
#     except Exception as e:
#         # If the retrieval helper errors, surface that as FAILED with the error message
#         return StatusResponse(doc_id=doc_id, status="FAILED", error=str(e))


# ````````````````````````````````````````````````````````````````````````````````````````````````````````````````




"""
main.py - Refactored FastAPI app for Asynchronous Vertex AI RAG

Endpoints:
- POST /upload_pdf        : (FAST) Uploads PDF, triggers background jobs for RAG indexing and Fast Analysis.
- GET  /status/{doc_id}   : (FAST) Pollable endpoint. Returns status of "analysis" (Summary/Risks) and "rag" (Chat).
- GET  /summary/{doc_id}  : (FAST) Gets the cached summary after "analysis" is "READY".
- GET  /risks/{doc_id}    : (FAST) Gets the cached risks after "analysis" is "READY".
- POST /chat              : (FAST) Seamlessly switches between RAG (if "READY") and Direct LLM (if "BUILDING").
"""

import os
import uuid
import tempfile
import time
import json
import re
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

# Project helpers (ensure these modules exist)
from gcs_utils import upload_file_to_gcs
from pdf_utils import extract_text_from_pdf
from rag_service import (
    init_vertex_and_genai,
    create_or_get_corpus,
    import_files_to_corpus,
    check_rag_retrieval,
    generate_with_rag_tool,
    generate_direct_with_model,
)
from prompts import SUMMARIZE_PROMPT, RISKS_PROMPT, CHAT_SYSTEM_PROMPT
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Legal RAG FastAPI (Asynchronous)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Add your frontend URLs
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory store (for MVP).
# This is our "database" for this session.
DOC_STORE: Dict[str, Dict[str, Any]] = {}
# CHAT_SESSIONS: Dict[str, List[Dict[str, str]]] = {} # Can be added back if history is needed

# Initialize Vertex and the GenAI Client
try:
    init_vertex_and_genai()
    print("Vertex AI and GenAI Client initialized.")
except Exception as e:
    print(f"CRITICAL: Failed to initialize Vertex AI. API may not function. Error: {e}")


# --- Background Task Functions ---

def run_rag_import(doc_id: str, gs_path: str, corpus_name: str):
    """
    Background Task 1: Fire-and-forget RAG import.
    This tells Vertex to start indexing the document.
    """
    print(f"[BackgroundTask] doc_id={doc_id}: Starting RAG import for {gs_path} into {corpus_name}")
    try:
        # We need to re-create the corpus object from its name to import
        corpus = create_or_get_corpus(corpus_name.split("/")[-1]) 
        import_files_to_corpus(corpus, [gs_path])
        print(f"[BackgroundTask] doc_id={doc_id}: RAG import triggered.")
    except Exception as e:
        print(f"[BackgroundTask] doc_id={doc_id}: RAG import FAILED. Error: {e}")
        # In-memory update to reflect failure
        if doc_id in DOC_STORE:
            DOC_STORE[doc_id]["rag_status"] = "FAILED"
            DOC_STORE[doc_id]["rag_error"] = str(e)

def run_fast_analysis(doc_id: str, full_text: str):
    """
    Background Task 2: Generate Summary & Risks using Direct LLM.
    This provides the "fast path" results while RAG builds.
    """
    print(f"[BackgroundTask] doc_id={doc_id}: Starting fast analysis (Summary + Risks)...")
    
    # 1. Generate Summary (Direct LLM)
    summary_result = "Summary generation failed."
    try:
        # Use an excerpt for speed and to avoid context limits
        doc_excerpt = full_text[:20000] # ~5k tokens
        summary_prompt = (
            "Document:\n" + doc_excerpt + "\n\n"
            + SUMMARIZE_PROMPT
            + "\n\nProvide a concise summary (3-6 sentences), a bullet list "
            + "of the most important obligations/clauses, and a one-paragraph plain-language explanation."
        )
        summary_result = generate_direct_with_model(summary_prompt)
        print(f"[BackgroundTask] doc_id={doc_id}: Summary generated.")
    except Exception as e:
        print(f"[BackgroundTask] doc_id={doc_id}: Summary generation FAILED. Error: {e}")
        summary_result = f"Summary generation failed: {e}"

    # 2. Generate Risks (Deterministic + Direct LLM)
    risks_result = {"error": "Risk generation failed."}
    try:
        server_provided = _run_deterministic_risk_scan(full_text)
        risk_prompt = RISKS_PROMPT + "\n\nServerRisks: " + json.dumps(server_provided, ensure_ascii=False)
        
        generated_risks_raw = generate_direct_with_model(risk_prompt)
        try:
            # LLM output is valid JSON
            risks_result = json.loads(generated_risks_raw)
        except json.JSONDecodeError:
            # LLM output was not JSON, return the raw text
            risks_result = {"raw_llm_output": generated_risks_raw, "server_risks": server_provided}
        
        print(f"[BackgroundTask] doc_id={doc_id}: Risks generated.")
    except Exception as e:
        print(f"[BackgroundTask] doc_id={doc_id}: Risk generation FAILED. Error: {e}")
        risks_result = {"error": f"Risk generation failed: {e}", "server_risks": _run_deterministic_risk_scan(full_text)}

    # 3. Update the DOC_STORE with results and mark as "READY"
    if doc_id in DOC_STORE:
        DOC_STORE[doc_id]["cached_summary"] = summary_result
        DOC_STORE[doc_id]["cached_risks"] = risks_result
        DOC_STORE[doc_id]["analysis_status"] = "READY"
        print(f"[BackgroundTask] doc_id={doc_id}: Fast analysis complete. DOC_STORE updated.")


# --- API Models ---

class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    message: str
    analysis_status: str
    rag_status: str

class StatusResponse(BaseModel):
    doc_id: str
    analysis_status: str  # PENDING | PROCESSING | READY | FAILED
    rag_status: str       # PENDING | BUILDING | READY | FAILED
    rag_error: Optional[str] = None

class SummaryResponse(BaseModel):
    doc_id: str
    summary: str

class RisksResponse(BaseModel):
    doc_id: str
    risks: Dict[str, Any]

class ChatRequest(BaseModel):
    doc_id: str
    message: str
    # session_id: Optional[str] = None # Add back if history is needed

class ChatResponse(BaseModel):
    doc_id: str
    response: str
    is_rag_grounded: bool


# --- API Endpoints ---

@app.post("/upload_pdf", response_model=UploadResponse)
async def upload_pdf(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """
    1. Uploads PDF to GCS.
    2. Extracts text.
    3. Triggers two background tasks:
       - RAG indexing (slow)
       - Fast Analysis (summary/risks)
    4. Returns 202 Accepted immediately.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # 1. Save temp file and extract text
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            contents = await file.read()
            tmp.write(contents)
            tmp.flush()
            tmp_path = tmp.name

        # Extract text from the temp file. Do NOT remove the temp file yet —
        # we need it again when uploading to GCS. If extraction fails we will
        # clean up the temp file in the except block below.
        text_info = extract_text_from_pdf(tmp_path)
    except Exception as e:
        # Ensure we clean up the temporary file on extraction failure.
        if 'tmp_path' in locals() and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
        raise HTTPException(status_code=500, detail=f"Failed to extract text from PDF: {e}")

    # 2. Upload to GCS
    bucket_url = os.environ.get("STAGING_BUCKET")
    if not bucket_url:
        raise HTTPException(status_code=500, detail="STAGING_BUCKET env var not configured.")
    
    bucket_name = bucket_url.replace("gs://", "").strip("/")
    dest_name = f"uploads/{uuid.uuid4()}_{file.filename}"
    
    try:
        gs_path = upload_file_to_gcs(tmp_path, bucket_name, dest_name)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to upload PDF to GCS: {e}")
    finally:
        if 'tmp_path' in locals() and os.path.exists(tmp_path):
            os.unlink(tmp_path) # Clean up again just in case

    # 3. Create RAG Corpus
    try:
        display_name = f"legal_doc_{uuid.uuid4().hex[:8]}"
        rag_corpus = create_or_get_corpus(display_name)
        corpus_name = rag_corpus.name
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to create RAG corpus: {e}")

    # 4. Create initial DOC_STORE entry
    doc_id = str(uuid.uuid4())
    DOC_STORE[doc_id] = {
        "gs_path": gs_path,
        "filename": file.filename,
        "text_info": text_info,
        "corpus_name": corpus_name,
        "analysis_status": "PROCESSING", # Background job will change this
        "rag_status": "BUILDING",      # Status check will change this
        "cached_summary": None,
        "cached_risks": None,
        "rag_error": None,
        "uploaded_at": time.time(),
    }

    # 5. Schedule background tasks
    background_tasks.add_task(run_rag_import, doc_id, gs_path, corpus_name)
    background_tasks.add_task(run_fast_analysis, doc_id, text_info["full_text"])

    # 6. Return immediately
    return UploadResponse(
        doc_id=doc_id,
        filename=file.filename,
        message="Document uploaded. Analysis and RAG indexing started in background.",
        analysis_status="PROCESSING",
        rag_status="BUILDING",
    )


@app.get("/status/{doc_id}", response_model=StatusResponse)
def get_status(doc_id: str):
    """
    Pollable endpoint. Checks and returns the status of:
    1. Fast Analysis (Summary/Risks) - by checking the cache.
    2. RAG Indexing - by performing a live retrieval check.
    """
    if doc_id not in DOC_STORE:
        raise HTTPException(status_code=404, detail="doc_id not found.")
    
    doc = DOC_STORE[doc_id]
    
    # 1. Check Analysis Status (easy, just read from our "DB")
    analysis_status = doc["analysis_status"]

    # 2. Check RAG Status (requires a live check, unless already READY or FAILED)
    rag_status = doc["rag_status"]
    rag_error = doc.get("rag_error")

    if rag_status == "BUILDING":
        try:
            # This is our live test. If it returns anything, it's ready.
            retrieval_ok = check_rag_retrieval(doc["corpus_name"], query_text="status check")
            if retrieval_ok:
                rag_status = "READY"
                DOC_STORE[doc_id]["rag_status"] = "READY" # Persist the "READY" state
        except Exception as e:
            rag_status = "FAILED"
            rag_error = str(e)
            DOC_STORE[doc_id]["rag_status"] = "FAILED"
            DOC_STORE[doc_id]["rag_error"] = rag_error

    return StatusResponse(
        doc_id=doc_id,
        analysis_status=analysis_status,
        rag_status=rag_status,
        rag_error=rag_error,
    )


@app.get("/summary/{doc_id}", response_model=SummaryResponse)
def get_summary(doc_id: str):
    """
    Returns the cached summary. Fails if analysis is not "READY".
    """
    if doc_id not in DOC_STORE:
        raise HTTPException(status_code=404, detail="doc_id not found.")
    
    doc = DOC_STORE[doc_id]
    
    if doc["analysis_status"] != "READY":
        raise HTTPException(status_code=425, detail="Analysis is still processing. Check /status endpoint.")
    
    return SummaryResponse(
        doc_id=doc_id,
        summary=doc["cached_summary"]
    )


@app.get("/risks/{doc_id}", response_model=RisksResponse)
def get_risks(doc_id: str):
    """
    Returns the cached risks. Fails if analysis is not "READY".
    """
    if doc_id not in DOC_STORE:
        raise HTTPException(status_code=404, detail="doc_id not found.")
    
    doc = DOC_STORE[doc_id]
    
    if doc["analysis_status"] != "READY":
        raise HTTPException(status_code=425, detail="Analysis is still processing. Check /status endpoint.")

    return RisksResponse(
        doc_id=doc_id,
        risks=doc["cached_risks"]
    )


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """
    Handles a chat message.
    - Tries to use RAG first (if status is READY).
    - If RAG is not READY, *immediately* falls back to Direct LLM with full text.
    """
    if req.doc_id not in DOC_STORE:
        raise HTTPException(status_code=404, detail="doc_id not found.")
    
    doc = DOC_STORE[req.doc_id]
    corpus_name = doc["corpus_name"]
    prompt = req.message # For simplicity; add history as needed
    
    # --- Seamless Switch Logic ---
    use_rag = False
    if doc["rag_status"] == "READY":
        use_rag = True
    elif doc["rag_status"] == "BUILDING":
        # Double-check if it just became ready
        try:
            if check_rag_retrieval(corpus_name, query_text="chat check"):
                use_rag = True
                DOC_STORE[req.doc_id]["rag_status"] = "READY" # Update cache
            else:
                use_rag = False
        except Exception:
            use_rag = False
    
    # 1. Preferred Path: RAG
    if use_rag:
        try:
            rag_prompt = f"{CHAT_SYSTEM_PROMPT}\n\nQuestion: {prompt}"
            response_text = generate_with_rag_tool(corpus_name, rag_prompt)
            return ChatResponse(
                doc_id=req.doc_id,
                response=response_text,
                is_rag_grounded=True
            )
        except Exception as e:
            print(f"Chat: RAG path failed (doc_id={req.doc_id}). Error: {e}. Falling back to Direct LLM.")
            # Fall through to the Direct LLM fallback
            
    # 2. Fallback Path: Direct LLM
    try:
        full_text = doc["text_info"]["full_text"]
        # Use a large excerpt
        doc_excerpt = full_text[:80000] # ~20k tokens, adjust as needed
        
        fallback_prompt = (
            f"Document Context:\n{doc_excerpt}\n\n"
            f"{CHAT_SYSTEM_PROMPT}\n\n"
            f"Using *only* the document context above, answer the following question:\n"
            f"Question: {prompt}"
        )
        response_text = generate_direct_with_model(fallback_prompt)
        return ChatResponse(
            doc_id=req.doc_id,
            response=response_text,
            is_rag_grounded=False
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat fallback generation failed: {e}")


# --- Internal Helper Functions ---

def _run_deterministic_risk_scan(text: str) -> List[Dict[str, Any]]:
    """Internal helper to run the regex-based risk scan."""
    patterns = [
        ("indemnif", "Indemnity / broad indemnify clause", 30),
        ("penalt", "Penalties / liquidated damages", 25),
        ("governing law", "Unfavorable governing law / jurisdiction", 20),
        ("termination", "One-sided termination rights", 20),
        ("warrant", "Broad or missing warranties", 15),
        ("liabilit", "Limitation of liability / unlimited liability", 25),
        ("confident", "Weak data protection / confidentiality", 20),
        ("assign", "Assignment restrictions or transfers", 10),
        ("notice", "Notice periods that are too short", 8),
        ("automatic", "Automatic renewals", 12),
    ]
    found = []
    for idx, (pat, label, weight) in enumerate(patterns):
        for m in re.finditer(pat, text, flags=re.I):
            start = m.start()
            snippet = text[max(0, start - 80) : min(len(text), m.end() + 80)]
            found.append({
                "id": f"risk-{idx}-{start}",
                "label": label,
                "snippet": snippet,
                "score": weight
            })
    
    # Simple de-duplication/merging logic can be added here if needed
    
    return [
        {
            "id": r["id"],
            "severity_level": "High" if r["score"] >= 25 else ("Medium" if r["score"] >= 15 else "Low"),
            "severity_score": r["score"],
            "snippet": r["snippet"],
            "label": r["label"],
        }
        for r in found
    ]
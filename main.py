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
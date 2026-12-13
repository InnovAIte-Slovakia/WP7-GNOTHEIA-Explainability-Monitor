#!/usr/bin/env python3
# ==============================================================================
# SHAP MATRIX ANALYSIS — CONFIDENCE-BASED RULE EVALUATION
# ==============================================================================
#
# WHAT THIS SCRIPT DOES:
# 1. Loads a polycontext JSON with contextDocuments and rules with statuses
# 2. For each rule (1 by 1):
#    - Takes the rule with its status (PASSED/FAILED/UNRESOLVABLE)
#    - Generates all possible coalitions of documents (2^N combinations)
#    - For each coalition, asks LLM: "How confident are you about this rule status 
#      given these documents?" (0-1 scale)
# 3. Uses SHAP KernelExplainer to calculate each document's contribution to confidence
# 4. Outputs a matrix:
#    - Rows: Rules
#    - Columns: Documents
#    - Cells: SHAP values (document contribution to rule confidence)
# 5. Generates HTML table showing the matrix
#
# USAGE:
#   python3 shap_matrix_analysis.py <input_json> [--output-html output.html]
#
# INPUT FORMAT:
#   Same as original files: polycontext JSON with contextDocuments and rules
#
# OUTPUT:
#   HTML table with rules × documents matrix showing SHAP values
#
# 
# ==============================================================================

import argparse
import hashlib
import json
import os
import re
import threading
import time
import html as html_lib
import itertools
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from datetime import datetime

import numpy as np
import shap
from openai import OpenAI, Timeout
from dotenv import load_dotenv
from tqdm import tqdm

# Telemetry imports
try:
    from shap_telemetry import (
        log_info,
        log_error,
        log_debug,
        ShapAnalysisSpan,
        LlmCallSpan,
        record_analysis_metadata,
        record_shap_value,
    )
    TELEMETRY_ENABLED = True
except ImportError:
    TELEMETRY_ENABLED = False
    def noop(*args, **kwargs):
        pass
    log_info = log_error = log_debug = noop
    ShapAnalysisSpan = None
    LlmCallSpan = None
    record_analysis_metadata = noop
    record_shap_value = noop

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

load_dotenv()

API_BASE_URL = os.environ.get("MISTRAL_API_BASE_URL", "").strip()
MODEL_NAME = os.environ.get("MISTRAL_MODEL", "Mistral-Small-3.2-24B-Instruct")

# Load Monte-Carlo configuration from YAML file
def load_shap_config(config_path=None):
    """Load SHAP configuration from YAML file (defaults to this script's directory)."""
    import yaml

    if config_path is None:
        config_path = Path(__file__).resolve().parent / "shap_config.yaml"
    config_file = Path(config_path)
    if config_file.exists():
        with open(config_file, "r") as f:
            config = yaml.safe_load(f) or {}
        return config
    else:
        # Return default configuration
        return {
            "monte_carlo_threshold": 5,
            "monte_carlo_combinations": 1000,
            "monte_carlo_rounds": 2,
            "min_samples_per_rule": 64,
            "max_workers": 8,
            "request_delay": 0,
            "max_retries": 5,
            "initial_retry_delay": 5.0,
            "api_timeout_read": 900.0,
            "api_timeout_connect": 900.0,
            "llm_seed": 42,
            "save_documents_generate_html": False,
        }

# Load configuration
SHAP_CONFIG = load_shap_config()

# Sampling Configuration (from YAML)
MONTE_CARLO_THRESHOLD = SHAP_CONFIG.get("monte_carlo_threshold", 5)
MONTE_CARLO_COMBINATIONS = SHAP_CONFIG.get("monte_carlo_combinations", 1000)
MONTE_CARLO_ROUNDS = SHAP_CONFIG.get("monte_carlo_rounds", 2)
MIN_SAMPLES_PER_RULE = SHAP_CONFIG.get("min_samples_per_rule", 64)

# Worker and API settings (from YAML)
MAX_WORKERS = SHAP_CONFIG.get("max_workers", 8)
REQUEST_DELAY = SHAP_CONFIG.get("request_delay", 0)
MAX_RETRIES = SHAP_CONFIG.get("max_retries", 5)
INITIAL_RETRY_DELAY = SHAP_CONFIG.get("initial_retry_delay", 5.0)
API_TIMEOUT_READ = SHAP_CONFIG.get("api_timeout_read", 900.0)
API_TIMEOUT_CONNECT = SHAP_CONFIG.get("api_timeout_connect", 900.0)
LLM_SEED = SHAP_CONFIG.get("llm_seed", 42)
SAVE_DOCUMENTS_GENERATE_HTML = SHAP_CONFIG.get("save_documents_generate_html", False)

# shap.KernelExplainer uses NumPy's process-global RNG. Serialize seeded
# sampling so concurrent service jobs cannot reseed each other's samples.
SHAP_RNG_LOCK = threading.Lock()


def _remaining_seconds(deadline):
    """Seconds left until a time.monotonic() deadline (None = unbounded)."""
    return None if deadline is None else deadline - time.monotonic()


def _raise_if_expired(deadline):
    """Abort the current rule when the request deadline has passed."""
    remaining = _remaining_seconds(deadline)
    if remaining is not None and remaining <= 0:
        raise TimeoutError("SHAP analysis exceeded the configured request timeout")

# ---------------------------------------------------------------------------
# API Key Pool — Round-robin rotation
# ---------------------------------------------------------------------------

def _load_api_keys():
    """Load API keys from .env"""
    keys = []
    for n in range(1, 21):
        key = os.environ.get(f"MISTRAL_API_KEY_{n}")
        if key and key.strip():
            keys.append(key.strip())
    
    if not keys:
        fallback = os.environ.get("MISTRAL_API_KEY", "").strip()
        if fallback:
            keys.append(fallback)
    
    if not keys:
        raise ValueError("No Mistral API keys found in .env file")
    
    return keys


class RoundRobinKeyPool:
    """Thread-safe round-robin pool of OpenAI clients"""
    
    def __init__(self, keys, base_url):
        if not base_url:
            raise ValueError(
                "MISTRAL_API_BASE_URL is not set; configure the OpenAI-compatible gateway URL"
            )

        timeout = Timeout(
            timeout=API_TIMEOUT_READ,
            connect=API_TIMEOUT_CONNECT,
        )
        
        self._clients = [
            OpenAI(
                api_key=key,
                base_url=base_url,
                timeout=timeout,
                max_retries=0,
                
            ) for key in keys
        ]
        self._cycle = itertools.cycle(self._clients)
        self._lock = threading.Lock()
    
    def next_client(self):
        """Return next client in rotation (thread-safe)"""
        with self._lock:
            return next(self._cycle)


# ---------------------------------------------------------------------------
# Confidence Scoring via LLM
# ---------------------------------------------------------------------------

def get_confidence_score(
    rule_text: str,
    rule_status: str,
    context_text: str,
    pool: RoundRobinKeyPool,
    claim_metadata: str = "",
    deadline=None,
) -> float:
    """
    Ask LLM: "How confident are you about this rule status given the documents?"
    
    Returns: confidence score in [0.0, 1.0]
    
    - rule_text: The compliance rule description
    - rule_status: PASSED/FAILED/UNRESOLVABLE (SME verdict for context)
    - context_text: Concatenated documents (coalition)
    - deadline: Optional time.monotonic() deadline checked before each call
    - Returns 0.5 for empty context (no evidence)
    """
    _raise_if_expired(deadline)

    if not context_text.strip():
        return 0.5  # No documents = neutral/uncertain
    
    # Build the prompt
    claim_section = (
        f"CLAIM CONTEXT:\n{claim_metadata}\n\n" if claim_metadata.strip() else ""
    )
    
    prompt = (
        "You are an insurance compliance auditor analyzing a claim.\n\n"
        "TASK: Based ONLY on the provided documents, assess how confident you are "
        "that the rule status is CORRECT. Rate your confidence based on the STRENGTH "
        "OF EVIDENCE in the documents.\n\n"
        "Confidence score interpretation:\n"
        "- 0.90-1.00 = Documents provide CLEAR, EXPLICIT evidence that status is correct\n"
        "- 0.70-0.89 = Documents provide GOOD evidence supporting the status\n"
        "- 0.50-0.69 = Documents provide WEAK, AMBIGUOUS, or PARTIAL evidence\n"
        "- 0.30-0.49 = Documents provide WEAK evidence contradicting the status\n"
        "- 0.00-0.29 = Documents provide CLEAR evidence the status is WRONG\n\n"
        "CRITICAL INSTRUCTIONS:\n"
        "1. ONLY use information explicitly in the documents - do NOT use prior knowledge\n"
        "2. PENALIZE vague or generic documents with LOWER confidence\n"
        "3. REQUIRE specific, relevant details to give HIGHER confidence (0.70 and above)\n"
        "4. If documents lack information about the rule → LOW confidence (0.30-0.49)\n"
        "5. If documents contradict the status → VERY LOW confidence (0.00-0.29)\n"
        "6. If documents clearly support the status → HIGH confidence (0.90-1.00)\n\n"
        "OUTPUT FORMAT: Respond ONLY with a decimal number from 0.00 to 1.00.\n"
        "No explanation, no text, just the number.\n\n"
        f"COMPLIANCE RULE:\n{rule_text}\n\n"
        f"SME VERDICT: {rule_status}\n\n"
        f"{claim_section}"
        f"DOCUMENTS:\n{context_text}"
    )
    
    # Apply throttling
    time.sleep(REQUEST_DELAY)
    
    # Retry loop with telemetry
    if TELEMETRY_ENABLED and LlmCallSpan:
        llm_span_ctx = LlmCallSpan("confidence_score", model=MODEL_NAME)
    else:
        class DummyContext:
            def __enter__(self): return self
            def __exit__(self, *args): pass
        llm_span_ctx = DummyContext()
    
    with llm_span_ctx:
        retry_delay = INITIAL_RETRY_DELAY
        for attempt in range(MAX_RETRIES + 1):
            _raise_if_expired(deadline)
            try:
                client = pool.next_client()
                request_kwargs = {}
                remaining = _remaining_seconds(deadline)
                if remaining is not None:
                    # Never let a single HTTP call outlive the request deadline.
                    request_kwargs["timeout"] = max(1.0, min(API_TIMEOUT_READ, remaining))
                response = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    seed=LLM_SEED,  # Fixed seed for reproducibility
                    **request_kwargs,
                )
                usage = getattr(response, "usage", None)
                if usage is not None:
                    if hasattr(llm_span_ctx, "tokens_input"):
                        llm_span_ctx.tokens_input = getattr(usage, "prompt_tokens", 0) or 0
                    if hasattr(llm_span_ctx, "tokens_output"):
                        llm_span_ctx.tokens_output = getattr(usage, "completion_tokens", 0) or 0
                raw = response.choices[0].message.content.strip()
                
                # Extract decimal number (0.00 to 1.00)
                match = re.search(r"0(?:\.\d{1,2})?|1(?:\.0{1,2})?", raw)
                if not match:
                    log_debug(f"Could not parse confidence from response: {raw}")
                    return 0.5
                
                score = float(match.group())
                # Clamp to [0.0, 1.0]
                result = max(0.0, min(1.0, score))
                return result
            
            except TimeoutError:
                raise
            except Exception as exc:
                if attempt < MAX_RETRIES:
                    remaining = _remaining_seconds(deadline)
                    if remaining is not None and remaining <= retry_delay:
                        # Backing off would cross the deadline: abort now.
                        raise TimeoutError(
                            "SHAP analysis exceeded the configured request timeout"
                        )
                    log_debug(f"Retry {attempt + 1}/{MAX_RETRIES}: {str(exc)}")
                    time.sleep(retry_delay)
                    retry_delay *= 2
                else:
                    log_error(
                        f"LLM call failed after {MAX_RETRIES} retries",
                        error_message=str(exc),
                        error_type=type(exc).__name__,
                    )
                    return 0.5
        
        return 0.5


# ---------------------------------------------------------------------------
# Document Context Builder
# ---------------------------------------------------------------------------

def build_context_from_mask(documents, mask):
    """
    Concatenate documents selected by mask.
    mask[i] == 1 → include document i
    mask[i] == 0 → exclude document i
    """
    parts = []
    for doc, keep in zip(documents, mask):
        if keep:
            meta_lines = [f"Document ID  : {doc['id']}", f"Type         : {doc['type']}"]
            if doc.get("created"):
                meta_lines.append(f"Created      : {doc['created']}")
            if doc.get("channel"):
                meta_lines.append(f"Channel      : {doc['channel']}")
            header = "\n".join(meta_lines)
            parts.append(f"[{header}]\n{doc['content']}")
    
    return "\n\n---\n\n".join(parts)


# ---------------------------------------------------------------------------
# SHAP Analysis per Rule
# ---------------------------------------------------------------------------

def analyse_rule(
    rule,
    documents,
    pool,
    claim_metadata,
    deadline=None,
):
    """
    Run SHAP analysis for one rule with dynamic sample sizing.
    
    Sampling strategies:
    1. EXACT (≤EXACT_THRESHOLD docs): Use all 2^N coalitions
    2. ADAPTIVE (EXACT_THRESHOLD < docs ≤ MONTE_CARLO_THRESHOLD): Cap at 2^EXACT_THRESHOLD
    3. MONTE_CARLO (>MONTE_CARLO_THRESHOLD docs): Use configured number of combinations
    
    For Monte-Carlo rounds: run multiple times and average SHAP values for stability.
    
    Returns: dict with rule_id, rule_text, rule_status, shap_values
    """
    rule_id = rule["id"]
    rule_text = rule["rule"]
    rule_status = rule.get("status", "UNKNOWN")
    n_docs = len(documents)
    
    # Create telemetry context (dummy if telemetry disabled)
    if TELEMETRY_ENABLED and ShapAnalysisSpan:
        # Determine sampling mode first for telemetry
        if n_docs <= MONTE_CARLO_THRESHOLD:
            n_samples_preview = 2 ** n_docs
            sampling_mode_preview = "EXACT"
        elif n_docs <= 10:
            n_samples_preview = 2 * n_docs * n_docs
            sampling_mode_preview = "ADAPTIVE"
        else:
            n_samples_preview = MONTE_CARLO_COMBINATIONS
            sampling_mode_preview = "MONTE_CARLO"
        
        shap_span_ctx = ShapAnalysisSpan(
            rule_id=rule_id,
            n_docs=n_docs,
            sampling_mode=sampling_mode_preview,
            n_samples=(
                n_samples_preview
                if sampling_mode_preview == "EXACT"
                else max(n_samples_preview, MIN_SAMPLES_PER_RULE)
            ),
        )
    else:
        class DummyContext:
            def __enter__(self): return self
            def __exit__(self, *args): pass
        shap_span_ctx = DummyContext()
    
    with shap_span_ctx:
        # Determine number of samples dynamically based on document count
        # Strategy:
        # 1. docs <= 5: Exact computation (all 2^N coalitions)
        # 2. docs 6-10: Adaptive by formula (2 * docs * docs)
        # 3. docs > 10: Monte-Carlo with max combinations (1000)
        
        if n_docs <= MONTE_CARLO_THRESHOLD:
            # docs <= 5: EXACT mode - use all 2^N coalitions
            n_samples = 2 ** n_docs
            sampling_mode = "EXACT"
        elif n_docs <= 10:
            # docs 6-10: ADAPTIVE mode - use formula 2 * docs * docs
            n_samples = 2 * n_docs * n_docs
            sampling_mode = "ADAPTIVE"
        else:
            # docs > 10: MONTE_CARLO mode - use max combinations
            n_samples = MONTE_CARLO_COMBINATIONS
            sampling_mode = "MONTE_CARLO"
        
        # Ensure minimum for statistical stability in sampled modes. EXACT
        # enumerates all 2^N subsets, and shap.KernelExplainer caps nsamples at
        # that count, so the minimum does not add calls there.
        if sampling_mode != "EXACT":
            n_samples = max(n_samples, MIN_SAMPLES_PER_RULE)
        
        # Determine number of rounds for Monte-Carlo averaging
        n_rounds = MONTE_CARLO_ROUNDS if sampling_mode == "MONTE_CARLO" else 1
        
        print(f"\n  Analyzing rule: {rule_id} [{rule_status}]")
        print(f"    Documents: {n_docs} | Sampling: {sampling_mode} | Samples: {n_samples} | Rounds: {n_rounds}")
        if sampling_mode == "EXACT":
            print(f"      → Using all 2^{n_docs} = {2**n_docs} coalitions (exact)")
        elif sampling_mode == "ADAPTIVE":
            print(f"      → Adaptive formula: 2 * {n_docs} * {n_docs} = {n_samples} combinations")
        elif sampling_mode == "MONTE_CARLO":
            total_theoretical = 2 ** n_docs
            coverage = (n_samples / total_theoretical) * 100 if total_theoretical > 0 else 0
            print(f"      → Monte-Carlo sampling {n_samples}/{total_theoretical:e} coalitions ({coverage:.4f}%)")
            if n_rounds > 1:
                print(f"      → Running {n_rounds} rounds for SHAP stability")
            print(f"      → Expected SHAP error: O(1/√{n_samples}) ≈ ±{1.0/np.sqrt(n_samples):.4f}")
        
        # Background: empty coalition (no documents)
        background = np.zeros((1, n_docs), dtype=np.float64)
        
        # Foreground: full coalition (all documents)
        foreground = np.ones((1, n_docs), dtype=np.float64)
        
        # Storage for coalition data
        # Maps coalition mask tuple -> {"llm_confidence": float, "index": int}
        # The index preserves order of evaluation for traceability
        coalition_data = {}
        
        # Create wrapper function for this rule
        def wrapper(masks):
            """SHAP calls this with coalition masks"""
            _raise_if_expired(deadline)
            # KernelExplainer reads NumPy's global RNG while sampling, which
            # happens AFTER its single-row background and f(x) probes and
            # BEFORE the one large coalition batch. Releasing the lock for
            # those single-row probes would let another job reseed the RNG
            # between np.random.seed() and sampling, so only release it for
            # the batch (sampling is finished by then). Re-acquire before
            # returning so SHAP continues under the lock.
            # wrapper() is only ever invoked from inside `with SHAP_RNG_LOCK`.
            release_lock = len(masks) > 1
            if release_lock:
                SHAP_RNG_LOCK.release()
            try:
                return _evaluate_masks(masks)
            finally:
                if release_lock:
                    SHAP_RNG_LOCK.acquire()

        def _evaluate_masks(masks):
            contexts = [build_context_from_mask(documents, row) for row in masks]
            
            # Initialize scores array with None to preserve order
            scores = [None] * len(contexts)
            
            executor = ThreadPoolExecutor(max_workers=MAX_WORKERS)
            try:
                future_to_idx = {
                    executor.submit(
                        get_confidence_score,
                        rule_text,
                        rule_status,
                        ctx,
                        pool,
                        claim_metadata,
                        deadline,
                    ): idx
                    for idx, ctx in enumerate(contexts)
                }
                
                for future in tqdm(
                    as_completed(future_to_idx),
                    total=len(future_to_idx),
                    desc="    API calls",
                    leave=False,
                ):
                    idx = future_to_idx[future]
                    try:
                        score = future.result()
                        scores[idx] = score
                        # Store coalition data: mask -> {llm_confidence, index}
                        mask_tuple = tuple(int(x) for x in masks[idx])
                        coalition_data[mask_tuple] = {
                            "llm_confidence": float(score),
                            "index": idx,  # Order of evaluation
                        }
                    except TimeoutError:
                        raise
                    except Exception as e:
                        log_error(f"Coalition evaluation failed: {e}")
                        scores[idx] = 0.5
                        mask_tuple = tuple(int(x) for x in masks[idx])
                        coalition_data[mask_tuple] = {
                            "llm_confidence": 0.5,
                            "index": idx,
                            "error": str(e),
                        }
            finally:
                # On abort (deadline) drop queued coalitions instead of
                # running them; in-flight calls are bounded by the deadline.
                executor.shutdown(wait=True, cancel_futures=True)
            
            # Ensure all scores are filled (shouldn't happen, but defensive)
            scores = [s if s is not None else 0.5 for s in scores]
            return np.array(scores, dtype=np.float64)
        
        # Run SHAP with dynamic sample count
        # For Monte-Carlo with multiple rounds, run and average
        all_shap_vals = []
        all_coalition_data = []
        
        for round_num in range(1, n_rounds + 1):
            if n_rounds > 1:
                print(f"    Round {round_num}/{n_rounds}: Running SHAP with {n_samples} samples...")
            
            # Set different seed for each round to get different random samples
            round_seed = LLM_SEED + round_num if sampling_mode == "MONTE_CARLO" else LLM_SEED
            
            # Run SHAP with dynamic sample count. Hold the RNG lock because
            # KernelExplainer consumes NumPy's process-global random state.
            with SHAP_RNG_LOCK:
                np.random.seed(round_seed)
                explainer = shap.KernelExplainer(wrapper, background)
                sv_raw = explainer.shap_values(foreground, nsamples=n_samples, silent=True)
            
            # Extract SHAP values
            if isinstance(sv_raw, list):
                sv_array = sv_raw[0]
            else:
                sv_array = sv_raw
            
            shap_vals = sv_array[0]  # Shape (n_docs,)
            all_shap_vals.append(shap_vals)
            
            # Store coalition data for each round
            all_coalition_data.append(coalition_data.copy())
            
            # Clear coalition_data for next round (wrapper will repopulate it)
            coalition_data = {}
        
        # Average SHAP values across rounds if multiple rounds
        if n_rounds > 1:
            shap_vals = np.mean(all_shap_vals, axis=0)
            print(f"    Averaged SHAP values from {n_rounds} rounds")
        
        # Record SHAP values in metrics
        for doc_idx, doc in enumerate(documents):
            record_shap_value(float(shap_vals[doc_idx]))
        
        # Merge coalition data from all rounds (key by round_index_mask)
        merged_coalitions = {}
        for round_idx, round_coalitions in enumerate(all_coalition_data):
            for mask_tuple, data in round_coalitions.items():
                # Add round info to key
                key = (round_idx, mask_tuple)
                merged_coalitions[key] = {
                    **data,
                    "round": round_idx + 1
                }
        
        return {
            "rule_id": rule_id,
            "rule_text": rule_text,
            "rule_status": rule_status,
            "doc_ids": [doc["id"] for doc in documents],
            "shap_values": shap_vals,  # numpy array (averaged if multiple rounds)
            "coalitions": merged_coalitions,  # Dict: (round, mask_tuple) -> {llm_confidence, index, round, [error]}
            "sampling_info": {
                "mode": sampling_mode,
                "n_samples": n_samples,
                "n_rounds": n_rounds,
            }
        }


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def extract_polycontext(data):
    """Extract documents, rules and claim metadata from a polycontext dict.
    
    Used by both the CLI (load_polycontext) and the API (run_shap_analysis).
    
    Args:
        data: Polycontext dict with "claim", "policy", "contextDocuments", "rules"
        
    Returns:
        (documents, rules, claim_metadata) tuple
    """
    # Extract claim metadata
    claim = data.get("claim", {})
    policy = data.get("policy", {})
    claim_metadata_lines = []
    
    if claim:
        claim_metadata_lines.append(f"Claim ID       : {claim.get('claimId', 'N/A')}")
        claim_metadata_lines.append(f"Claimant       : {claim.get('claimant', 'N/A')}")
        claim_metadata_lines.append(f"Loss Event     : {claim.get('lossEvent', 'N/A')}")
        claim_metadata_lines.append(f"Date of Loss   : {claim.get('dateOfLoss', 'N/A')}")
    
    if policy:
        claim_metadata_lines.append(f"Policy ID      : {policy.get('policyId', 'N/A')}")
        claim_metadata_lines.append(f"Product        : {policy.get('product', 'N/A')}")
    
    claim_metadata = "\n".join(claim_metadata_lines)
    
    # Extract documents
    documents = []
    for doc in data.get("contextDocuments", []):
        documents.append({
            "id": doc.get("extractedDocumentId", "UNKNOWN"),
            "content": doc.get("extractedDocumentContent", ""),
            "type": doc.get("documentType", "unknown"),
            "created": doc.get("documentMetadataDates_createdDateTime", ""),
            "channel": doc.get("channel", ""),
        })
    
    # Extract rules
    rules = []
    for rule in data.get("rules", []):
        rules.append({
            "id": rule.get("id", "UNKNOWN"),
            "rule": rule.get("rule", ""),
            "status": rule.get("status", "UNKNOWN"),
        })
    
    return documents, rules, claim_metadata


def load_polycontext_data(json_file):
    """Read a polycontext dict from a JSON file or JSONL (first record).
    
    Returns:
        The polycontext dict
    """
    # Try loading as single JSON first
    try:
        with open(json_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError:
        # If that fails, try JSONL format
        with open(json_file, "r", encoding="utf-8") as f:
            first_line = f.readline()
            if not first_line:
                raise ValueError(f"File {json_file} is empty")
            print("  (Loaded as JSONL format, using first record)")
            return json.loads(first_line)


def load_polycontext(json_file):
    """Load polycontext with contextDocuments and rules.
    
    Supports both:
    - Single JSON file: {"contextDocuments": [...], "rules": [...]}
    - JSONL file: one JSON object per line
    
    For JSONL, uses the first object.
    """
    print(f"Loading polycontext from: {json_file}")
    
    data = load_polycontext_data(json_file)
    documents, rules, claim_metadata = extract_polycontext(data)
    
    print(f"Loaded: {len(documents)} documents, {len(rules)} rules")
    
    return documents, rules, claim_metadata


# ---------------------------------------------------------------------------
# HTML Document Page Generation
# ---------------------------------------------------------------------------

def _safe_filename_component(value, default="item", max_len=80):
    """Return a filesystem-safe, collision-resistant filename component."""
    raw = str(value)
    cleaned = "".join(c if c.isalnum() or c in "-_" else "_" for c in raw).strip("._-")
    if not cleaned:
        cleaned = default
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
    return f"{cleaned[:max_len]}_{digest}"


def build_document_page(doc_id, doc_content, doc_type, doc_metadata, output_dir):
    """
    Generate a standalone HTML page for a document with full content.
    
    Returns: path to the generated HTML file
    """
    html_parts = [
        "<!DOCTYPE html>",
        "<html lang='en'>",
        "<head>",
        "  <meta charset='UTF-8'>",
        "  <meta name='viewport' content='width=device-width, initial-scale=1.0'>",
        f"  <title>Document: {html_lib.escape(doc_id)}</title>",
        "  <style>",
        "    * { margin: 0; padding: 0; box-sizing: border-box; }",
        "    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;",
        "           padding: 32px; max-width: 1000px; margin: 0 auto; color: #222; background: #fafafa; }",
        "    .header { background: #1a1a2e; color: white; padding: 24px; border-radius: 8px; margin-bottom: 32px; }",
        "    .header h1 { margin: 0 0 12px 0; font-size: 1.8em; }",
        "    .doc-metadata { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 16px; margin-top: 16px; }",
        "    .metadata-item { background: rgba(255,255,255,0.1); padding: 12px; border-radius: 4px; }",
        "    .metadata-label { font-weight: bold; font-size: 0.9em; opacity: 0.8; }",
        "    .metadata-value { font-size: 1.1em; margin-top: 4px; }",
        "    .back-link { display: inline-block; margin-bottom: 24px; padding: 10px 20px; background: #0f3460; color: white; text-decoration: none; border-radius: 4px; font-weight: bold; }",
        "    .back-link:hover { background: #162a4a; }",
        "    .content-container { background: white; padding: 32px; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }",
        "    .content-title { color: #1a1a2e; font-size: 1.3em; font-weight: bold; margin-bottom: 16px; border-bottom: 2px solid #1a1a2e; padding-bottom: 12px; }",
        "    .content-text { line-height: 1.8; white-space: pre-wrap; word-wrap: break-word; color: #333; font-size: 1em; }",
        "  </style>",
        "</head>",
        "<body>",
        "<a href='javascript:history.back()' class='back-link'>← Back to Matrix</a>",
        "",
        "<div class='header'>",
        f"  <h1>📄 {html_lib.escape(doc_id)}</h1>",
        "  <div class='doc-metadata'>",
        f"    <div class='metadata-item'><div class='metadata-label'>Type</div><div class='metadata-value'>{html_lib.escape(doc_type)}</div></div>",
    ]
    
    # Add optional metadata
    if doc_metadata.get("created"):
        html_parts.append(f"    <div class='metadata-item'><div class='metadata-label'>Created</div><div class='metadata-value'>{html_lib.escape(doc_metadata['created'])}</div></div>")
    if doc_metadata.get("channel"):
        html_parts.append(f"    <div class='metadata-item'><div class='metadata-label'>Channel</div><div class='metadata-value'>{html_lib.escape(doc_metadata['channel'])}</div></div>")
    
    html_parts.extend([
        "  </div>",
        "</div>",
        "",
        "<div class='content-container'>",
        "  <div class='content-title'>Document Content</div>",
        f"  <div class='content-text'>{html_lib.escape(doc_content)}</div>",
        "</div>",
        "",
        "</body>",
        "</html>",
    ])
    
    # Save file
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"doc_{_safe_filename_component(doc_id, 'document')}.html"
    
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(html_parts))
    
    return output_file


# ---------------------------------------------------------------------------
# HTML Table Generation
# ---------------------------------------------------------------------------

def _modal_attrs(title, content):
    """data-* attributes for a clickable modal cell.

    Untrusted text (rule/document content) is kept out of inline JavaScript:
    it is HTML-escaped (quotes included) into attributes and read back by the
    delegated click handler via ``dataset``, so it can neither break out of the
    attribute nor be executed.
    """
    return (
        f'data-modal-title="{html_lib.escape(str(title), quote=True)}" '
        f'data-modal-content="{html_lib.escape(str(content), quote=True)}"'
    )


def _split_coalition_key(key):
    """Return ``(round_idx, mask_tuple)`` for a coalition dict key.

    analyse_rule() keys coalitions by ``(round_idx, mask_tuple)``; older data
    used the bare ``mask_tuple``.
    """
    if isinstance(key, tuple) and len(key) == 2 and isinstance(key[1], tuple):
        return key[0], key[1]
    return None, key


def build_html_table(all_results, documents, rules=None, output_dir=None):
    """
    Build HTML table with:
    - Rows: Rules (rule_id)
    - Columns: Documents (doc_id)
    - Cells: SHAP values
    - Hover tooltips for rule/document text
    - Click to view full details
    """
    html_parts = [
        "<!DOCTYPE html>",
        "<html lang='en'>",
        "<head>",
        "  <meta charset='UTF-8'>",
        "  <meta name='viewport' content='width=device-width, initial-scale=1.0'>",
        "  <title>SHAP Matrix Analysis — Rule × Document Contributions</title>",
        "  <style>",
        "    * { margin: 0; padding: 0; box-sizing: border-box; }",
        "    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;",
        "           padding: 24px; max-width: 1600px; margin: 0 auto; color: #222; background: #fafafa; }",
        "    h1 { color: #1a1a2e; border-bottom: 3px solid #1a1a2e; padding-bottom: 12px; margin-bottom: 24px; }",
        "    h2 { color: #16213e; margin-top: 32px; margin-bottom: 16px; font-size: 1.3em; }",
        "    h3 { color: #0f3460; margin-top: 20px; margin-bottom: 12px; font-size: 1.1em; }",
        "    table { border-collapse: collapse; width: 100%; margin-top: 20px; background: white; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }",
        "    th, td { border: 1px solid #ddd; padding: 12px; text-align: center; }",
        "    th { background: #1a1a2e; color: white; font-weight: bold; }",
        "    tr:hover { background: #f0f7ff; }",
        "    .rule-id { font-weight: bold; text-align: left; background: #f5f5f5; min-width: 200px; color: #000; cursor: pointer; position: relative; }",
        "    .rule-id:hover { background: #e0e0e0; text-decoration: underline; }",
        "    .rule-status { font-size: 0.85em; color: #666; }",
        "    .doc-id { font-weight: bold; max-width: 150px; background: #f9f9f9; color: #000; cursor: pointer; position: relative; }",
        "    .doc-id:hover { background: #e0e0e0; text-decoration: underline; }",
        "    .value-positive { color: #27ae60; font-weight: bold; }",
        "    .value-negative { color: #c0392b; font-weight: bold; }",
        "    .value-neutral { color: #888; }",
        "    .tooltip { visibility: hidden; position: absolute; z-index: 1000; background: #1a1a2e; color: white; padding: 12px; border-radius: 6px; white-space: normal; word-wrap: break-word; max-width: 400px; font-size: 0.85em; line-height: 1.4; bottom: 125%; left: 50%; transform: translateX(-50%); box-shadow: 0 4px 8px rgba(0,0,0,0.3); }",
        "    .tooltip::after { content: ''; position: absolute; top: 100%; left: 50%; transform: translateX(-50%); border: 6px solid transparent; border-top-color: #1a1a2e; }",
        "    .hoverable:hover .tooltip { visibility: visible; }",
        "    .legend-box { background: #f0f4ff; border-left: 4px solid #0f3460; border-radius: 6px;",
        "                   padding: 18px; margin: 20px 0; }",
        "    .legend-title { font-weight: bold; color: #1a1a2e; margin-bottom: 12px; font-size: 1.05em; }",
        "    .legend-item { margin: 10px 0; display: flex; align-items: center; }",
        "    .legend-swatch { display: inline-block; width: 40px; height: 20px; border-radius: 3px; margin-right: 12px; border: 1px solid #ccc; }",
        "    .legend-text { flex: 1; }",
        "    .metrics-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 20px; margin: 20px 0; }",
        "    .metric-card { background: white; border: 1px solid #ddd; border-radius: 6px; padding: 16px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }",
        "    .metric-title { font-weight: bold; color: #1a1a2e; margin-bottom: 10px; }",
        "    .metric-content { font-size: 0.95em; line-height: 1.6; color: #444; }",
        "    .code { background: #f5f5f5; padding: 2px 6px; border-radius: 3px; font-family: 'Monaco', 'Courier New', monospace; font-size: 0.9em; }",
        "    .modal { display: none; position: fixed; z-index: 2000; left: 0; top: 0; width: 100%; height: 100%; background: rgba(0,0,0,0.6); overflow: auto; }",
        "    .modal-content { background: white; margin: 40px auto; padding: 32px; border-radius: 8px; max-width: 900px; max-height: 80vh; overflow-y: auto; box-shadow: 0 8px 16px rgba(0,0,0,0.3); }",
        "    .modal-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 24px; border-bottom: 2px solid #1a1a2e; padding-bottom: 16px; }",
        "    .modal-title { font-size: 1.6em; font-weight: bold; color: #1a1a2e; }",
        "    .modal-close { font-size: 2em; font-weight: bold; cursor: pointer; color: #666; }",
        "    .modal-close:hover { color: #000; }",
        "    .modal-body { line-height: 1.8; color: #333; font-size: 1em; white-space: pre-wrap; word-wrap: break-word; }",
        "    .modal-label { font-weight: bold; color: #0f3460; margin-top: 16px; margin-bottom: 8px; }",
        "  </style>",
        "</head>",
        "<body>",
        "<!-- MODAL FOR FULL TEXT VIEW -->",
        "<div id='detailModal' class='modal'>",
        "  <div class='modal-content'>",
        "    <div class='modal-header'>",
        "      <div class='modal-title' id='modalTitle'>Details</div>",
        "      <span class='modal-close' onclick='closeModal()'>&times;</span>",
        "    </div>",
        "    <div class='modal-body' id='modalBody'></div>",
        "  </div>",
        "</div>",
        "",
        "<script>",
        "  function openModal(title, content) {",
        "    document.getElementById('modalTitle').textContent = title;",
        "    document.getElementById('modalBody').textContent = content;",
        "    document.getElementById('detailModal').style.display = 'block';",
        "  }",
        "  ",
        "  document.addEventListener('click', function(event) {",
        "    const el = event.target.closest ? event.target.closest('[data-modal-title]') : null;",
        "    if (el) { openModal(el.dataset.modalTitle, el.dataset.modalContent); }",
        "  });",
        "  ",
        "  function closeModal() {",
        "    document.getElementById('detailModal').style.display = 'none';",
        "  }",
        "  ",
        "  window.onclick = function(event) {",
        "    const modal = document.getElementById('detailModal');",
        "    if (event.target == modal) {",
        "      modal.style.display = 'none';",
        "    }",
        "  }",
        "</script>",
        "",
        "<h1>📊 SHAP Matrix Analysis — Rule × Document Contributions</h1>",
        "",
        "<!-- LEGEND SECTION -->",
        "<div class='legend-box'>",
        "  <div class='legend-title'>📖 How to Read This Matrix</div>",
        "  <p style='margin-bottom: 16px; font-size: 0.95em; color: #555;'>",
        "    This table shows <b>which documents matter and how much</b> for each compliance rule. ",
        "    Think of it like a doctor reviewing medical records: some records clearly support a diagnosis (green), ",
        "    some contradict it (red), and some don't make much difference (gray).",
        "  </p>",
        "  ",
        "  <div class='legend-item'>",
        "    <div class='legend-swatch' style='background: rgba(39, 174, 96, 0.6);'></div>",
        "    <div class='legend-text'>",
        "      <b style='color: #27ae60;'>Green number (+)</b><br>",
        "      Document <b>supports</b> the rule verdict. When we look at this document, we become <b>more confident</b> the rule decision is correct.",
        "    </div>",
        "  </div>",
        "  ",
        "  <div class='legend-item'>",
        "    <div class='legend-swatch' style='background: rgba(192, 57, 43, 0.6);'></div>",
        "    <div class='legend-text'>",
        "      <b style='color: #c0392b;'>Red number (−)</b><br>",
        "      Document <b>contradicts</b> the rule verdict. When we look at this document, we become <b>less confident</b> the rule decision is correct.",
        "    </div>",
        "  </div>",
        "  ",
        "  <div class='legend-item'>",
        "    <div class='legend-swatch' style='background: rgba(136, 136, 136, 0.3);'></div>",
        "    <div class='legend-text'>",
        "      <b style='color: #666;'>Gray/small number (≈ 0)</b><br>",
        "      Document has <b>little to no impact</b>. Whether we look at this document or not, the confidence in the rule decision hardly changes.",
        "    </div>",
        "  </div>",
        "</div>",
        "",
        "<h2>📊 Understanding the Numbers</h2>",
        "<div class='metrics-grid'>",
        "  <div class='metric-card'>",
        "    <div class='metric-title'>What Do These Numbers Mean?</div>",
        "    <div class='metric-content'>",
        "      Each cell in the table shows a <b>SHAP value</b> — a number that tells you how much a document influenced the decision about a rule.",
        "      <br><br>",
        "      <b>Think of it this way:</b> Imagine asking an AI system \"Is this rule violated?\" with no documents, then one document, then two documents, etc. ",
        "      The SHAP value measures how much each document changed the AI's confidence.",
        "    </div>",
        "  </div>",
        "  ",
        "  <div class='metric-card'>",
        "    <div class='metric-title'>How to Interpret Numbers</div>",
        "    <div class='metric-content'>",
        "      <b>Positive numbers (+0.25):</b> This document makes the AI MORE confident about the rule decision.<br>",
        "      <b>Negative numbers (−0.20):</b> This document makes the AI LESS confident about the rule decision.<br>",
        "      <b>Near zero (±0.01):</b> This document barely matters for this rule.",
        "      <br><br>",
        "      <b>Larger numbers = stronger influence.</b> A +0.40 value means a document had a much stronger impact than +0.05.",
        "    </div>",
        "  </div>",
        "  ",
        "  <div class='metric-card'>",
        "    <div class='metric-title'>What is 'Confidence' (0.0 - 1.0)?</div>",
        "    <div class='metric-content'>",
        "      Confidence is how sure the AI is about a rule decision.<br>",
        "      <br>",
        "      <b>1.0 or higher:</b> AI is very sure the rule decision is correct.<br>",
        "      <b>0.5:</b> AI is unsure; could go either way based on available documents.<br>",
        "      <b>0.0 or lower:</b> AI thinks the rule decision is wrong.",
        "    </div>",
        "  </div>",
        "  ",
        "  <div class='metric-card'>",
        "    <div class='metric-title'>Rule Status Legend</div>",
        "    <div class='metric-content'>",
        "      <b>PASSED:</b> The rule was followed; requirements were met.<br>",
        "      <b>FAILED:</b> The rule was broken; requirements were NOT met.<br>",
        "      <b>UNRESOLVABLE:</b> The documents don't have enough info to decide.",
        "    </div>",
        "  </div>",
        "  ",
        "  <div class='metric-card'>",
        "    <div class='metric-title'>Real-World Example</div>",
        "    <div class='metric-content'>",
        "      <b>Rule:</b> \"Policy holder must be over 18 years old\"<br>",
        "      <b>Document:</b> Driver's license showing age 45<br>",
        "      <br>",
        "      SHAP value: <b>+0.35</b> (green)<br>",
        "      This means the driver's license strongly supports the \"PASSED\" status because it proves the person is 45 (over 18).",
        "    </div>",
        "  </div>",
        "  ",
        "  <div class='metric-card'>",
        "    <div class='metric-title'>Why This Matters</div>",
        "    <div class='metric-content'>",
        "      Instead of just knowing \"Rule X passed or failed\", you now see <b>which documents</b> caused that decision and <b>how strongly</b>. ",
        "      This helps you understand if the decision makes sense and if the right documents were considered.",
        "    </div>",
        "  </div>",
        "</div>",
        "",
        "<h2>📈 Results Matrix</h2>",
    ]
    
    # Generate document pages if output_dir is provided
    doc_page_links = {}
    if output_dir:
        docs_subdir = output_dir / "documents"
        for doc in documents:
            doc_id = doc["id"]
            doc_content = doc.get("content", "")
            doc_type = doc.get("type", "unknown")
            doc_metadata = {
                "created": doc.get("created", ""),
                "channel": doc.get("channel", ""),
            }
            build_document_page(doc_id, doc_content, doc_type, doc_metadata, docs_subdir)
            # Store relative link
            doc_page_links[doc_id] = (
                f"documents/doc_{_safe_filename_component(doc_id, 'document')}.html"
            )
    
    # Build table
    doc_ids = [doc["id"] for doc in documents]
    
    # Create lookup dicts for quick access
    rules_by_id = {}
    if rules:
        for rule in rules:
            rules_by_id[rule["id"]] = rule
    
    docs_by_id = {}
    for doc in documents:
        docs_by_id[doc["id"]] = doc
    
    html_parts.append("<table>")
    
    # Header row with document tooltips and links
    html_parts.append("<tr>")
    html_parts.append("<th class='rule-id'>Rule ID</th>")
    for doc_id in doc_ids:
        doc = docs_by_id.get(doc_id, {})
        doc_type = doc.get("type", "unknown")
        tooltip_text = f"{doc_id} ({doc_type})"
        # Check if document page exists
        doc_link = doc_page_links.get(doc_id)
        if doc_link:
            html_parts.append(f"<th class='doc-id hoverable'><a href='{html_lib.escape(doc_link, quote=True)}' style='color: #000; text-decoration: none;'>{html_lib.escape(doc_id)}</a>")
        else:
            html_parts.append(f"<th class='doc-id hoverable'>{html_lib.escape(doc_id)}")
        html_parts.append(f"<span class='tooltip'>{html_lib.escape(tooltip_text)}</span></th>")
    html_parts.append("</tr>")
    
    # Data rows
    for result in all_results:
        rule_id = result["rule_id"]
        rule_status = result["rule_status"]
        rule_text = result.get("rule_text", "N/A")
        shap_vals = result["shap_values"]
        
        html_parts.append("<tr>")
        # Rule ID cell with hover tooltip and click to view
        html_parts.append(f"<td class='rule-id hoverable' {_modal_attrs(rule_id, rule_text)}>{html_lib.escape(rule_id)}<br><small style='color:#888'>{html_lib.escape(str(rule_status))}</small>")
        html_parts.append(f"<span class='tooltip'>{html_lib.escape(rule_text[:150])}{'...' if len(rule_text) > 150 else ''}</span></td>")
        
        # SHAP value cells
        for doc_idx, sv in enumerate(shap_vals):
            doc_id = doc_ids[doc_idx]
            doc = docs_by_id.get(doc_id, {})
            
            sv_float = float(sv)
            if sv_float > 0.05:
                class_name = "value-positive"
                symbol = "+"
            elif sv_float < -0.05:
                class_name = "value-negative"
                symbol = ""
            else:
                class_name = "value-neutral"
                symbol = ""
            
            # Link to document page if it exists, otherwise open modal
            doc_link = doc_page_links.get(doc_id)
            if doc_link:
                html_parts.append(f"<td class='{class_name}' style='cursor: pointer;'><a href='{html_lib.escape(doc_link, quote=True)}' style='color: inherit; text-decoration: none;'>{symbol}{sv_float:.3f}</a></td>")
            else:
                doc_content = doc.get("content", "N/A")
                html_parts.append(f"<td class='{class_name}' {_modal_attrs(doc_id, doc_content)} style='cursor: pointer;'>{symbol}{sv_float:.3f}</td>")
        
        html_parts.append("</tr>")
    
    html_parts.append("</table>")
    
    # Add detailed coalition data section
    html_parts.extend([
        "",
        "<h2>📋 Coalition Analysis Details</h2>",
        "<p style='color: #666; margin-bottom: 20px;'>",
        "Below is detailed information about each coalition (document combination) evaluated for each rule, ",
        "including the LLM confidence score for that specific combination.",
        "</p>",
    ])
    
    # Add accordion-style sections for each rule with coalition data
    for rule_idx, result in enumerate(all_results):
        rule_id = result["rule_id"]
        rule_status = result["rule_status"]
        rule_text = result.get("rule_text", "N/A")
        coalitions_dict = result.get("coalitions", {})
        
        # Create accordion header
        accordion_id = f"accordion_{rule_idx}"
        html_parts.extend([
            "<div style='margin: 20px 0; border: 1px solid #ddd; border-radius: 6px; overflow: hidden;'>",
            f"  <div style='background: #f5f5f5; padding: 16px; cursor: pointer;' onclick=\"toggleAccordion('{accordion_id}')\" class='hoverable'>",
            f"    <h3 style='margin: 0; display: inline-block;'>{html_lib.escape(rule_id)}</h3>",
            f"    <span style='color: #666; margin-left: 12px;'>[{html_lib.escape(str(rule_status))}]</span>",
            f"    <span id='{accordion_id}_arrow' style='float: right; font-size: 1.2em;'>▶</span>",
            "  </div>",
            f"  <div id='{accordion_id}' style='display: none; padding: 16px; background: white;'>",
        ])
        
        # Rule text
        html_parts.append("    <div style='margin-bottom: 16px;'>")
        html_parts.append("      <p style='font-weight: bold; color: #0f3460; margin-bottom: 8px;'>Rule Text:</p>")
        html_parts.append(f"      <p style='line-height: 1.6; color: #333;'>{html_lib.escape(rule_text)}</p>")
        html_parts.append("    </div>")
        
        # Coalition table
        html_parts.append("    <p style='font-weight: bold; color: #0f3460; margin: 16px 0 8px 0;'>Coalitions:</p>")
        html_parts.append("    <table style='width: 100%; font-size: 0.9em; margin-top: 10px;'>")
        html_parts.append("      <thead>")
        html_parts.append("        <tr style='background: #0f3460; color: white;'>")
        html_parts.append("          <th style='padding: 8px; text-align: left; border: 1px solid #ddd;'>Document Combination</th>")
        html_parts.append("          <th style='padding: 8px; text-align: center; border: 1px solid #ddd;'>Mask</th>")
        html_parts.append("          <th style='padding: 8px; text-align: center; border: 1px solid #ddd;'>LLM Confidence</th>")
        html_parts.append("          <th style='padding: 8px; text-align: center; border: 1px solid #ddd;'>Eval Index</th>")
        html_parts.append("        </tr>")
        html_parts.append("      </thead>")
        html_parts.append("      <tbody>")
        
        # Sort coalitions by LLM confidence (descending)
        if coalitions_dict:
            sorted_coalitions = sorted(
                coalitions_dict.items(),
                key=lambda x: x[1].get("llm_confidence", 0) if isinstance(x[1], dict) else 0,
                reverse=True
            )
            
            for coalition_key, coalition_info in sorted_coalitions:
                _round_idx, mask_tuple = _split_coalition_key(coalition_key)
                if isinstance(coalition_info, dict):
                    llm_confidence = coalition_info.get("llm_confidence", 0.5)
                    eval_index = coalition_info.get("index", -1)
                    error_msg = coalition_info.get("error")
                else:
                    llm_confidence = float(coalition_info)
                    eval_index = -1
                    error_msg = None
                
                mask = list(mask_tuple)
                doc_names = [doc_ids[i] for i, included in enumerate(mask) if included]
                mask_description = ", ".join(doc_names) if doc_names else "(empty)"
                mask_str = "".join(str(x) for x in mask)
                
                # Color code confidence
                if llm_confidence >= 0.7:
                    conf_color = "#27ae60"  # Green
                elif llm_confidence <= 0.3:
                    conf_color = "#c0392b"  # Red
                else:
                    conf_color = "#f39c12"  # Orange
                
                html_parts.append("        <tr style='border: 1px solid #ddd;'>")
                html_parts.append(f"          <td style='padding: 8px; text-align: left; border: 1px solid #ddd;'>{html_lib.escape(mask_description)}</td>")
                html_parts.append(f"          <td style='padding: 8px; text-align: center; border: 1px solid #ddd; font-family: monospace; font-size: 0.85em;'>{mask_str}</td>")
                html_parts.append(f"          <td style='padding: 8px; text-align: center; border: 1px solid #ddd; color: {conf_color}; font-weight: bold;'>{llm_confidence:.3f}</td>")
                html_parts.append(f"          <td style='padding: 8px; text-align: center; border: 1px solid #ddd; color: #666;'>{eval_index}</td>")
                html_parts.append("        </tr>")
                
                if error_msg:
                    html_parts.append("        <tr style='background: #ffe0e0; border: 1px solid #ddd;'>")
                    html_parts.append(f"          <td colspan='4' style='padding: 8px; color: #c0392b; font-size: 0.85em;'><b>Error:</b> {html_lib.escape(error_msg)}</td>")
                    html_parts.append("        </tr>")
        
        html_parts.append("      </tbody>")
        html_parts.append("    </table>")
        html_parts.append("  </div>")
        html_parts.append("</div>")
    
    # Add JavaScript for accordion
    html_parts.extend([
        "",
        "<script>",
        "  function toggleAccordion(id) {",
        "    const element = document.getElementById(id);",
        "    const arrow = document.getElementById(id + '_arrow');",
        "    if (element.style.display === 'none') {",
        "      element.style.display = 'block';",
        "      arrow.textContent = '▼';",
        "    } else {",
        "      element.style.display = 'none';",
        "      arrow.textContent = '▶';",
        "    }",
        "  }",
        "</script>",
        "",
        "</body></html>",
    ])
    
    return "\n".join(html_parts)


# ---------------------------------------------------------------------------
# Coalition Data Export
# ---------------------------------------------------------------------------

def serialize_results(all_results, documents):
    """Convert analyse_rule results into a JSON-safe dict.
    
    Handles merged coalition keys (round_idx, mask_tuple) from analyse_rule
    and produces the same schema used by save_coalition_data.
    
    Returns:
        dict with "analysis_metadata" and "rules" keys, all JSON-serializable
    """
    export_data = {
        "analysis_metadata": {
            "timestamp": datetime.now().isoformat(),
            "total_rules": len(all_results),
            "total_documents": len(documents),
            "documents": [
                {
                    "id": doc["id"],
                    "type": doc.get("type", "unknown"),
                    "created": doc.get("created", ""),
                    "channel": doc.get("channel", ""),
                }
                for doc in documents
            ],
        },
        "rules": [],
    }
    
    doc_ids = [doc["id"] for doc in documents]
    
    for result in all_results:
        rule_entry = {
            "rule_id": result["rule_id"],
            "rule_text": result["rule_text"],
            "rule_status": result["rule_status"],
            "doc_ids": result["doc_ids"],
            "shap_values": [float(v) for v in result["shap_values"]],
            "coalitions": [],
        }
        
        # Convert coalition data
        coalitions_dict = result.get("coalitions", {})
        for key, coalition_info in coalitions_dict.items():
            # analyse_rule returns keys as (round_idx, mask_tuple)
            _round_idx, mask_tuple = _split_coalition_key(key)
            mask = list(mask_tuple)
            # Create human-readable description
            doc_names = [doc_ids[i] for i, included in enumerate(mask) if included]
            mask_description = ", ".join(doc_names) if doc_names else "(empty)"
            
            # Extract LLM confidence and metadata
            if isinstance(coalition_info, dict):
                llm_confidence = coalition_info.get("llm_confidence", 0.5)
                eval_index = coalition_info.get("index", -1)
                error_msg = coalition_info.get("error")
                coalition_round = coalition_info.get("round")
            else:
                # Backwards compatibility: if it's just a float (old format)
                llm_confidence = float(coalition_info)
                eval_index = -1
                error_msg = None
                coalition_round = None
            
            coalition_entry = {
                "mask": mask,
                "mask_description": mask_description,
                "llm_confidence": float(llm_confidence),
                "evaluation_index": eval_index,
            }
            
            if coalition_round is not None:
                coalition_entry["round"] = coalition_round
            # Only add error if it exists
            if error_msg:
                coalition_entry["error"] = error_msg
            
            rule_entry["coalitions"].append(coalition_entry)
        
        # Sort coalitions by LLM confidence (descending) for easier analysis
        rule_entry["coalitions"].sort(key=lambda x: x["llm_confidence"], reverse=True)
        
        export_data["rules"].append(rule_entry)
    
    return export_data


def serialize_shap_values(all_results, polycontext_id="polycontext", seed=None, timestamp=None):
    """Serialize SHAP results into the compact "shap_values" JSON format.
    
    Produces exactly the same structure as run_shap_batch.py output — one entry
    per rule with document -> SHAP value mapping (no verbose coalition data).
    
    Returns:
        {"polycontext_id": ..., "timestamp": ..., "seed": ...,
         "shap_analysis": [{"rule_id", "rule_text", "rule_status",
                            "shap_values": [{doc_id: value}, ...]}, ...]}
    """
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    shap_analysis = []
    for result in all_results:
        shap_analysis.append({
            "rule_id": result["rule_id"],
            "rule_text": result["rule_text"],
            "rule_status": result["rule_status"],
            "shap_values": [
                {doc_id: float(shap_val)}
                for doc_id, shap_val in zip(result["doc_ids"], result["shap_values"])
            ],
        })
    
    return {
        "polycontext_id": polycontext_id,
        "timestamp": timestamp,
        "seed": seed,
        "shap_analysis": shap_analysis,
    }


def save_coalition_data(all_results, documents, output_file):
    """
    Save detailed coalition data to JSON for research purposes.
    
    Format:
    {
      "analysis_metadata": {
        "timestamp": "...",
        "total_rules": N,
        "total_documents": N,
        "documents": [{"id": "...", "type": "..."}, ...]
      },
      "rules": [
        {
          "rule_id": "...",
          "rule_text": "...",
          "rule_status": "PASSED/FAILED/UNRESOLVABLE",
          "shap_values": [...],
          "coalitions": [
            {
              "mask": [0, 1, 0, 1, ...],
              "mask_description": "doc_1, doc_3",
              "llm_confidence": 0.75,
              "evaluation_index": 5,
              "error": null or "error message if occurred"
            },
            ...
          ]
        }
      ]
    }
    """
    export_data = serialize_results(all_results, documents)
    
    # Write JSON
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(export_data, f, indent=2, ensure_ascii=False)
    
    return output_file


# ---------------------------------------------------------------------------
# API Entry Point
# ---------------------------------------------------------------------------

def run_shap_analysis(polycontext, output_dir=None, deadline=None):
    """
    Run full SHAP matrix analysis on a polycontext dict (API entry point).
    
    This is the programmatic equivalent of main() — accepts a polycontext dict
    (as received by the FastAPI /polycontext endpoint) instead of a file path.
    Handles EXACT / ADAPTIVE / MONTE-CARLO sampling automatically based on the
    document count.
    
    Args:
        polycontext: Polycontext dict with claim/policy/contextDocuments/rules
        output_dir: Optional directory to persist the compact JSON (always) and
            HTML + coalition data (when SAVE_DOCUMENTS_GENERATE_HTML is enabled)
        deadline: Optional time.monotonic() deadline; checked between rules.
    
    Returns:
        Compact "shap_values" JSON dict (same schema as run_shap_batch output)
    """
    # Extract data from the dict
    documents, rules, claim_metadata = extract_polycontext(polycontext)
    
    if not rules:
        raise ValueError("Polycontext contains no rules to analyze")
    
    # Build API key pool
    keys = _load_api_keys()
    pool = RoundRobinKeyPool(keys, API_BASE_URL)
    
    print(f"Analyzing {len(rules)} rules across {len(documents)} documents")
    
    all_results = []
    for idx, rule in enumerate(rules, 1):
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("SHAP analysis exceeded the configured request timeout")
        print(f"\n[{idx}/{len(rules)}] {rule['id']}")
        result = analyse_rule(rule, documents, pool, claim_metadata, deadline=deadline)
        all_results.append(result)
    
    # Compact "shap_values" JSON (same format as run_shap_batch)
    input_name = (
        polycontext.get("id")
        or (polycontext.get("claim") or {}).get("claimId")
        or "polycontext"
    )
    input_name = re.sub(r"[^\w\-]", "_", str(input_name))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    export_data = serialize_shap_values(
        all_results,
        polycontext_id=input_name,
        seed=LLM_SEED,
        timestamp=timestamp,
    )
    
    # Optionally persist artifacts (mirrors run_shap_batch: compact JSON always,
    # HTML + coalitions only when SAVE_DOCUMENTS_GENERATE_HTML is enabled)
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Always write the compact SHAP values JSON
        json_shap_file = output_dir / f"shap_values_{input_name}_{timestamp}.json"
        with open(json_shap_file, "w", encoding="utf-8") as out:
            json.dump(export_data, out, indent=2, ensure_ascii=False)
        print(f"✓ SHAP values: {json_shap_file}")
        export_data["output_files"] = {"shap_values": str(json_shap_file)}
        
        if SAVE_DOCUMENTS_GENERATE_HTML:
            # Generate HTML table and document pages
            html_content = build_html_table(all_results, documents, rules, output_dir)
            html_file = output_dir / f"shap_matrix_{input_name}_{timestamp}.html"
            with open(html_file, "w", encoding="utf-8") as f:
                f.write(html_content)
            print(f"✓ HTML: {html_file}")
            
            # Export coalition data to JSON
            json_file = output_dir / f"shap_coalitions_{input_name}_{timestamp}.json"
            save_coalition_data(all_results, documents, json_file)
            print(f"✓ Coalition data: {json_file}")
            print("✓ Documents folder created")
            
            export_data["output_files"]["html"] = str(html_file)
            export_data["output_files"]["coalitions"] = str(json_file)
    
    return export_data


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="SHAP Matrix Analysis — Confidence-based rule evaluation"
    )
    parser.add_argument("input_json", help="Path to polycontext JSON file")
    parser.add_argument("--output-dir", default="shap_results",
                       help="Output directory for HTML file (default: shap_results)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Seed for LLM reproducibility (default: 42)")
    
    args = parser.parse_args()
    
    # Set LLM seed for reproducibility
    global LLM_SEED
    LLM_SEED = args.seed
    
    print("=" * 70)
    print("  SHAP MATRIX ANALYSIS — Confidence-Based Rule Evaluation")
    print("=" * 70)
    print(f"LLM Seed: {LLM_SEED}")
    
    # Load data
    print(f"Loading polycontext from: {args.input_json}")
    data = load_polycontext_data(args.input_json)
    documents, rules, claim_metadata = extract_polycontext(data)
    print(f"Loaded: {len(documents)} documents, {len(rules)} rules")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Use the polycontext id for filenames (same as run_shap_batch)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    input_name = re.sub(r"[^\w\-]", "_", str(data.get("id") or Path(args.input_json).stem))
    
    # Create API key pool
    keys = _load_api_keys()
    pool = RoundRobinKeyPool(keys, API_BASE_URL)
    
    # Calculate expected API calls with dynamic sampling
    n_docs = len(documents)
    
    if n_docs <= MONTE_CARLO_THRESHOLD:
        samples_per_rule = 2 ** n_docs
        sampling_strategy = "EXACT"
    elif n_docs <= 10:
        samples_per_rule = 2 * n_docs * n_docs
        sampling_strategy = "ADAPTIVE"
    else:
        samples_per_rule = MONTE_CARLO_COMBINATIONS
        sampling_strategy = "MONTE_CARLO"
    
    # The minimum applies to sampled strategies. EXACT enumerates all 2^N
    # subsets, which shap.KernelExplainer caps independently.
    if sampling_strategy != "EXACT":
        samples_per_rule = max(samples_per_rule, MIN_SAMPLES_PER_RULE)
    n_rounds = MONTE_CARLO_ROUNDS if sampling_strategy == "MONTE_CARLO" else 1
    if sampling_strategy == "EXACT":
        # The empty coalition is scored 0.5 without an LLM call.
        total_api_calls = len(rules) * max(samples_per_rule - 1, 0)
    else:
        total_api_calls = len(rules) * samples_per_rule * n_rounds
    
    print(f"\nAnalyzing {len(rules)} rules across {len(documents)} documents")
    print("Configuration (from shap_config.yaml):")
    print(f"  - Monte-Carlo threshold: {MONTE_CARLO_THRESHOLD} docs")
    print(f"  - Max combinations: {MONTE_CARLO_COMBINATIONS}")
    print(f"  - Rounds: {MONTE_CARLO_ROUNDS}")
    print(f"Sampling strategy: {sampling_strategy}")
    
    if sampling_strategy == "EXACT":
        print(f"  ✓ Document count ≤{MONTE_CARLO_THRESHOLD}: exact computation")
        print(f"    Coalitions: 2^{n_docs} = {samples_per_rule}")
    elif sampling_strategy == "ADAPTIVE":
        print(f"  ✓ Document count {MONTE_CARLO_THRESHOLD+1}-10: adaptive (formula)")
        print(f"    Combinations: 2 * {n_docs} * {n_docs} = {samples_per_rule}")
    elif sampling_strategy == "MONTE_CARLO":
        total_theoretical = 2 ** n_docs
        coverage_pct = (samples_per_rule / total_theoretical) * 100
        print("  ✓ Document count >10: Monte-Carlo sampling")
        print(f"    Theoretical coalitions: 2^{n_docs} ≈ {total_theoretical:.2e}")
        print(f"    Combinations per round: {samples_per_rule}")
        if n_rounds > 1:
            print(f"    Rounds: {n_rounds} (averaging SHAP values)")
        print(f"    Coverage: {coverage_pct:.6f}%")
        print(f"    Expected SHAP error: O(1/√{samples_per_rule}) ≈ ±{1.0/np.sqrt(samples_per_rule):.4f}")
    
    print(f"\nExpected total API calls: {total_api_calls}")
    if sampling_strategy == "EXACT":
        print("  (empty coalition is scored 0.5 without an LLM call)")
    
    # Record analysis metadata in telemetry
    if TELEMETRY_ENABLED:
        record_analysis_metadata(
            n_docs=n_docs,
            n_rules=len(rules),
            sampling_mode=sampling_strategy,
            n_samples=samples_per_rule,
        )
    
    # Analyze each rule
    all_results = []
    for idx, rule in enumerate(rules, 1):
        print(f"\n[{idx}/{len(rules)}] {rule['id']}")
        result = analyse_rule(rule, documents, pool, claim_metadata)
        all_results.append(result)
    
    # Compact SHAP values JSON (always saved — same format as run_shap_batch)
    shap_values_data = serialize_shap_values(
        all_results,
        polycontext_id=input_name,
        seed=LLM_SEED,
        timestamp=timestamp,
    )
    json_shap_filename = f"shap_values_{input_name}_{timestamp}.json"
    json_shap_file = output_dir / json_shap_filename
    with open(json_shap_file, "w", encoding="utf-8") as out:
        json.dump(shap_values_data, out, indent=2, ensure_ascii=False)
    print(f"✓ SHAP values: {json_shap_filename}")
    
    # HTML + coalition data only when configured (same as run_shap_batch)
    if SAVE_DOCUMENTS_GENERATE_HTML:
        print("\nGenerating HTML table and document pages...")
        html_content = build_html_table(all_results, documents, rules, output_dir)
        output_filename = f"shap_matrix_{input_name}_{timestamp}.html"
        output_file = output_dir / output_filename
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(html_content)
        print(f"✓ HTML: {output_filename}")
        
        json_output_filename = f"shap_coalitions_{input_name}_{timestamp}.json"
        json_output_file = output_dir / json_output_filename
        save_coalition_data(all_results, documents, json_output_file)
        print(f"✓ Coalition data: {json_output_filename}")
        print("✓ Documents folder created")
    
    if TELEMETRY_ENABLED:
        log_info(
            "SHAP analysis completed successfully",
            total_rules=len(rules),
            total_documents=n_docs,
            output_file=str(json_shap_file),
        )
    
    print("\n" + "=" * 70)
    print("  Done.")
    print("=" * 70)


if __name__ == "__main__":
    main()

"""
gcs_utils.py - Utilities for Google Cloud Storage
"""

import os
import json
from google.cloud import storage
from google.oauth2 import service_account
from typing import Optional

def get_storage_client(creds_input: Optional[str] = None):
    """
    Create a storage.Client. creds_input may be either:
    - a filesystem path to a service account JSON file, or
    - the full service account JSON string (copied into an env var).

    If creds_input is None, falls back to default ADC/ambient credentials.
    """
    if not creds_input:
        creds_input = os.environ.get("GCP_CREDENTIALS") or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")

    if creds_input:
        # If it's a path to a file, prefer that.
        if os.path.isfile(creds_input):
            creds = service_account.Credentials.from_service_account_file(creds_input)
            return storage.Client(credentials=creds, project=os.environ.get("GCP_PROJECT"))

        # Otherwise, try to treat it as a JSON string containing the service account.
        try:
            info = json.loads(creds_input)
            creds = service_account.Credentials.from_service_account_info(info)
            return storage.Client(credentials=creds, project=os.environ.get("GCP_PROJECT"))
        except Exception:
            # Re-raise a helpful error so callers can surface it to users.
            raise FileNotFoundError(f"Provided credentials input is neither a file path nor a valid service-account JSON.")

    # No explicit credentials provided: rely on ADC / environment / metadata.
    return storage.Client()

def upload_file_to_gcs(local_path: str, bucket_name: str, dest_blob_name: str, creds_path: Optional[str] = None) -> str:
    """
    Upload a local file to GCS and return the gs:// path.
    creds_path is used to get the storage client.
    """
    client = get_storage_client(creds_path)
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(dest_blob_name)
    blob.upload_from_filename(local_path)
    # Return gs:// path
    return f"gs://{bucket_name}/{dest_blob_name}"
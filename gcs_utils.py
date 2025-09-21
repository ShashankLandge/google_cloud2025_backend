"""
GCS helpers to upload files and generate gs:// path.
"""
import os
import json
from google.cloud import storage
from google.oauth2 import service_account
from typing import Tuple

def get_storage_client(creds_input: str = None):
    """
    Create a storage.Client. creds_input may be either:
    - a filesystem path to a service account JSON file, or
    - the full service account JSON string (copied into an env var).

    If creds_input is None, falls back to default ADC/ambient credentials.
    """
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

def upload_file_to_gcs(local_path: str, bucket_name: str, dest_blob_name: str, creds_path: str = None) -> str:
    """
    Upload a local file to GCS and return the gs:// path.

    creds_path is intentionally named for backwards-compatibility but may be:
    - a filesystem path to the JSON key file, or
    - the full JSON string of the key (as copied into an env var).
    """
    client = get_storage_client(creds_path)
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(dest_blob_name)
    blob.upload_from_filename(local_path)
    # Return gs:// path
    return f"gs://{bucket_name}/{dest_blob_name}"

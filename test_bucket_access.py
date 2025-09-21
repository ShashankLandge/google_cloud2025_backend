from google.oauth2 import service_account
from google.cloud import storage
import os, sys, traceback
from dotenv import load_dotenv  # Importing the dotenv function

# Load environment variables from the .env file
load_dotenv()

creds_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
project = os.environ.get("GCP_PROJECT")
bucket = os.environ.get("STAGING_BUCKET", "").replace("gs://","").strip("/")

print("Using credentials:", creds_path)
print("Project:", project)
print("Bucket:", bucket)

try:
    creds = service_account.Credentials.from_service_account_file(creds_path)
    client = storage.Client(credentials=creds, project=project)
    b = client.bucket(bucket)
    print("bucket.exists():", b.exists())
    blobs = list(client.list_blobs(bucket, max_results=5))
    print("Blobs (up to 5):", [bb.name for bb in blobs])
except Exception as e:
    traceback.print_exc()
    sys.exit(1)

import requests

url = "http://127.0.0.1:8000/summarize"
data = {
    "doc_id": "0cc64430-25e0-40a1-b758-17f2d1c592a2",
    "display_name": "legal_doc_corpus"
}

response = requests.post(url, json=data)
print(response.json())

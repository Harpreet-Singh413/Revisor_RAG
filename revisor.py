import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
from groq import Groq
import json


# Load variables from .env
load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


#create collection 

client = QdrantClient(
    url = QDRANT_URL,
    api_key = QDRANT_API_KEY
)

print("connected to qdrant")


collection_name = "dsa_Kb"
embedding_size = 384

if client.collection_exists(collection_name):
    print("deleting the collection which already exists")
    client.delete_collection(collection_name)


client.create_collection(
    collection_name = collection_name,
    vectors_config = VectorParams(size = embedding_size , distance = Distance.COSINE),
)

print("created collection named : " , collection_name)


# load knowledge from file



data = []

with open("data/transcripts.jsonl", "r", encoding="utf-8") as file:
    for line in file:
        data.append(json.loads(line))

print("Total chunks:", len(data))
print(data[0])


#create embeddings 
documents = [item["text"] for item in data]
metadata = [item["metadata"] for item in data]

em_model = SentenceTransformer("all-MiniLM-L6-v2")

v1_doc = em_model.encode(documents)


print("Generated embeddings of kb of size : " , len(v1_doc))


#create qdrant points

points = []

for i , embeddings in enumerate(v1_doc):
    point = PointStruct(
        id = i + 1,
        vector = embeddings.tolist(),
        payload = {
            "text": documents[i],
            "video_title": metadata[i]["video_title"],
            "video_url": metadata[i]["video_url"],
            "start_time": metadata[i]["start_time"],
            "end_time": metadata[i]["end_time"],
        }
    )
    points.append(point)


#upload to qdrant:


client.upsert(
    collection_name = collection_name,
    points = points
)

print("uploaded to qdrant....")


# search in qdrant:

def search(query , k):
    v_query = em_model.encode(query)

    results = client.query_points(
        collection_name = collection_name , 
        query = v_query,
        limit = k,
        with_payload = True
    ).points

    return results



#test search 

query = "what are vectors?"

results = search(query , 2)

for result in results:
    print("score : " , result.score)
    print("line : " , result.payload["text"])



# integrate llm:

my_api_key = os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("API error occurred!!")

groq_client = Groq(api_key = my_api_key)

groq_model = "openai/gpt-oss-120b"


def ask_llm(query , context):
    sys_prompt = f"""Answer in one line only about the particular topic and respond with the timestamp and video link... strictly acc to the context : {context} , do not invent any information or hallucinate"""
    sys_msg = {"role" : "system" , "content" : sys_prompt}
    user_msg = {"role" : "user" , "content" : query}
    messages = [sys_msg , user_msg]
    res = groq_client.chat.completions.create(model = groq_model , messages = messages)
    ans = res.choices[0].message.content
    return ans


query = "time complexity"
v_query = em_model.encode(query)
results = search(query , 3)

context = ""

for i, result in enumerate(results):
    payload = result.payload

    context += f"""
    Chunk {i+1}:
    Video: {payload['video_title']}
    Timestamp: {payload['start_time']}
    Transcript: {payload['text']}
    YouTube Link: {payload['video_url']}

    """
print(context)
print(ask_llm(query , context))
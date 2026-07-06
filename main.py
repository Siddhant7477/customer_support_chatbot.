import os
from dotenv import load_dotenv
from fastapi import FastAPI, Request, Query
from fastapi.responses import PlainTextResponse
import httpx
from rag_engine import get_chain

load_dotenv()

app = FastAPI()
chain = get_chain()  # loads once on startup

VERIFY_TOKEN = os.getenv("WA_VERIFY_TOKEN")
WA_TOKEN = os.getenv("WA_ACCESS_TOKEN")

@app.get("/webhook")
def verify(
    hub_mode: str = Query(None, alias="hub.mode"),
    hub_token: str = Query(None, alias="hub.verify_token"),
    hub_challenge: str = Query(None, alias="hub.challenge")
):
    if hub_token == VERIFY_TOKEN:
        return PlainTextResponse(hub_challenge)
    return PlainTextResponse("Forbidden", status_code=403)

@app.post("/webhook")
async def receive_message(req: Request):
    body = await req.json()
    try:
        entry = body["entry"][0]["changes"][0]["value"]
        msg = entry["messages"][0]
        phone = msg["from"]
        text = msg["text"]["body"]
        phone_number_id = entry["metadata"]["phone_number_id"]

    except (KeyError, IndexError):
        return {"status": "ignored"}

    answer = chain.invoke(text)
    print("RAG ANSWER:", answer)  # confirms chain actually returns something
    await send_whatsapp(phone_number_id, phone, answer)

async def send_whatsapp(phone_number_id: str, to: str, message: str):
    url = f"https://graph.facebook.com/v19.0/{phone_number_id}/messages"
    headers = {"Authorization": f"Bearer {WA_TOKEN}"}
    payload = {
        "messaging_product": "whatsapp",
        "to": to,
        "type": "text",
        "text": {"body": message}
    }
    async with httpx.AsyncClient() as client:
        resp = await client.post(url, json=payload, headers=headers)
        print("SEND STATUS:", resp.status_code, resp.text)  # add this
import os
import json
from dotenv import load_dotenv
from fastapi import FastAPI, Request, Query
from fastapi.responses import PlainTextResponse
import httpx
from groq import Groq
from rag_engine import get_chain
from datetime import datetime
import re
import asyncpg

load_dotenv()

app = FastAPI()
chain = get_chain()  # loads once on startup

db_pool = None
processed_message_ids = set()  # dedup guard against WhatsApp webhook retries

VERIFY_TOKEN = os.getenv("WA_VERIFY_TOKEN")
WA_TOKEN = os.getenv("WA_ACCESS_TOKEN")
N8N_WEBHOOK_SECRET = os.getenv("N8N_WEBHOOK_SECRET")

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "check_availability",
            "description": "Check open appointment slots on a given date",
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {"type": "string", "description": "Date in YYYY-MM-DD format"},
                    "service": {"type": "string", "description": "Type of dental service requested"}
                },
                "required": ["date"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "book_appointment",
            "description": "Book a confirmed appointment slot for the patient. Only call this AFTER check_availability confirms the slot is free and the patient has confirmed they want it.",
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {"type": "string"},
                    "time": {"type": "string", "description": "Time in HH:MM 24-hour format"},
                    "patient_name": {"type": "string"},
                    "service": {"type": "string"}
                },
                "required": ["date", "time", "patient_name"]
            }
        }
    }
]


@app.on_event("startup")
async def startup():
    global db_pool
    db_pool = await asyncpg.create_pool(os.getenv("DATABASE_URL"))


async def get_tenant_by_phone_number_id(phone_number_id: str):
    async with db_pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT * FROM tenants WHERE phone_number_id=$1", phone_number_id
        )
        return dict(row) if row else None


async def get_or_create_patient(tenant_id: str, phone: str):
    async with db_pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT id FROM patients WHERE tenant_id=$1 AND phone=$2", tenant_id, phone
        )
        if row:
            return row["id"]
        row = await conn.fetchrow(
            "INSERT INTO patients (tenant_id, phone) VALUES ($1,$2) RETURNING id",
            tenant_id, phone
        )
        return row["id"]


async def get_recent_history(patient_id: int, limit: int = 10):
    async with db_pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT role, message FROM conversations WHERE patient_id=$1 "
            "ORDER BY created_at DESC LIMIT $2", patient_id, limit
        )
        return [{"role": r["role"], "content": r["message"]} for r in reversed(rows)]


async def log_message(patient_id: int, role: str, message: str):
    async with db_pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO conversations (patient_id, role, message) VALUES ($1,$2,$3)",
            patient_id, role, message
        )


async def call_n8n_webhook(tool_name: str, args: dict, phone: str, tenant_id: str, webhook_urls: dict):
    args["tenant_id"] = tenant_id
    args["phone"] = phone
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            webhook_urls[tool_name],
            json=args,
            headers={"X-Webhook-Secret": N8N_WEBHOOK_SECRET}
        )
        print("N8N STATUS:", resp.status_code)
        print("N8N RAW RESPONSE:", resp.text)
        try:
            return resp.json()
        except Exception:
            return {"status": "error", "message": "n8n webhook did not return valid JSON"}


def sanitize_reply(text: str) -> str:
    if text is None:
        return "Sorry, could you repeat that?"
    cleaned = re.sub(r'<function=.*?</function>', '', text, flags=re.DOTALL)
    cleaned = re.sub(r'\{"name":\s*"[a-z_]+".*?\}', '', cleaned, flags=re.DOTALL)
    return cleaned.strip() or "Let me help you with that — could you confirm the details again?"


@app.get("/webhook")
def verify(
    hub_mode: str = Query(default=None, alias="hub.mode"),
    hub_token: str = Query(default=None, alias="hub.verify_token"),
    hub_challenge: str = Query(default=None, alias="hub.challenge")
):
    if hub_token == VERIFY_TOKEN:
        return PlainTextResponse(hub_challenge)
    return PlainTextResponse(content="Forbidden", status_code=403)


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

    # Deduplicate — Meta retries webhooks if we take too long to respond
    message_id = msg.get("id")
    if message_id in processed_message_ids:
        return {"status": "duplicate_ignored"}
    processed_message_ids.add(message_id)

    # Resolve which clinic this message belongs to
    tenant = await get_tenant_by_phone_number_id(phone_number_id)
    if tenant is None:
        print(f"UNKNOWN PHONE_NUMBER_ID: {phone_number_id}")
        return {"status": "unknown_tenant"}

    webhook_urls = {
        "check_availability": tenant["n8n_check_availability_url"],
        "book_appointment": tenant["n8n_book_appointment_url"],
    }

    patient_id = await get_or_create_patient(tenant["tenant_id"], phone)
    history = await get_recent_history(patient_id)

    today_str = datetime.now().strftime("%Y-%m-%d")

    system_prompt = (
        f"You are {tenant['clinic_name']}'s WhatsApp receptionist. Today's date is {today_str}. "
        "If the patient wants to book/check/reschedule an appointment, use the tools provided. "
        "Always call check_availability BEFORE book_appointment — never book blind. "
        "NEVER call book_appointment without a real patient_name provided by the patient in this conversation. "
        "If patient_name, date, or time is missing, ASK the patient for it directly — do not guess, "
        "do not use placeholder values like 'null' or 'unknown'. "
        "NEVER output text resembling a function call, such as <function=...> or {\"name\": ...}. "
        "If you need to call a tool, use the proper tool-calling mechanism only, never as visible text. "
        "Your replies must always be natural WhatsApp messages, never code or JSON. "
        "Only confirm a booking after book_appointment has actually returned a confirmed status — "
        "do not tell the patient their appointment is booked before that. "
        "For general questions (hours, pricing, services), answer directly and specifically using the clinic information available — "
        "do not tell the patient to call the clinic unless you truly have no relevant information to share."
    )

    messages = [{"role": "system", "content": system_prompt}] + history + [{"role": "user", "content": text}]

    MAX_TOOL_ITERATIONS = 3
    answer = None

    for _ in range(MAX_TOOL_ITERATIONS):
        groq_resp = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0.2
        )
        reply_msg = groq_resp.choices[0].message

        if not reply_msg.tool_calls:
            answer = reply_msg.content
            break

        call = reply_msg.tool_calls[0]
        tool_name = call.function.name
        args = json.loads(call.function.arguments)

        if tool_name == "book_appointment":
            required = ["date", "time", "patient_name"]
            missing_or_invalid = [
                f for f in required
                if not args.get(f) or str(args.get(f)).lower() in ("null", "none", "")
            ]
            if missing_or_invalid:
                answer = f"Could you please share your {', '.join(missing_or_invalid)} so I can confirm the booking?"
                break

        print(f"TOOL CALL: {tool_name}", args)
        tool_result = await call_n8n_webhook(tool_name, args, phone, tenant["tenant_id"], webhook_urls)
        print("N8N RESULT:", tool_result)

        messages.append({"role": "assistant", "content": reply_msg.content, "tool_calls": [call]})
        messages.append({
            "role": "tool",
            "tool_call_id": call.id,
            "content": json.dumps(tool_result)
        })
    else:
        answer = "Sorry, I'm having trouble completing that request. Could you try again?"

    if answer is None:
        answer = chain.invoke(text)

    answer = sanitize_reply(answer)
    print("FINAL ANSWER:", answer)

    await log_message(patient_id, "user", text)
    await log_message(patient_id, "assistant", answer)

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
        print("SEND STATUS:", resp.status_code, resp.text)
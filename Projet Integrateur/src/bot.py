"""Telegram privé, sans transmission des clés dans les messages."""
import base64
import json
import os

import httpx
from telegram.ext import Application, MessageHandler, filters

HELP = """/ask question
/analyze question en légende de photo
/history P-001
/tickets P-001
/create_ticket P-001 | titre | description
/approve identifiant
/cancel identifiant"""


async def handle(update, context):
    msg = update.effective_message
    if update.effective_chat.type != "private" or not update.effective_user:
        return
    key = json.loads(os.environ["TELEGRAM_KEYS"]).get(str(update.effective_user.id))
    if not key:
        await msg.reply_text("Compte non associé.")
        return
    cmd, _, arg = (msg.text or msg.caption or "").partition(" ")
    cmd = cmd.split("@")[0].lstrip("/")
    path = "/operations"
    try:
        if cmd in ("ask","analyze"):
            path = "/ask"
            payload = {"question":arg or "Quel équipement est visible ?"}
            if cmd == "analyze":
                if not msg.photo or (msg.photo[-1].file_size or 0)>6000000:
                    await msg.reply_text("Joignez une photo de moins de 6 Mo.")
                    return
                file = await msg.photo[-1].get_file()
                payload["photo"] = base64.b64encode(await file.download_as_bytearray()).decode()
        elif cmd in ("history","tickets"):
            payload = dict(action=cmd,equipment_id=arg)
        elif cmd == "create_ticket":
            eq,title,desc = arg.split("|",2)
            payload = dict(action="draft",equipment_id=eq,title=title,description=desc)
        elif cmd in ("approve","cancel"):
            payload = dict(action=cmd,ref=arg)
        else:
            await msg.reply_text(HELP)
            return
        async with httpx.AsyncClient(timeout=300) as client:
            response = await client.post(os.getenv("API_URL","http://127.0.0.1:8000")+path,
                json=payload,headers={"Authorization":"Bearer "+key})
            response.raise_for_status()
        result = response.json()
        if path == "/ask":
            text = "\n".join([result["answer"],result["uncertainty"],result["clarification"],
                              *[f"{c['document']} ({c['version']}) p. {c['page']}" for c in result["citations"]]])
        else:
            text = json.dumps(result,ensure_ascii=False,indent=2)
            if cmd == "create_ticket":
                text += f"\nVérifiez puis /approve {result['id']} ou /cancel {result['id']}"
        for start in range(0,len(text),3500):
            await msg.reply_text(text[start:start+3500])
    except (ValueError,httpx.HTTPError):
        await msg.reply_text("Demande refusée ou indisponible.\n"+HELP)


if __name__ == "__main__":
    bot = Application.builder().token(os.environ["TELEGRAM_TOKEN"]).build()
    bot.add_handler(MessageHandler(filters.TEXT | filters.PHOTO,handle))
    bot.run_polling()

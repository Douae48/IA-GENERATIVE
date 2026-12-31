import os
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch
from src.bot import handle


class Telegram(IsolatedAsyncioTestCase):
    async def test_private_binding(self):
        update = MagicMock()
        update.effective_user.id = 17
        update.effective_message.reply_text = AsyncMock()
        update.effective_message.text = "/history P-001"
        update.effective_chat.type = "private"
        with patch.dict(os.environ, TELEGRAM_KEYS='{"17":"personal"}'), patch("src.bot.httpx.AsyncClient") as client:
            post = client.return_value.__aenter__.return_value.post
            post.return_value = MagicMock()
            post.return_value.json.return_value = {"items":[]}
            await handle(update,None)
            self.assertEqual(post.call_args.kwargs["headers"]["Authorization"],"Bearer personal")
            self.assertEqual(post.call_args.kwargs["json"],dict(action="history",equipment_id="P-001"))
            update.effective_user.id = 18
            await handle(update,None)
            update.effective_message.reply_text.assert_called_with("Compte non associé.")
            update.effective_chat.type = "group"
            await handle(update,None)
            self.assertEqual(post.await_count,1)
"""Perspėjimai (R12, R14, R17, R18, R19).

* Telegram (pagrindinis) ir SMTP el. paštas (atsarginis) – paslaptys tik iš aplinkos kintamųjų (R17).
* Žinučių dažnio ribojimas (R12, R18): ne dažniau kaip 1 žinutė per `min_interval_s` ir ne daugiau kaip `per_minute_cap`
  per minutę; tam pačiam serveriui – pakartotinis perspėjimas tik po `host_cooldown_s`. Nusiųsti nepavykę dėl ribų
  perspėjimai sumuojami ir paminimi kitoje žinutėje (mažina „alert fatigue“).
* Žinutėse URL defanginamas ir be užklausos parametrų (R16, R19)."""
import json, logging, os, smtplib, threading, time, urllib.request
from collections import deque
from email.message import EmailMessage
from urllib.parse import urlsplit

from .urlutil import defang

log = logging.getLogger("phishdrift.alerts")

def format_message(url: str, prob: float, threshold: float, suppressed: int = 0) -> str:
    text = f"Įtartinas URL\n{defang(url)}\nTikimybė: {prob:.3f} (slenkstis {threshold:.3f})"
    if suppressed:
        text += f"\n(+{suppressed} perspėjimų nebuvo išsiųsta dėl dažnio ribos)"
    return text

class TelegramChannel:
    name = "telegram"
    def __init__(self, token: str, chat_id: str, opener=urllib.request.urlopen, timeout: int = 15):
        self._token, self._chat, self._open, self._timeout = token, chat_id, opener, timeout
    def send(self, text: str) -> None:
        body = json.dumps({"chat_id": self._chat, "text": text, "disable_web_page_preview": True}).encode()
        req = urllib.request.Request(f"https://api.telegram.org/bot{self._token}/sendMessage", data=body,
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            self._open(req, timeout=self._timeout).close()
        except Exception as e:  # noqa: BLE001  žetonas yra URL dalis – neleidžiame jam patekti į žurnalą (R17)
            raise RuntimeError(str(e).replace(self._token, "***")) from None

class EmailChannel:
    name = "email"
    def __init__(self, host, port, user, password, to, sender=None, smtp_factory=smtplib.SMTP):
        self._a = (host, port, user, password, to, sender or user)
        self._factory = smtp_factory
    def send(self, text: str) -> None:
        host, port, user, password, to, sender = self._a
        msg = EmailMessage(); msg["Subject"] = "phishdrift: įtartinas URL"; msg["From"] = sender; msg["To"] = to
        msg.set_content(text)
        with self._factory(host, port, timeout=20) as s:
            s.starttls(); s.login(user, password); s.send_message(msg)

def channels_from_env(env=os.environ) -> list:
    ch = []
    if env.get("TELEGRAM_BOT_TOKEN") and env.get("TELEGRAM_CHAT_ID"):
        ch.append(TelegramChannel(env["TELEGRAM_BOT_TOKEN"], env["TELEGRAM_CHAT_ID"]))
    user, pw = env.get("SMTP_USER"), (env.get("SMTP_PASSWORD") or "").replace(" ", "")   # Gmail programos slaptažodis rodomas su tarpais
    host = env.get("SMTP_HOST") or ("smtp.gmail.com" if user and user.lower().endswith(("@gmail.com", "@googlemail.com")) else None)
    to = env.get("ALERT_EMAIL_TO") or user                       # numatyta: siųsti pačiam sau
    if user and pw and host and to:
        ch.append(EmailChannel(host, int(env.get("SMTP_PORT", "587")), user, pw, to))
    return ch

class Alerter:
    def __init__(self, channels=None, min_interval_s=1.1, per_minute_cap=20, host_cooldown_s=3600, clock=time.monotonic):
        self.channels = list(channels or [])
        self.min_interval_s, self.cap, self.cooldown, self.clock = min_interval_s, per_minute_cap, host_cooldown_s, clock
        self._last = None; self._sent = deque(); self._hosts = {}; self._suppressed = 0
        self._lock = threading.Lock()

    def notify(self, url: str, prob: float, threshold: float) -> str:
        """Grąžina: sent | deduped | rate_limited | disabled | error."""
        if not self.channels:
            return "disabled"
        host = urlsplit(url).hostname or url
        with self._lock:
            now = self.clock()
            if host in self._hosts and now - self._hosts[host] < self.cooldown:
                return "deduped"
            while self._sent and now - self._sent[0] >= 60:
                self._sent.popleft()
            if (self._last is not None and now - self._last < self.min_interval_s) or len(self._sent) >= self.cap:
                self._suppressed += 1
                return "rate_limited"
            text = format_message(url, prob, threshold, self._suppressed)
            ok = False
            for ch in self.channels:
                try:
                    ch.send(text); ok = True
                    break  # pakanka vieno veikiančio kanalo (el. paštas – atsarginis)
                except Exception as e:  # noqa: BLE001
                    log.error("perspėjimo kanalas %s nepavyko: %s", ch.name, e)
            if not ok:
                return "error"
            self._last = now; self._sent.append(now); self._hosts[host] = now; self._suppressed = 0
            return "sent"

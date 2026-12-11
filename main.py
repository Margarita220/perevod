import os
import io
import csv
import re
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel
from openai import OpenAI
from pypinyin import pinyin, Style
import edge_tts

app = FastAPI(title="Маргарита Переводчик ИИП")

API_KEY = os.getenv("PROXY_API_KEY", "")
BASE_URL = "https://api." + "proxyapi.ru/v1"

PRO_KEYS = {
    "DEMO-PRO-2026": "dictionary.csv"
}

client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=45.0)

def load_dictionary(filename: str) -> str:
    if not filename or not os.path.exists(filename):
        filename = "dictionary.csv"
    if not os.path.exists(filename):
        return ""
    pairs = []
    try:
        with open(filename, mode="r", encoding="utf-8-sig") as f:
            sample = f.read(1024)
            f.seek(0)
            delimiter = ";" if ";" in sample else ","
            reader = csv.reader(f, delimiter=delimiter)
            for row in reader:
                if len(row) >= 2:
                    src = row[0].strip()
                    dst = row[1].strip()
                    if src and dst and src.lower() not in ("китайский", "chinese", "source", "term"):
                        pairs.append(f"{src} -> {dst}")
    except Exception:
        return ""
    return "\n".join(pairs)

def add_pinyin_to_chinese(text: str) -> str:
    lines = text.split("\n")
    result_lines = []
    for line in lines:
        if re.search(r"[\u4e00-\u9fff]", line):
            py_list = pinyin(line, style=Style.TONE, heteronym=False)
            py_str = " ".join([item[0] for item in py_list]).strip()
            result_lines.append(f"{line}\n({py_str})")
        else:
            result_lines.append(line)
    return "\n".join(result_lines)

class TranslateRequest(BaseModel):
    text: str
    direction: str
    pro_key: str = ""

class TTSRequest(BaseModel):
    text: str

@app.post("/api/translate")
async def translate_text(req: TranslateRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Пустой текст")

    is_pro = req.pro_key.strip() in PRO_KEYS
    if not is_pro and len(text) > 3000:
        raise HTTPException(status_code=400, detail="Превышен лимит 3000 знаков для бесплатного тарифа")

    dict_file = PRO_KEYS.get(req.pro_key.strip(), "dictionary.csv")
    dict_text = load_dictionary(dict_file)

    target_lang = "русский" if req.direction == "zh-ru" else "китайский (упрощённый)"
    dict_block = f"\nИспользуй этот словарь терминов при переводе:\n{dict_text}\n" if dict_text else ""

    system_prompt = (
        f"Ты — профессиональный переводчик-китаист. Переведи текст на {target_lang} язык. "
        f"Выдавай только готовый перевод без комментариев и без пиньиня."
        f"{dict_block}"
    )

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text}
            ],
            temperature=0.2,
            max_tokens=2000
        )
        translated = response.choices[0].message.content.strip()
        if req.direction == "ru-zh":
            translated = add_pinyin_to_chinese(translated)
        return {"translation": translated}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/tts")
async def text_to_speech(req: TTSRequest):
    clean_text = re.sub(r"\([^)]*\)", "", req.text).strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="Нет текста для озвучки")
    communicate = edge_tts.Communicate(clean_text, "zh-CN-XiaoxiaoNeural")
    mp3_fp = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            mp3_fp.write(chunk["data"])
    return Response(content=mp3_fp.getvalue(), media_type="audio/mpeg")

@app.get("/manifest.json")
async def manifest():
    return {
        "name": "Маргарита Переводчик ИИП",
        "short_name": "Переводчик ИИ",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#ffffff",
        "theme_color": "#1976d2",
        "orientation": "portrait",
        "icons": [
            {"src": "/icon-v3-192.png", "sizes": "192x192", "type": "image/png"},
            {"src": "/icon-v3-512.png", "sizes": "512x512", "type": "image/png"}
        ]
    }

def generate_svg_icon(size: int) -> str:
    return f'''<svg xmlns="http://w3.org" width="{size}" height="{size}" viewBox="0 0 512 512">
  <rect width="512" height="512" rx="112" fill="#1976d2"/>
  <text x="50%" y="54%" dominant-baseline="middle" text-anchor="middle" fill="#ffffff" font-family="sans-serif" font-size="290" font-weight="bold">中</text>
</svg>'''

@app.get("/icon-v3-192.png")
async def icon_192():
    return Response(content=generate_svg_icon(192), media_type="image/svg+xml")

@app.get("/icon-v3-512.png")
async def icon_512():
    return Response(content=generate_svg_icon(512), media_type="image/svg+xml")

@app.get("/.well-known/assetlinks.json")
async def assetlinks():
    return [
        {
            "relation": ["delegate_permission/common.handle_all_urls"],
            "target": {
                "namespace": "android_app",
                "package_name": "com.onrender.perevod_1.twa",
                "sha256_cert_fingerprints": [
                    "A9:93:4D:98:79:43:06:A9:B6:78:EB:69:A9:0B:1E:32:FF:5B:42:28:FB:8A:B3:7E:21:7F:83:72:67:D8:D1:5B"
                ]
            }
        }
    ]
FULL_HTML = """<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
  <title>Маргарита Переводчик ИИП</title>
  <link rel="manifest" href="/manifest.json">
  <meta name="theme-color" content="#1976d2">
  <style>
    * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    body { margin: 0; background: #f4f6f9; color: #1f2937; display: flex; justify-content: center; padding: 14px; }
    .card { background: #fff; width: 100%; max-width: 520px; border-radius: 22px; padding: 20px; box-shadow: 0 8px 28px rgba(0,0,0,0.06); }
    h1 { text-align: center; font-size: 21px; margin: 0 0 14px; color: #111827; }
    .tabs { display: flex; background: #f1f5f9; border-radius: 14px; padding: 4px; margin-bottom: 16px; gap: 4px; }
    .tab { flex: 1; text-align: center; padding: 8px 4px; border-radius: 10px; font-size: 13px; font-weight: 600; cursor: pointer; color: #64748b; border: none; background: transparent; }
    .tab.active { background: #fff; color: #111827; box-shadow: 0 2px 6px rgba(0,0,0,0.06); }
    .section { display: none; }
    .section.active { display: block; }
    .dir-wrap { display: flex; justify-content: center; margin-bottom: 14px; }
    .dir-btn { background: #e0f2fe; color: #0369a1; border: none; padding: 9px 18px; border-radius: 14px; font-weight: 600; font-size: 14px; cursor: pointer; }
    textarea { width: 100%; min-height: 115px; border: 1.5px solid #cbd5e1; border-radius: 16px; padding: 14px; font-size: 16px; resize: vertical; outline: none; }
    textarea:focus { border-color: #3b82f6; }
    .counter { text-align: right; font-size: 12px; color: #64748b; margin: 4px 4px 12px; }
    .actions { display: flex; justify-content: center; align-items: center; gap: 12px; margin-bottom: 14px; }
    .btn-translate { background: #fde047; color: #111827; border: none; padding: 13px 26px; border-radius: 24px; font-size: 16px; font-weight: 700; cursor: pointer; box-shadow: 0 4px 12px rgba(250,204,21,0.35); }
    .btn-mic { width: 48px; height: 48px; border-radius: 50%; border: none; background: #f87171; color: #fff; font-size: 20px; cursor: pointer; box-shadow: 0 4px 12px rgba(248,113,113,0.35); }
    .btn-mic.recording { background: #dc2626; animation: pulse 1s infinite; }
    @keyframes pulse { 0% { transform: scale(1); } 50% { transform: scale(1.08); } 100% { transform: scale(1); } }
    .status { text-align: center; font-size: 13px; min-height: 18px; margin-bottom: 8px; color: #0369a1; }
    .output { width: 100%; min-height: 115px; border: 1.5px solid #e2e8f0; background: #f8fafc; border-radius: 16px; padding: 14px; font-size: 16px; white-space: pre-wrap; margin-bottom: 12px; }
    .audio-row { display: flex; justify-content: center; gap: 10px; margin-bottom: 10px; flex-wrap: wrap; }
    .btn-sec { background: #f1f5f9; color: #334155; border: none; padding: 9px 15px; border-radius: 12px; font-size: 13px; font-weight: 600; cursor: pointer; }
    .copy-row { display: flex; justify-content: center; }
    .info-box { background: #f8fafc; border-radius: 14px; padding: 14px; font-size: 14px; line-height: 1.5; margin-bottom: 12px; border: 1px solid #e2e8f0; }
    input[type="text"] { width: 100%; padding: 12px; border: 1.5px solid #cbd5e1; border-radius: 12px; font-size: 15px; margin-bottom: 10px; }
  </style>
</head>
<body>
<div class="card">
  <h1>Маргарита Переводчик ИИП</h1>
  <div class="tabs">
    <button class="tab active" onclick="switchTab('main', this)">Переводчик</button>
    <button class="tab" onclick="switchTab('tariffs', this)">Тарифы</button>
    <button class="tab" onclick="switchTab('pro', this)">PRO-ключ</button>
    <button class="tab" onclick="switchTab('reviews', this)">Отзывы</button>
  </div>

  <div id="sec-main" class="section active">
    <div class="dir-wrap">
      <button id="dirBtn" class="dir-btn" onclick="toggleDirection()">⇄ Китайский ⇄ Русский</button>
    </div>
    <textarea id="srcText" placeholder="Введите китайский текст (до 3000 знаков)..." oninput="updateCounter()"></textarea>
    <div id="charCounter" class="counter">0/3000</div>

    <div class="actions">
      <button class="btn-translate" onclick="doTranslate()">文A Перевести</button>
      <button id="micBtn" class="btn-mic" onclick="toggleMic()" title="Голосовой ввод">🎤</button>
    </div>

    <div id="statusEl" class="status"></div>
    <div id="dstText" class="output">Результат перевода...</div>

    <div class="audio-row">
      <button class="btn-sec" onclick="speakText('src')">🔊 Озвучить оригинал</button>
      <button class="btn-sec" onclick="speakText('dst')">🔊 Озвучить перевод</button>
    </div>
    <div class="copy-row">
      <button class="btn-sec" onclick="copyResult()">📋 Скопировать</button>
    </div>
  </div>

  <div id="sec-tariffs" class="section">
    <div class="info-box">
      <b>Базовый тариф (Бесплатно):</b><br>
      • До 3 000 знаков за один запрос<br>
      • Встроенный словарь ВЭД, чэнъюев и сленга<br>
      • Голосовой ввод и озвучка
    </div>
    <div class="info-box">
      <b>Тариф «Бизнес» (4 900 ₽/мес):</b><br>
      • Безлимит по объёму текста<br>
      • Подключение персонального CSV-словаря вашей компании по PRO-ключу<br>
      • Заявки: <b>volkova.margo201@gmail.com</b>
    </div>
  </div>

  <div id="sec-pro" class="section">
    <div class="info-box">
      Введите персональный PRO-ключ для снятия лимита 3 000 знаков и подключения корпоративного словаря (тестовый ключ: <b>DEMO-PRO-2026</b>).
    </div>
    <input type="text" id="proKeyInput" placeholder="Введите PRO-ключ...">
    <button class="btn-translate" style="width:100%" onclick="saveProKey()">Активировать ключ</button>
    <div id="proStatus" class="status" style="margin-top:10px"></div>
  </div>

  <div id="sec-reviews" class="section">
    <div class="info-box"><b>REDMOND (Старший менеджер ВЭД):</b> «В доработанной версии все недостатки устранены — точный перевод технических спецификаций и удобная озвучка».</div>
    <div class="info-box"><b>Востоковед-регионовед (АТР):</b> «Отлично справляется со сложными общественно-политическими и культурными текстами».</div>
    <div class="info-box"><b>Врач-терапевт:</b> «Удобный интерфейс на телефоне, голосовой ввод и точный перевод при осмотре пациентов».</div>
  </div>
</div>
<script>
  let direction = "zh-ru";
  let proKey = localStorage.getItem("proKey") || "";
  if (proKey) document.getElementById("proKeyInput").value = proKey;

  function switchTab(name, el) {
    document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
    document.querySelectorAll(".section").forEach(s => s.classList.remove("active"));
    el.classList.add("active");
    document.getElementById("sec-" + name).classList.add("active");
  }

  function toggleDirection() {
    direction = direction === "zh-ru" ? "ru-zh" : "zh-ru";
    const srcEl = document.getElementById("srcText");
    srcEl.placeholder = direction === "zh-ru"
      ? "Введите китайский текст (до 3000 знаков)..."
      : "Введите русский текст (до 3000 знаков)...";
  }

  function updateCounter() {
    const val = document.getElementById("srcText").value;
    const limit = proKey ? "∞" : "3000";
    document.getElementById("charCounter").textContent = val.length + "/" + limit;
  }

  function saveProKey() {
    proKey = document.getElementById("proKeyInput").value.trim();
    localStorage.setItem("proKey", proKey);
    document.getElementById("proStatus").textContent = proKey ? "✅ Ключ сохранён: " + proKey : "Ключ сброшен";
    updateCounter();
  }

  async function doTranslate() {
    const text = document.getElementById("srcText").value.trim();
    if (!text) return;
    const statusEl = document.getElementById("statusEl");
    const dstEl = document.getElementById("dstText");
    statusEl.textContent = "⏳ Перевожу...";
    try {
      const res = await fetch("/api/translate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, direction, pro_key: proKey })
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Ошибка перевода");
      dstEl.textContent = data.translation;
      statusEl.textContent = "";
    } catch (e) {
      statusEl.textContent = "⚠️ " + e.message;
    }
  }

  let recognition = null;
  let isRecording = false;
  function toggleMic() {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    const statusEl = document.getElementById("statusEl");
    const micBtn = document.getElementById("micBtn");
    if (!SpeechRec) {
      statusEl.textContent = "⚠️ Голосовой ввод не поддерживается этим браузером";
      return;
    }
    if (isRecording && recognition) {
      recognition.stop();
      return;
    }
    recognition = new SpeechRec();
    recognition.lang = direction === "zh-ru" ? "zh-CN" : "ru-RU";
    recognition.interimResults = false;
    recognition.onstart = () => {
      isRecording = true;
      micBtn.classList.add("recording");
      statusEl.textContent = "🎙️ Говорите...";
    };
    recognition.onresult = (event) => {
      const transcript = event.results[0][0].transcript;
      document.getElementById("srcText").value = transcript;
      updateCounter();
      statusEl.textContent = "";
      doTranslate();
    };
    recognition.onerror = (event) => {
      statusEl.textContent = event.error === "not-allowed"
        ? "⚠️ Доступ к микрофону запрещен. Разрешите микрофон в настройках телефона."
        : "⚠️ Ошибка микрофона: " + event.error;
    };
    recognition.onend = () => {
      isRecording = false;
      micBtn.classList.remove("recording");
    };
    recognition.start();
  }

  async function speakText(type) {
    const raw = type === "src"
      ? document.getElementById("srcText").value.trim()
      : document.getElementById("dstText").textContent.trim();
    if (!raw || raw === "Результат перевода...") return;
    const isChinese = /[\u4e00-\u9fff]/.test(raw);
    if (isChinese) {
      try {
        const res = await fetch("/api/tts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: raw })
        });
        if (!res.ok) throw new Error();
        const blob = await res.blob();
        const audio = new Audio(URL.createObjectURL(blob));
        audio.play();
      } catch {
        const u = new SpeechSynthesisUtterance(raw.replace(/\([^)]*\)/g, ""));
        u.lang = "zh-CN";
        speechSynthesis.speak(u);
      }
    } else {
      const u = new SpeechSynthesisUtterance(raw);
      u.lang = "ru-RU";
      speechSynthesis.speak(u);
    }
  }

  function copyResult() {
    const txt = document.getElementById("dstText").textContent;
    if (!txt || txt === "Результат перевода...") return;
    navigator.clipboard.writeText(txt);
    document.getElementById("statusEl").textContent = "📋 Скопировано!";
    setTimeout(() => { document.getElementById("statusEl").textContent = ""; }, 1500);
  }
</script>
</body>
</html>"""

@app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
async def index():
    return FULL_HTML

if __name__ == "__main__":
    import uvicorn
    PORT = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=PORT)
    
@app.get("/.well-known/assetlinks.json")
async def assetlinks():
    return [
        {
            "relation": ["delegate_permission/common.handle_all_urls"],
            "target": {
                "namespace": "android_app",
                "package_name": "com.onrender.perevod_1.twa",
                "sha256_cert_fingerprints": [
                    "A9:93:4D:98:79:43:06:A9:B6:78:EB:69:A9:0B:1E:32:FF:5B:42:28:FB:8A:B3:7E:21:7F:83:72:67:D8:D1:5B"
                ]
            }
        }
    ]

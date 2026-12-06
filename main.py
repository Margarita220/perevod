import edge_tts
from fastapi.responses import Response
import csv
import os
import re
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from pypinyin import pinyin, Style
from openai import OpenAI

API_KEY = "sk-hXO74olMgERSy3A4XFVF87o290CYlRrI"
BASE_URL = "https://api." + "proxyapi.ru/openai/v1"
MODEL_NAME = "gpt-4o-mini"

client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=12.0, max_retries=0)
app = FastAPI()

SIMPLE_RU_TO_CN = {
    "привет как дела": "你好吗？",
    "привет, как дела": "你好吗？",
    "как дела": "你好吗？",
    "привет": "你好！",
    "здравствуйте": "您好！",
    "спасибо": "谢谢！",
    "большое спасибо": "非常感谢！",
    "пожалуйста": "不客气！",
    "до свидания": "再见！",
    "пока": "拜拜！",
    "хорошо": "好的。",
    "все хорошо": "一切都好。",
    "да": "是的。",
    "нет": "不是。",
    "не понимаю": "我不明白。",
    "извините": "不好意思。",
}

SIMPLE_CN_TO_RU = {
    "你好吗": "Привет, как дела?",
    "你好": "Привет!",
    "您好": "Здравствуйте!",
    "谢谢": "Спасибо!",
    "不客气": "Пожалуйста!",
    "再见": "До свидания!",
    "好的": "Хорошо.",
}


def get_pinyin(chinese_text: str) -> str:
    if not re.search(r'[\u4e00-\u9fff]', chinese_text):
        return ""
    py_list = pinyin(chinese_text, style=Style.TONE)
    return " ".join([next(iter(item)) for item in py_list]).strip()


def load_dictionary_pairs():
    pairs = []
    skip_headers = {"китайский оригинал", "русский перевод", "chinese", "russian"}
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dict_file = os.path.join(base_dir, "dictionary.csv")

    if os.path.exists(dict_file):
        try:
            with open(dict_file, mode="r", encoding="utf-8-sig") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    if "\t" in line:
                        parts = line.split("\t", 1)
                    else:
                        parts = next(csv.reader([line]))
                    if len(parts) >= 2:
                        it = iter(parts)
                        cn_val = next(it).strip()
                        ru_val = next(it).strip()
                        if not cn_val or not ru_val:
                            continue
                        if cn_val.lower() in skip_headers or ru_val.lower() in skip_headers:
                            continue
                        pairs.append((cn_val, ru_val))
        except Exception as e:
            print(f"Ошибка чтения CSV: {e}")
    return pairs


def hybrid_translate(text: str, direction: str) -> str:
    cleaned_text = text.strip()
    if not cleaned_text:
        return ""

    pairs = load_dictionary_pairs()

    match_clean = (
        cleaned_text.lower()
        .replace("。", "")
        .replace("，", "")
        .replace("？", "")
        .replace("！", "")
        .replace(".", "")
        .replace(",", "")
        .replace("?", "")
        .replace("!", "")
        .strip()
    )

    if direction == "CN ⇄ RU":
        if match_clean in SIMPLE_CN_TO_RU:
            return SIMPLE_CN_TO_RU[match_clean]

        for cn_term, ru_full in pairs:
            if match_clean == cn_term.lower():
                return ru_full

        dict_text = "\n".join([f"- {cn} = {ru}" for cn, ru in pairs])
        system_prompt = (
            "Ты профессиональный переводчик делового китайского языка (ВЭД, контракты, логистика, сленг) на русский язык. "
            "Переводи текст естественно, грамотно и точно. "
            "Обязательно используй термины из словаря ниже, если они встречаются в тексте (включая вариант 水分 как 挤水份). "
            "Ставь термины из словаря в правильный русский падеж, род и число, чтобы предложение звучало идеально. "
            "Не добавляй пояснения в скобках внутрь связного текста — бери только сам термин до скобок или первого слэша. "
            "Никогда не оставляй китайские иероглифы в русском переводе — переводи абсолютно все слова на русский язык. "
            ""Никогда не оставляй китайские иероглифы в русском переводе — переводи абсолютно все слова на русский язык (например, 报价单 = коммерческое предложение). Выводи ТОЛЬКО готовый русский перевод без комментариев и без пиньиня.\n\n"
            f"Словарь терминов:\n{dict_text}"
        )

        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": cleaned_text},
                ],
                temperature=0.2,
            )
            return next(iter(response.choices)).message.content.strip()
        except Exception as e:
            return f"Ошибка API: {e}"

    else:
        if match_clean in SIMPLE_RU_TO_CN:
            cn_res = SIMPLE_RU_TO_CN[match_clean]
            py = get_pinyin(cn_res)
            return f"{cn_res}\n({py})"

        for cn_term, ru_full in pairs:
            ru_short = next(iter(next(iter(ru_full.split("("))).split("/"))).strip().lower()
            if match_clean == ru_short:
                return f"{cn_term}\n({get_pinyin(cn_term)})"

        dict_text = "\n".join([f"- {ru} = {cn}" for cn, ru in pairs])
        system_prompt = (
            "Ты профессиональный переводчик с русского языка на деловой и разговорный китайский язык (упрощенные иероглифы). "
            "Обязательно используй термины из словаря ниже, если они подходят по смыслу. "
            "Переводи естественно, простые фразы переводи просто. Внимательно сохраняй все вопросы из оригинала (например, как дела = строго 你好吗？), никогда не превращай вопрос в ответ-утверждение. "
            ""Выводи ТОЛЬКО готовый русский перевод без комментариев и без пиньиня.\n\n"
            f"Словарь терминов:\n{dict_text}"
        )

        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": cleaned_text},
                ],
                temperature=0.2,
            )
            cn_translation = next(iter(response.choices)).message.content.strip()
            py = get_pinyin(cn_translation)
            return f"{cn_translation}\n({py})" if py else cn_translation
        except Exception as e:
            return f"Ошибка API: {e}"


HTML_PAGE = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Маргарита Переводчик ИИП</title>
<style>
  * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }
  body { margin: 0; padding: 16px; background: #f5f7fa; display: flex; justify-content: center; }
  .container { width: 100%; max-width: 480px; background: #fff; padding: 24px 20px; border-radius: 20px; box-shadow: 0 8px 24px rgba(0,0,0,0.06); text-align: center; }
  h1 { font-size: 22px; margin: 0 0 16px; color: #111; }
  .dir-btn { background: #e3f2fd; color: #1565c0; border: none; padding: 10px 20px; border-radius: 20px; font-size: 15px; font-weight: 600; cursor: pointer; margin-bottom: 18px; transition: 0.2s; }
  .dir-btn:active { transform: scale(0.97); }
  textarea { width: 100%; height: 135px; padding: 14px; border: 1.5px solid #d0d7de; border-radius: 14px; font-size: 16px; resize: none; outline: none; transition: border 0.2s; }
  textarea:focus { border-color: #1976d2; }
  textarea[readonly] { background: #f8f9fa; color: #222; }
  .counter { text-align: right; font-size: 12px; color: #888; margin: 4px 0 14px; }
  .actions { display: flex; justify-content: center; align-items: center; gap: 18px; margin-bottom: 12px; }
  .trans-btn { background: #ffee58; color: #000; border: none; padding: 14px 28px; border-radius: 24px; font-size: 16px; font-weight: 600; cursor: pointer; box-shadow: 0 2px 6px rgba(0,0,0,0.1); }
  .trans-btn:active { transform: scale(0.97); }
  .mic-btn { width: 56px; height: 56px; border-radius: 50%; border: none; background: #ff5252; color: #fff; font-size: 24px; cursor: pointer; display: flex; align-items: center; justify-content: center; box-shadow: 0 4px 10px rgba(255,82,82,0.35); transition: 0.2s; }
  .mic-btn.recording { background: #212121; animation: pulse 1.2s infinite; }
  .copy-btn { margin-top: 10px; background: #f1f3f4; color: #333; border: none; padding: 10px 20px; border-radius: 16px; font-size: 14px; font-weight: 600; cursor: pointer; transition: 0.2s; }
  .copy-btn:active { transform: scale(0.97); }
  @keyframes pulse { 0% { box-shadow: 0 0 0 0 rgba(255,82,82,0.6); } 70% { box-shadow: 0 0 0 14px rgba(255,82,82,0); } 100% { box-shadow: 0 0 0 0 rgba(255,82,82,0); } }
  .status { font-size: 13px; min-height: 20px; margin-bottom: 10px; color: #555; }
</style>
</head>
<body>
<div class="container">
  <h1>Маргарита Переводчик ИИП</h1>
  <button id="dirBtn" class="dir-btn">⇄ Китайский ⇄ Русский</button>
  
  <textarea id="inputField" maxlength="3000" placeholder="Введите китайский текст (до 3000 знаков)..."></textarea>
  <div id="counter" class="counter">0/3000</div>
  
  <div class="actions">
    <button id="transBtn" class="trans-btn">文A Перевести</button>
    <button id="micBtn" class="mic-btn" title="Голосовой ввод">🎤</button>
  </div>
  
  <div id="status" class="status"></div>
  <textarea id="outputField" readonly placeholder="Результат перевода..."></textarea>
  <div style="display:flex; justify-content:center; gap:8px; flex-wrap:wrap; margin-top:10px;">
    <button id="speakOrigBtn" class="copy-btn" style="margin-top:0;">🔊 Озвучить оригинал</button>
    <button id="speakTransBtn" class="copy-btn" style="margin-top:0;">🔊 Озвучить перевод</button>
    <button id="copyBtn" class="copy-btn" style="margin-top:0;">📋 Скопировать</button>
  </div>
</div>

<script>
let direction = "CN ⇄ RU";
let isRecording = false;
let recognition = null;

const dirBtn = document.getElementById("dirBtn");
const inputField = document.getElementById("inputField");
const outputField = document.getElementById("outputField");
const counter = document.getElementById("counter");
const transBtn = document.getElementById("transBtn");
const micBtn = document.getElementById("micBtn");
const copyBtn = document.getElementById("copyBtn");
const speakOrigBtn = document.getElementById("speakOrigBtn");
const speakTransBtn = document.getElementById("speakTransBtn");
const statusEl = document.getElementById("status");

window._currentAudio = null;
function speakText(text, lang) {
  if (!text) return;
  if (window._currentAudio) {
    window._currentAudio.pause();
    window._currentAudio = null;
  }
  if (window.speechSynthesis) {
    window.speechSynthesis.cancel();
  }
  const cleanText = text.split("(").at(0).trim();
  if (!cleanText) return;
  if (lang.startsWith("zh")) {
    const url = "/tts?text=" + encodeURIComponent(cleanText) + "&lang=" + encodeURIComponent(lang);
    const audio = new Audio(url);
    window._currentAudio = audio;
    audio.play().catch(e => console.error(e));
  } else if (window.speechSynthesis) {
    const utter = new SpeechSynthesisUtterance(cleanText);
    utter.lang = "ru-RU";
    utter.rate = 0.95;
    window.speechSynthesis.speak(utter);
  }
}

speakOrigBtn.addEventListener("click", () => {
  const lang = (direction === "CN ⇄ RU") ? "zh-CN" : "ru-RU";
  speakText(inputField.value, lang);
});

speakTransBtn.addEventListener("click", () => {
  const lang = (direction === "CN ⇄ RU") ? "ru-RU" : "zh-CN";
  speakText(outputField.value, lang);
});

inputField.addEventListener("input", () => {
  counter.textContent = inputField.value.length + "/3000";
});

copyBtn.addEventListener("click", () => {
  if (!outputField.value) return;
  navigator.clipboard.writeText(outputField.value);
  const oldText = copyBtn.textContent;
  copyBtn.textContent = "✅ Скопировано!";
  setTimeout(() => { copyBtn.textContent = oldText; }, 1500);
});

dirBtn.addEventListener("click", () => {
  if (direction === "CN ⇄ RU") {
    direction = "RU ⇄ CN";
    dirBtn.textContent = "⇄ Русский ⇄ Китайский";
    inputField.placeholder = "Введите русский текст (до 3000 знаков)...";
  } else {
    direction = "CN ⇄ RU";
    dirBtn.textContent = "⇄ Китайский ⇄ Русский";
    inputField.placeholder = "Введите китайский текст (до 3000 знаков)...";
  }
  inputField.value = "";
  outputField.value = "";
  statusEl.textContent = "";
  counter.textContent = "0/3000";
});

async function doTranslate() {
  const text = inputField.value.trim();
  if (!text) {
    outputField.value = "";
    return;
  }
  outputField.value = "Перевод...";
  const url = "/translate?text=" + encodeURIComponent(text) + "&direction=" + encodeURIComponent(direction);
  for (let i = 0; i < 3; i++) {
    try {
      const res = await fetch(url);
      const data = await res.json();
      outputField.value = data.translation;
      return;
    } catch (e) {
      await new Promise(r => setTimeout(r, 700));
    }
  }
  outputField.value = "Ошибка соединения с сервером.";
}

transBtn.addEventListener("click", doTranslate);

const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;

micBtn.addEventListener("click", () => {
  if (!SpeechRecognition) {
    statusEl.textContent = "❌ Ваш браузер не поддерживает голосовой ввод.";
    statusEl.style.color = "#d32f2f";
    return;
  }

  if (isRecording && recognition) {
    recognition.stop();
    return;
  }

  recognition = new SpeechRecognition();
  recognition.lang = (direction === "CN ⇄ RU") ? "zh-CN" : "ru-RU";
  recognition.interimResults = true;
  recognition.continuous = false;

  recognition.onstart = () => {
    isRecording = true;
    micBtn.classList.add("recording");
    micBtn.textContent = "⏹";
    statusEl.textContent = "🔴 Говорите сейчас...";
    statusEl.style.color = "#d32f2f";
  };

  recognition.onresult = (event) => {
    let transcript = "";
    for (let i = 0; i < event.results.length; i++) {
      transcript += event.results.item(i).item(0).transcript;
    }
    inputField.value = transcript;
    counter.textContent = transcript.length + "/3000";
  };

  recognition.onerror = (event) => {
    statusEl.textContent = "⚠️ Ошибка микрофона: " + event.error;
    statusEl.style.color = "#e65100";
  };

  recognition.onend = () => {
    isRecording = false;
    micBtn.classList.remove("recording");
    micBtn.textContent = "🎤";
    if (inputField.value.trim()) {
      statusEl.textContent = "✅ Речь распознана!";
      statusEl.style.color = "#2e7d32";
      setTimeout(doTranslate, 500);
    } else {
      statusEl.textContent = "Ничего не распознано. Попробуйте еще раз.";
      statusEl.style.color = "#666";
    }
  };

  recognition.start();
});
</script>
</body>
</html>
"""


class TranslateRequest(BaseModel):
    text: str
    direction: str


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_PAGE


@app.get("/tts")
async def tts_endpoint(text: str, lang: str):
    clean = text.split("(").pop(0).strip() if "(" in text else text.strip()
    if not clean:
        return Response(content=b"", media_type="audio/mpeg")
    voices = ["zh-CN-XiaoxiaoNeural"] if lang.startswith("zh") else ["ru-RU-DariyaNeural", "ru-RU-DmitryNeural", "ru-RU-SvetlanaNeural"]
    for voice in voices:
        try:
            communicate = edge_tts.Communicate(clean, voice)
            audio_bytes = bytearray()
            async for chunk in communicate.stream():
                if chunk.get("type") == "audio":
                    audio_bytes.extend(chunk.get("data"))
            if audio_bytes:
                return Response(content=bytes(audio_bytes), media_type="audio/mpeg")
        except Exception:
            continue
    return Response(content=b"", media_type="audio/mpeg")

@app.get("/translate")
async def translate_get(text: str, direction: str):
    result = hybrid_translate(text, direction)
    return {"translation": result}


@app.post("/translate")
async def translate_post(req: TranslateRequest):
    result = hybrid_translate(req.text, req.direction)
    return {"translation": result}


if __name__ == "__main__":
    import uvicorn
    PORT = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=PORT)

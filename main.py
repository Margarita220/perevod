import edge_tts
from fastapi.responses import Response
import csv
import os
import json
import re
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from pypinyin import pinyin, Style
from openai import OpenAI

API_KEY = os.getenv("PROXY_API_KEY")
BASE_URL = "https://api." + "proxyapi.ru/v1"
MODEL_NAME = "gpt-4o-mini"

PRO_KEYS = {
    "DEMO-PRO-2026": "dictionary.csv"
}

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

def load_dictionary_pairs(filename: str = "dictionary.csv"):
    pairs = []
    skip_headers = {"китайский оригинал", "русский перевод", "chinese", "russian"}
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dict_file = os.path.join(base_dir, filename)
    if not os.path.exists(dict_file):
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

def hybrid_translate(text: str, direction: str, pro_key: str = "") -> str:
    cleaned_text = text.strip()
    if not cleaned_text:
        return ""
    has_chinese = bool(re.search(r'[\u4e00-\u9fff]', cleaned_text))
    direction = "CN ⇄ RU" if has_chinese else "RU ⇄ CN"
    clean_key = pro_key.strip()
    is_pro = clean_key in PRO_KEYS
    dict_filename = PRO_KEYS[clean_key] if is_pro else "dictionary.csv"
    pairs = load_dictionary_pairs(dict_filename)
    match_clean = cleaned_text.lower()

    if direction == "CN ⇄ RU":
        if match_clean in SIMPLE_CN_TO_RU:
            return SIMPLE_CN_TO_RU[match_clean]
        for cn_term, ru_full in pairs:
            if match_clean == cn_term.lower():
                return ru_full
        dict_text = "\n".join([f"- {cn} = {ru}" for cn, ru in pairs])
        system_prompt = (
            "Ты профессиональный переводчик с китайского на русский. "
            "Обязательно используй термины из словаря ниже, если они встречаются в тексте. "
            "Никогда не оставляй китайские иероглифы в русском переводе — переводи абсолютно все слова на русский язык (например, 报价单 = коммерческое предложение). "
            "Китайские имена и фамилии транскрибируй на русский язык строго по системе Палладия (например, 王伟 = Ван Вэй, 习近平 = Си Цзиньпин), не переводи их дословно. "
            "Выводи ТОЛЬКО готовый естественный перевод на русский язык без комментариев и пиньиня.\n\n"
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
            "Русские имена, фамилии и названия транскрибируй на китайский язык стандартными фонетическими иероглифами (например, Волкова = 沃尔科娃, Иванов = 伊万诺夫). "
            "Выводи ТОЛЬКО готовый китайский перевод без комментариев и без пиньиня.\n\n"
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

REVIEWS_URL = "https://disk." + "yandex.ru/i/urd6oP05FFBKiQ"

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Маргарита Переводчик ИИП</title>
<link rel="manifest" href="/manifest.json">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-title" content="Переводчик ИИ">
<link rel="apple-touch-icon" href="/icon-v3-512.png">
<meta name="theme-color" content="#1976d2">
<style>
  * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }
  body { margin: 0; padding: 14px; background: rgb(245, 247, 250); display: flex; justify-content: center; }
  .container { width: 100%; max-width: 500px; background: rgb(255, 255, 255); padding: 20px 18px; border-radius: 20px; box-shadow: 0 8px 24px rgba(0,0,0,0.06); text-align: center; }
  h1 { font-size: 21px; margin: 0 0 14px; color: rgb(17, 17, 17); }
  .tabs { display: flex; gap: 6px; margin-bottom: 18px; background: rgb(241, 243, 245); padding: 5px; border-radius: 14px; flex-wrap: wrap; }
  .tab-btn { flex: 1; min-width: 22%; border: none; background: transparent; padding: 8px 6px; border-radius: 10px; font-size: 13px; font-weight: 600; color: rgb(85, 85, 85); cursor: pointer; transition: 0.2s; }
  .tab-btn.active { background: rgb(255, 255, 255); color: rgb(21, 101, 192); box-shadow: 0 2px 6px rgba(0,0,0,0.08); }
  .tab-content { display: none; text-align: center; }
  .tab-content.active { display: block; }
  .dir-btn { background: rgb(227, 242, 253); color: rgb(21, 101, 192); border: none; padding: 10px 20px; border-radius: 20px; font-size: 15px; font-weight: 600; cursor: pointer; margin-bottom: 16px; transition: 0.2s; }
  .dir-btn:active { transform: scale(0.97); }
  textarea, input[type="text"] { width: 100%; padding: 13px; border: 1.5px solid rgb(208, 215, 222); border-radius: 14px; font-size: 15px; outline: none; transition: border 0.2s; }
  textarea { height: 130px; resize: none; font-size: 16px; }
  textarea:focus, input:focus { border-color: rgb(25, 118, 210); }
  textarea[readonly] { background: rgb(248, 249, 250); color: rgb(34, 34, 34); }
  .counter { text-align: right; font-size: 12px; color: rgb(136, 136, 136); margin: 4px 0 12px; }
  .actions { display: flex; justify-content: center; align-items: center; gap: 18px; margin-bottom: 12px; }
  .trans-btn { background: rgb(255, 238, 88); color: rgb(0, 0, 0); border: none; padding: 14px 28px; border-radius: 24px; font-size: 16px; font-weight: 600; cursor: pointer; box-shadow: 0 2px 6px rgba(0,0,0,0.1); }
  .trans-btn:active { transform: scale(0.97); }
  .mic-btn { width: 56px; height: 56px; border-radius: 50%; border: none; background: rgb(255, 82, 82); color: rgb(255, 255, 255); font-size: 24px; cursor: pointer; display: flex; align-items: center; justify-content: center; box-shadow: 0 4px 10px rgba(255,82,82,0.35); transition: 0.2s; }
  .mic-btn.recording { background: rgb(33, 33, 33); animation: pulse 1.2s infinite; }
  .copy-btn { background: rgb(241, 243, 244); color: rgb(51, 51, 51); border: none; padding: 10px 16px; border-radius: 16px; font-size: 14px; font-weight: 600; cursor: pointer; transition: 0.2s; }
  .copy-btn:active { transform: scale(0.97); }
  .primary-btn { width: 100%; background: rgb(25, 118, 210); color: rgb(255, 255, 255); border: none; padding: 13px; border-radius: 14px; font-size: 15px; font-weight: 600; cursor: pointer; margin-top: 10px; }
  .tariff-card { text-align: left; border: 1.5px solid rgb(225, 232, 237); border-radius: 14px; padding: 14px; margin-bottom: 12px; background: rgb(250, 252, 255); }
  .tariff-title { font-size: 16px; font-weight: 700; color: rgb(17, 17, 17); margin-bottom: 4px; display: flex; justify-content: space-between; }
  .tariff-price { color: rgb(21, 101, 192); }
  .tariff-desc { font-size: 13px; color: rgb(68, 68, 68); line-height: 1.45; }
  .guide-box { text-align: left; background: rgb(255, 251, 230); border: 1px solid rgb(255, 229, 143); border-radius: 14px; padding: 14px; margin: 14px 0; font-size: 13px; color: rgb(51, 51, 51); line-height: 1.5; }
  .template-box { text-align: left; background: rgb(248, 249, 250); border: 1.5px dashed rgb(180, 190, 200); border-radius: 12px; padding: 12px; margin-top: 8px; font-size: 13px; color: rgb(34, 34, 34); line-height: 1.5; white-space: pre-line; }
  .status { font-size: 13px; min-height: 20px; margin-bottom: 10px; color: rgb(85, 85, 85); }
  @keyframes pulse { 0% { box-shadow: 0 0 0 0 rgba(255,82,82,0.6); } 70% { box-shadow: 0 0 0 14px rgba(255,82,82,0); } 100% { box-shadow: 0 0 0 0 rgba(255,82,82,0); } }
</style>
</head>
<body>
<div class="container">
  <h1>Маргарита Переводчик ИИП</h1>

  <div class="tabs">
    <button class="tab-btn active" onclick="openTab('tab-trans', this)">Переводчик</button>
    <button class="tab-btn" onclick="openTab('tab-tariffs', this)">Тарифы</button>
    <button class="tab-btn" onclick="openTab('tab-pro', this)">PRO-ключ</button>
    <button class="tab-btn" onclick="openTab('tab-reviews', this)">Отзывы</button>
  </div>

  <div id="tab-trans" class="tab-content active">
    <div style="display:flex; justify-content:center; gap:8px; flex-wrap:wrap; margin-bottom:16px;">
      <button id="dirBtn" class="dir-btn" style="margin-bottom:0;">⇄ Китайский ⇄ Русский</button>
      <label for="photoInput" class="dir-btn" style="margin-bottom:0; background:rgb(232, 245, 233); color:rgb(46, 125, 50); display:inline-block;">🖼️ Фото</label>
      <label for="cameraInput" class="dir-btn" style="margin-bottom:0; background:rgb(232, 245, 233); color:rgb(46, 125, 50); display:inline-block;">📸 Камера</label>
    </div>
    <input type="file" id="photoInput" accept="image/*" onchange="handlePhotoSelect(this)" style="position:absolute; left:-9999px; opacity:0;">
    <input type="file" id="cameraInput" accept="image/*" capture="environment" onchange="handlePhotoSelect(this)" style="position:absolute; left:-9999px; opacity:0;">
    <div id="photoContainer" style="display:none; position:fixed; inset:0; z-index:9999; background:#000; flex-direction:column; justify-content:space-between; touch-action:none;">
      <div style="display:flex; justify-content:space-between; align-items:center; padding:10px 14px; background:rgba(0,0,0,0.85); color:#fff; z-index:10;">
        <div style="display:flex; gap:8px;">
          <button id="modeSelectBtn" type="button" style="background:rgb(25, 118, 210); color:#fff; border:none; border-radius:16px; padding:6px 12px; font-size:13px; font-weight:700; cursor:pointer;">👆 Выделить пальцем</button>
          <button id="modeOverlayBtn" type="button" style="background:rgba(255,255,255,0.2); color:#fff; border:none; border-radius:16px; padding:6px 12px; font-size:13px; font-weight:700; cursor:pointer;">🔤 Весь перевод</button>
        </div>
        <button id="closePhotoBtn" type="button" style="background:rgba(255,255,255,0.2); color:#fff; border:none; border-radius:50%; width:34px; height:34px; font-size:18px; cursor:pointer;">✕</button>
      </div>

      <div id="photoStage" style="position:relative; flex:1; display:flex; align-items:center; justify-content:center; overflow:hidden; width:100%;">
        <div id="photoWrapper" style="position:relative; display:inline-block; max-width:100%; max-height:100%;">
          <img id="photoPreview" style="display:block; max-width:100vw; max-height:70vh; object-fit:contain; user-select:none; -webkit-user-drag:none;">
          <div id="photoOverlay" style="position:absolute; inset:0; user-select:none;"></div>
        </div>
      </div>

      <div id="photoSheet" style="background:#fff; border-radius:18px 18px 0 0; padding:14px 16px 20px; box-shadow:0 -4px 16px rgba(0,0,0,0.4); z-index:10; max-height:28vh; overflow-y:auto;">
        <div id="photoSheetHint" style="font-size:12px; color:#666; margin-bottom:6px;">Нажмите на слово или проведите пальцем по нескольким словам на фото</div>
        <div id="photoSelectedOrig" style="font-size:14px; color:#555; margin-bottom:4px; font-weight:600;"></div>
        <div id="photoSelectedTrans" style="font-size:18px; color:#111; font-weight:700; line-height:1.35;">⏳ Распознаю текст...</div>
        <div style="display:flex; gap:8px; margin-top:10px;">
          <button id="photoSpeakBtn" type="button" style="background:rgb(232, 245, 233); color:rgb(46, 125, 50); border:none; border-radius:12px; padding:8px 14px; font-size:14px; font-weight:700; cursor:pointer;">🔊 Озвучить</button>
          <button id="photoToMainBtn" type="button" style="background:rgb(227, 242, 253); color:rgb(21, 101, 192); border:none; border-radius:12px; padding:8px 14px; font-size:14px; font-weight:700; cursor:pointer;">↗ В переводчик</button>
          <button id="photoClearSelBtn" type="button" style="background:#f1f3f5; color:#333; border:none; border-radius:12px; padding:8px 12px; font-size:13px; font-weight:600; cursor:pointer;">Сброс</button>
        </div>
      </div>
    </div>
    
    <textarea id="inputField" placeholder="Введите китайский текст (до 3000 знаков)..." maxlength="3000"></textarea>
    <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:8px; margin-top:4px; margin-bottom:14px;">
      <div id="origPinyin" style="font-size:14px; color:#7a828e; text-align:left; line-height:1.35; flex:1;"></div>
      <div id="counter" class="counter" style="margin:0; white-space:nowrap;">0/3000</div>
    </div>

    <div class="actions">
      <button id="transBtn" class="trans-btn">文A Перевести</button>
      <button id="micCnBtn" class="mic-btn" style="width:auto; padding:0 14px; border-radius:28px; font-size:15px; font-weight:700;" title="Говорить по-китайски">🎤 CN</button>
      <button id="micRuBtn" class="mic-btn" style="width:auto; padding:0 14px; border-radius:28px; font-size:15px; font-weight:700;" title="Говорить по-русски">🎤 RU</button>
    </div>

    <div id="status" class="status"></div>
    <div id="outputField" style="width:100%; min-height:120px; padding:14px; border:1.5px solid rgb(208, 215, 222); border-radius:14px; font-size:18px; line-height:1.45; background:rgb(248, 250, 252); color:rgb(51, 51, 51); text-align:left; white-space:pre-wrap; word-break:break-word;"><span style="color:#9aa3af;">Перевод появится здесь...</span></div>
    <div style="display:flex; justify-content:center; gap:8px; flex-wrap:wrap; margin-top:10px;">
      <button id="speakOrigBtn" class="copy-btn">🔊 Озвучить оригинал</button>
      <button id="speakTransBtn" class="copy-btn">🔊 Озвучить перевод</button>
      <button id="copyBtn" class="copy-btn">📋 Скопировать</button>
    </div>
  </div>

  <div id="tab-tariffs" class="tab-content">
    <div class="tariff-card">
      <div class="tariff-title"><span>Тариф «Базовый»</span><span class="tariff-price">0 ₽</span></div>
      <div class="tariff-desc">Для студентов и туристов. Голосовой ввод, озвучка, пиньинь и базовый словарь ВЭД/сленга. Лимит: до 3 000 знаков за раз.</div>
    </div>

    <div class="tariff-card">
      <div class="tariff-title"><span>Тариф «Бизнес»</span><span class="tariff-price">4 900 ₽/мес</span></div>
      <div class="tariff-desc">Для менеджеров ВЭД и логистов. Перевод без ограничения объема + подключение вашего личного CSV-словаря с номенклатурой товаров компании.</div>
    </div>

    <div class="tariff-card">
      <div class="tariff-title"><span>Тариф «Корпоративный»</span><span class="tariff-price">от 150 000 ₽</span></div>
      <div class="tariff-desc">Установка изолированной копии программы на внутренние серверы завода или компании без выхода в интернет + сборка отраслевого словаря «под ключ».</div>
    </div>

    <div class="guide-box">
      <b>Инструкция по подключению услуги:</b><br>
      1. Скопируйте шаблон заявки ниже и отправьте на почту <b>volkova.margo201@gmail.com</b>.<br>
      2. Прикрепите к письму ваш <b>CSV-файл</b> с терминами компании.<br>
      3. В ответном письме вы получите персональный <b>PRO-ключ</b>, который снимает лимит знаков и активирует ваш словарь.
    </div>

    <div class="tariff-card">
      <div class="tariff-title"><span>Почта для заявок:</span></div>
      <div style="font-size:15px; font-weight:700; color:rgb(21, 101, 192); margin-bottom:10px; user-select:all;">volkova.margo201@gmail.com</div>
      <div style="font-size:13px; font-weight:600; color:rgb(68, 68, 68);">Шаблон письма:</div>
      <div id="orderTemplate" class="template-box">Тема: Заявка на ИИ-переводчик
1. Имя / Компания:
2. Контакт для связи (Telegram / телефон):
3. Выбранный тариф (Бизнес / Корпоративный):
(Прикрепите CSV-словарь при наличии)</div>
      <button type="button" id="copyOrderBtn" class="primary-btn" onclick="navigator.clipboard.writeText('Почта: volkova.margo201@gmail.com\\n\\n' + document.getElementById('orderTemplate').innerText); this.textContent='✅ Почта и шаблон скопированы!'; setTimeout(() => { this.textContent='📋 Скопировать почту и шаблон'; }, 2000);">📋 Скопировать почту и шаблон</button>
  </div>

  <div id="tab-pro" class="tab-content">
    <div class="tariff-card">
      <div class="tariff-title"><span>Активация персонального доступа</span></div>
      <div class="tariff-desc" style="margin-bottom:12px;">Введите ваш уникальный ключ доступа, чтобы снять лимит 3 000 символов и подключить индивидуальный словарь компании.</div>
      <input type="text" id="proKeyInput" placeholder="Например: DEMO-PRO-2026">
      <button class="primary-btn" onclick="saveProKey()">Активировать ключ</button>
      <div id="proStatus" class="status" style="margin-top:10px; font-weight:600;"></div>
    </div>
  </div>

  <div id="tab-reviews" class="tab-content">
    <div class="tariff-card" style="text-align:center;">
      <div class="tariff-title" style="justify-content:center;"><span>Результаты апробации и отзывы</span></div>
      <div class="tariff-desc" style="margin-bottom:14px;">
        Переводчик прошел тестирование в реальных рабочих задачах специалистов по закупкам (REDMOND), врачей, регионоведов и туристов в КНР.
      </div>
      <a href="PUT_REVIEWS_HERE" target="_blank" rel="noopener noreferrer" style="text-decoration:none;">
        <button type="button" class="primary-btn" style="background:rgb(46, 125, 50);">Открыть презентацию с отзывами (Яндекс Диск)</button>
      </a>
    </div>
  </div>
</div>
"""

HTML_PAGE = HTML_TEMPLATE.replace("PUT_REVIEWS_HERE", REVIEWS_URL)
HTML_SCRIPT = r"""<script>
let direction = "CN ⇄ RU";
let isRecording = false;
let recognition = null;

const dirBtn = document.getElementById("dirBtn");
const inputField = document.getElementById("inputField");
const outputField = document.getElementById("outputField");
const counter = document.getElementById("counter");
const origPinyin = document.getElementById("origPinyin");

function setOutputText(text) {
  if (!text) {
    outputField.dataset.raw = "";
    outputField.innerHTML = '<span style="color:#9aa3af;">Перевод появится здесь...</span>';
    return;
  }
  outputField.dataset.raw = text;
  const pyMatch = text.match(/^(.*)\n(\([^)]+\))$/s);
  if (pyMatch) {
    outputField.innerHTML = "";
    const mainSpan = document.createElement("div");
    mainSpan.textContent = pyMatch[1];
    const pySpan = document.createElement("div");
    pySpan.textContent = pyMatch[2];
    pySpan.style.color = "#7a828e";
    pySpan.style.fontSize = "15px";
    pySpan.style.marginTop = "4px";
    outputField.appendChild(mainSpan);
    outputField.appendChild(pySpan);
  } else {
    outputField.textContent = text;
  }
}

let pinyinTimer = null;
function updateOrigPinyin() {
  const val = inputField.value.trim();
  if (!val || !/[\u4e00-\u9fff]/.test(val)) {
    origPinyin.textContent = "";
    return;
  }
  clearTimeout(pinyinTimer);
  pinyinTimer = setTimeout(async () => {
    try {
      const res = await fetch("/pinyin?text=" + encodeURIComponent(val));
      const data = await res.json();
      origPinyin.textContent = data.pinyin ? "(" + data.pinyin + ")" : "";
    } catch (e) {}
  }, 250);
}

const transBtn = document.getElementById("transBtn");
const micCnBtn = document.getElementById("micCnBtn");
const micRuBtn = document.getElementById("micRuBtn");
const copyBtn = document.getElementById("copyBtn");
const speakOrigBtn = document.getElementById("speakOrigBtn");
const speakTransBtn = document.getElementById("speakTransBtn");
const statusEl = document.getElementById("status");
const proKeyInput = document.getElementById("proKeyInput");
const proStatus = document.getElementById("proStatus");

function openTab(tabId, btnEl) {
  document.querySelectorAll(".tab-content").forEach(el => el.classList.remove("active"));
  document.querySelectorAll(".tab-btn").forEach(el => el.classList.remove("active"));
  document.getElementById(tabId).classList.add("active");
  btnEl.classList.add("active");
}

function updateCharLimit() {
  const savedKey = localStorage.getItem("margarita_pro_key") || "";
  if (savedKey) {
    inputField.removeAttribute("maxlength");
    counter.textContent = inputField.value.length + " (PRO без лимита)";
    proStatus.textContent = "Активен ключ: " + savedKey;
    proStatus.style.color = "rgb(46, 125, 50)";
  } else {
    inputField.setAttribute("maxlength", "3000");
    counter.textContent = inputField.value.length + "/3000";
    proStatus.textContent = "Сейчас используется бесплатный тариф (до 3000 знаков).";
    proStatus.style.color = "rgb(85, 85, 85)";
  }
}

window.addEventListener("DOMContentLoaded", () => {
  const savedKey = localStorage.getItem("margarita_pro_key") || "";
  if (savedKey) {
    proKeyInput.value = savedKey;
  }
  updateCharLimit();
});

function saveProKey() {
  const val = proKeyInput.value.trim();
  if (val) {
    localStorage.setItem("margarita_pro_key", val);
  } else {
    localStorage.removeItem("margarita_pro_key");
  }
  updateCharLimit();
}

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
 speakText(outputField.dataset.raw || "", lang);
});

function autoDetectDirection(text) {
  if (!text || !text.trim()) return;
  const hasChinese = /[\u4e00-\u9fff]/.test(text);
  const newDir = hasChinese ? "CN ⇄ RU" : "RU ⇄ CN";
  if (direction !== newDir) {
    direction = newDir;
    if (direction === "CN ⇄ RU") {
      dirBtn.textContent = "⇄ Китайский ⇄ Русский";
      inputField.placeholder = "Введите китайский текст (до 3000 знаков)...";
    } else {
      dirBtn.textContent = "⇄ Русский ⇄ Китайский";
      inputField.placeholder = "Введите русский текст...";
    }
  }
}

inputField.addEventListener("input", () => {
  autoDetectDirection(inputField.value);
  updateCharLimit();
  updateOrigPinyin();
});
copyBtn.addEventListener("click", () => {
  if (!outputField.dataset.raw) return;
  navigator.clipboard.writeText(outputField.dataset.raw);
  const oldText = copyBtn.textContent;
  copyBtn.textContent = "✅ Скопировано!";
  setTimeout(() => { copyBtn.textContent = oldText; }, 1500);
});

dirBtn.addEventListener("click", () => {
  if (direction === "CN ⇄ RU") {
    direction = "RU ⇄ CN";
    dirBtn.textContent = "⇄ Русский ⇄ Китайский";
    inputField.placeholder = "Введите русский текст...";
  } else {
    direction = "CN ⇄ RU";
    dirBtn.textContent = "⇄ Китайский ⇄ Русский";
    inputField.placeholder = "Введите китайский текст...";
  }

  const oldInput = inputField.value.trim();
  const oldOutput = (outputField.dataset.raw || "").trim();

  if (oldOutput && oldOutput !== "Перевод..." && !oldOutput.startsWith("Ошибка")) {
    const cleanOutput = (direction === "CN ⇄ RU") ? oldOutput.split("\n(")[0].trim() : oldOutput;
    inputField.value = cleanOutput;
    setOutputText(oldInput);
    updateCharLimit();
    doTranslate();
  } else {
    inputField.value = oldOutput;
    setOutputText(oldInput);
    updateCharLimit();
    updateOrigPinyin();
  }
  statusEl.textContent = "";
});

async function doTranslate() {
  const text = inputField.value.trim();
  if (!text) {
    setOutputText("");
    return;
  }
  setOutputText("Перевод...");
  const proKey = localStorage.getItem("margarita_pro_key") || "";
  const url = "/translate?text=" + encodeURIComponent(text) + "&direction=" + encodeURIComponent(direction) + "&pro_key=" + encodeURIComponent(proKey);
  for (let i = 0; i < 3; i++) {
    try {
      const res = await fetch(url);
      const data = await res.json();
      setOutputText(data.translation);
      return;
    } catch (e) {
      await new Promise(r => setTimeout(r, 700));
    }
  }
  setOutputText("Ошибка соединения с сервером.");
}

transBtn.addEventListener("click", doTranslate);

const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;

function startVoiceInput(targetDir, btnEl) {
  if (!SpeechRecognition) {
    statusEl.textContent = "❌ Ваш браузер не поддерживает голосовой ввод.";
    statusEl.style.color = "rgb(211, 47, 47)";
    return;
  }
  if (isRecording && recognition) {
    recognition.stop();
    return;
  }
  direction = targetDir;
  if (direction === "CN ⇄ RU") {
    dirBtn.textContent = "⇄ Китайский ⇄ Русский";
    inputField.placeholder = "Введите китайский текст (до 3000 знаков)...";
  } else {
    dirBtn.textContent = "⇄ Русский ⇄ Китайский";
    inputField.placeholder = "Введите русский текст...";
  }
  const defaultLabel = (targetDir === "CN ⇄ RU") ? "🎤 CN" : "🎤 RU";
  recognition = new SpeechRecognition();
  recognition.lang = (targetDir === "CN ⇄ RU") ? "zh-CN" : "ru-RU";
  recognition.interimResults = true;
  recognition.continuous = false;

  recognition.onstart = () => {
    isRecording = true;
    btnEl.classList.add("recording");
    btnEl.textContent = "⏹";
    statusEl.textContent = (targetDir === "CN ⇄ RU") ? "🔴 Говорите по-китайски..." : "🔴 Говорите по-русски...";
    statusEl.style.color = "rgb(211, 47, 47)";
  };
  recognition.onresult = (event) => {
    let transcript = "";
    for (let i = 0; i < event.results.length; i++) {
      transcript += event.results.item(i).item(0).transcript;
    }
    inputField.value = transcript;
    updateCharLimit();
    updateOrigPinyin();
  };
  recognition.onerror = (event) => {
    statusEl.textContent = "⚠️ Ошибка микрофона: " + event.error;
    statusEl.style.color = "rgb(230, 81, 0)";
  };
  recognition.onend = () => {
    isRecording = false;
    btnEl.classList.remove("recording");
    btnEl.textContent = defaultLabel;
    if (inputField.value.trim()) {
      statusEl.textContent = "✅ Речь распознана!";
      statusEl.style.color = "rgb(46, 125, 50)";
      setTimeout(doTranslate, 400);
    } else {
      statusEl.textContent = "Ничего не распознано. Попробуйте еще раз.";
      statusEl.style.color = "rgb(102, 102, 102)";
    }
  };
  recognition.start();
}

if (micCnBtn) micCnBtn.addEventListener("click", () => startVoiceInput("CN ⇄ RU", micCnBtn));
if (micRuBtn) micRuBtn.addEventListener("click", () => startVoiceInput("RU ⇄ CN", micRuBtn));
const photoInput = document.getElementById("photoInput");
const cameraInput = document.getElementById("cameraInput");
const photoContainer = document.getElementById("photoContainer");
const photoPreview = document.getElementById("photoPreview");
const photoOverlay = document.getElementById("photoOverlay");
const closePhotoBtn = document.getElementById("closePhotoBtn");
const modeSelectBtn = document.getElementById("modeSelectBtn");
const modeOverlayBtn = document.getElementById("modeOverlayBtn");
const photoSelectedOrig = document.getElementById("photoSelectedOrig");
const photoSelectedTrans = document.getElementById("photoSelectedTrans");
const photoSpeakBtn = document.getElementById("photoSpeakBtn");
const photoToMainBtn = document.getElementById("photoToMainBtn");
const photoClearSelBtn = document.getElementById("photoClearSelBtn");

let currentPhotoBlocks = [];
let selectedIndices = new Set();
let photoViewMode = "select"; // "select" или "overlay"
let isDraggingFinger = false;
let translateSelectTimer = null;

if (closePhotoBtn) {
  closePhotoBtn.addEventListener("click", () => {
    photoContainer.style.display = "none";
    photoOverlay.innerHTML = "";
    selectedIndices.clear();
    if (photoInput) photoInput.value = "";
    if (cameraInput) cameraInput.value = "";
  });
}

function renderPhotoBoxes() {
  photoOverlay.innerHTML = "";
  currentPhotoBlocks.forEach((item, idx) => {
    if (!item.box || item.box.length < 4) return;
    const [ymin, xmin, ymax, xmax] = item.box;
    const boxEl = document.createElement("div");
    boxEl.dataset.idx = idx;
    boxEl.style.position = "absolute";
    boxEl.style.top = (ymin / 10) + "%";
    boxEl.style.left = (xmin / 10) + "%";
    boxEl.style.width = Math.max(3, (xmax - xmin) / 10) + "%";
    boxEl.style.height = Math.max(2.5, (ymax - ymin) / 10) + "%";
    boxEl.style.borderRadius = "4px";
    boxEl.style.boxSizing = "border-box";

    if (photoViewMode === "select") {
      const isSel = selectedIndices.has(idx);
      boxEl.style.background = isSel ? "rgba(33, 150, 243, 0.42)" : "rgba(255, 255, 255, 0.14)";
      boxEl.style.border = isSel ? "2px solid #2196f3" : "1px dashed rgba(255, 255, 255, 0.65)";
        } else {
      if (idx > 0 && Math.abs(currentPhotoBlocks[idx - 1].box[0] - ymin) < 10) {
        return;
      }
      boxEl.textContent = item.text || "";
      boxEl.style.left = "3%";
      boxEl.style.width = "94%";
      boxEl.style.background = "rgba(255, 255, 255, 0.95)";
      boxEl.style.color = "#111";
      boxEl.style.padding = "2px 6px";
      boxEl.style.fontSize = "clamp(11px, 2.8vw, 15px)";
      boxEl.style.fontWeight = "700";
      boxEl.style.display = "flex";
      boxEl.style.alignItems = "center";
      boxEl.style.overflow = "hidden";
    }
    photoOverlay.appendChild(boxEl);
  });
}

function updateSelectedTranslation() {
  if (selectedIndices.size === 0) {
    photoSelectedOrig.textContent = "";
    photoSelectedTrans.textContent = currentPhotoBlocks.map(b => b.text).join(" ");
    return;
  }
  const sorted = Array.from(selectedIndices).sort((a, b) => a - b);
  const origWords = sorted.map(i => currentPhotoBlocks[i].orig || currentPhotoBlocks[i].text);
  const isCn = /[\u4e00-\u9fff]/.test(origWords.join(""));
  const joinedOrig = isCn ? origWords.join("") : origWords.join(" ");
  photoSelectedOrig.textContent = joinedOrig;
  photoSelectedTrans.textContent = "Перевод...";

  clearTimeout(translateSelectTimer);
  translateSelectTimer = setTimeout(async () => {
    const proKey = localStorage.getItem("margarita_pro_key") || "";
    const dir = isCn ? "CN ⇄ RU" : "RU ⇄ CN";
    const url = "/translate?text=" + encodeURIComponent(joinedOrig) + "&direction=" + encodeURIComponent(dir) + "&pro_key=" + encodeURIComponent(proKey);
    try {
      const res = await fetch(url);
      const data = await res.json();
      photoSelectedTrans.textContent = data.translation;
    } catch (e) {
      photoSelectedTrans.textContent = sorted.map(i => currentPhotoBlocks[i].text).join(" ");
    }
  }, 250);
}

function selectElementAtPoint(clientX, clientY) {
  const el = document.elementFromPoint(clientX, clientY);
  if (el && el.dataset && el.dataset.idx !== undefined) {
    const idx = Number(el.dataset.idx);
    if (!selectedIndices.has(idx)) {
      selectedIndices.add(idx);
      renderPhotoBoxes();
      updateSelectedTranslation();
    }
  }
}

photoOverlay.addEventListener("pointerdown", (e) => {
  if (photoViewMode !== "select") return;
  isDraggingFinger = true;
  const el = document.elementFromPoint(e.clientX, e.clientY);
  if (el && el.dataset && el.dataset.idx !== undefined) {
    const idx = Number(el.dataset.idx);
    if (selectedIndices.has(idx) && selectedIndices.size === 1) {
      selectedIndices.delete(idx);
    } else {
      selectedIndices.add(idx);
    }
    renderPhotoBoxes();
    updateSelectedTranslation();
  }
});

photoOverlay.addEventListener("pointermove", (e) => {
  if (!isDraggingFinger || photoViewMode !== "select") return;
  selectElementAtPoint(e.clientX, e.clientY);
});

window.addEventListener("pointerup", () => {
  isDraggingFinger = false;
});

modeSelectBtn.addEventListener("click", () => {
  photoViewMode = "select";
  modeSelectBtn.style.background = "rgb(25, 118, 210)";
  modeOverlayBtn.style.background = "rgba(255,255,255,0.2)";
  renderPhotoBoxes();
});

modeOverlayBtn.addEventListener("click", () => {
  photoViewMode = "overlay";
  modeOverlayBtn.style.background = "rgb(25, 118, 210)";
  modeSelectBtn.style.background = "rgba(255,255,255,0.2)";
  renderPhotoBoxes();
});

photoClearSelBtn.addEventListener("click", () => {
  selectedIndices.clear();
  renderPhotoBoxes();
  updateSelectedTranslation();
});

photoSpeakBtn.addEventListener("click", () => {
  const txt = photoSelectedTrans.textContent;
  if (!txt || txt.startsWith("⏳") || txt === "Перевод...") return;
  const lang = /[\u4e00-\u9fff]/.test(txt) ? "zh-CN" : "ru-RU";
  speakText(txt, lang);
});

photoToMainBtn.addEventListener("click", () => {
  const orig = photoSelectedOrig.textContent || currentPhotoBlocks.map(b => b.orig).join(" ");
  const trans = photoSelectedTrans.textContent;
  inputField.value = orig;
  autoDetectDirection(orig);
  updateCharLimit();
  updateOrigPinyin();
  setOutputText(trans);
  photoContainer.style.display = "none";
});

function handlePhotoSelect(inputEl) {
  if (inputEl.files && inputEl.files.length > 0) {
    processImageFile(inputEl.files[0]);
  }
}

function processImageFile(file) {
  if (!file || !file.type.startsWith("image/")) return;
  const reader = new FileReader();
  reader.onload = (e) => {
    const img = new Image();
    img.onload = async () => {
      const maxDim = 768;
      let w = img.width, h = img.height;
      if (w > maxDim || h > maxDim) {
        if (w > h) { h = Math.round(h * maxDim / w); w = maxDim; }
        else { w = Math.round(w * maxDim / h); h = maxDim; }
      }
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      canvas.getContext("2d").drawImage(img, 0, 0, w, h);
      const resizedBase64 = canvas.toDataURL("image/jpeg", 0.80);

      photoPreview.src = resizedBase64;
      photoOverlay.innerHTML = "";
      currentPhotoBlocks = [];
      selectedIndices.clear();
      photoSelectedOrig.textContent = "";
      photoSelectedTrans.textContent = "⏳ Распознаю текст на фото...";
      photoContainer.style.display = "flex";

      const proKey = localStorage.getItem("margarita_pro_key") || "";
      try {
        const res = await fetch("/translate-image", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image_base64: resizedBase64, direction: direction, pro_key: proKey })
        });
        const data = await res.json();
        if (data.blocks && data.blocks.length > 0) {
          const wordBlocks = [];
          data.blocks.forEach(b => {
            if (!b.box || b.box.length < 4) return;
            const [ymin, xmin, ymax, xmax] = b.box;
            const origStr = (b.orig || b.text || "").trim();
            const rawLines = origStr.split(/\n+/).filter(Boolean);
            const estLines = Math.max(rawLines.length, Math.round((ymax - ymin) / 55));
            let lines = rawLines;
            if (rawLines.length === 1 && estLines > 1) {
              const step = Math.ceil(origStr.length / estLines);
              lines = [];
              for (let k = 0; k < origStr.length; k += step) {
                lines.push(origStr.slice(k, k + step).trim());
              }
            }
            const lineH = (ymax - ymin) / Math.max(1, lines.length);
            lines.forEach((lineStr, lineIdx) => {
              const lYmin = ymin + lineIdx * lineH;
              const lYmax = lYmin + lineH * 0.92;
              const isCn = /[\u4e00-\u9fff]/.test(lineStr);
              const words = isCn ? lineStr.split("") : lineStr.split(/\s+/);
              const totalLen = Math.max(1, lineStr.length);
              let curX = xmin;
              words.forEach(w => {
                if (!w) return;
                const partW = (xmax - xmin) * (w.length / totalLen);
                wordBlocks.push({
                  orig: w,
                  text: b.text,
                  box: [Math.round(lYmin), Math.round(curX), Math.round(lYmax), Math.round(curX + partW)]
                });
                curX += partW + ((xmax - xmin) * (isCn ? 0 : 1 / totalLen));
              });
            });
          });
          currentPhotoBlocks = wordBlocks.length > 0 ? wordBlocks : data.blocks;
          renderPhotoBoxes();
          updateSelectedTranslation();
        } else {
          photoSelectedTrans.textContent = data.error ? ("⚠️ " + data.error) : "Текст на фото не найден.";
        }
      } catch (err) {
        photoSelectedTrans.textContent = "❌ Ошибка при отправке фото: " + err.message;
      }
    };
    img.src = e.target.result;
  };
  reader.readAsDataURL(file);
}

window.addEventListener("paste", (e) => {
  const items = (e.clipboardData || e.originalEvent.clipboardData).items;
  for (let i = 0; i < items.length; i++) {
    if (items[i].type.indexOf("image") !== -1) {
      processImageFile(items[i].getAsFile());
      break;
    }
  }
});

if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("/sw.js");
}
</script>
</body>
</html>
"""

FULL_HTML = HTML_PAGE + HTML_SCRIPT

class TranslateRequest(BaseModel):
    text: str
    direction: str
    pro_key: str = ""

@app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
async def index():
    return FULL_HTML

import zlib
import struct

def make_png(size: int) -> bytes:
    raw = bytearray()
    x1, x2 = int(size * 0.24), int(size * 0.76)
    y1, y2 = int(size * 0.34), int(size * 0.66)
    t = max(2, size // 15)
    for y in range(size):
        raw.append(0)
        for x in range(size):
            in_box = (x1 <= x <= x2 and y1 <= y <= y2) and (
                x < x1 + t or x > x2 - t or y < y1 + t or y > y2 - t
            )
            in_line = (abs(x - size // 2) < t // 2 and int(size * 0.18) <= y <= int(size * 0.82))
            if in_box or in_line:
                raw.extend(b"\xff\xff\xff\xff")
            else:
                raw.extend(b"\x19\x76\xd2\xff")
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xffffffff)
    ihdr = struct.pack("!IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b"")

@app.get("/icon-v3-192.png")
async def icon_192():
    return Response(content=make_png(192), media_type="image/png")

@app.get("/icon-v3-512.png")
async def icon_512():
    return Response(content=make_png(512), media_type="image/png")

@app.get("/manifest.json")
async def manifest():
    return {
        "id": "/",
        "name": "Маргарита Переводчик ИИП",
        "short_name": "Переводчик ИИ",
        "description": "Кастомный ИИ-переводчик китайского и русского языков с голосовым вводом и словарем ВЭД",
        "start_url": "/",
        "display": "standalone",
        "orientation": "portrait",
        "background_color": "#ffffff",
        "theme_color": "#1976d2",
        "icons": [
            {
                "src": "/icon-v3-192.png",
                "sizes": "192x192",
                "type": "image/png",
                "purpose": "any"
            },
            {
                "src": "/icon-v3-512.png",
                "sizes": "512x512",
                "type": "image/png",
                "purpose": "any"
            }
        ]
    }

@app.get("/sw.js")
async def service_worker():
    js = "self.addEventListener('fetch', function(event) {});"
    return Response(content=js, media_type="application/javascript")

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
async def translate_get(text: str, direction: str, pro_key: str = ""):
    result = hybrid_translate(text, direction, pro_key)
    return {"translation": result}

@app.post("/translate")
async def translate_post(req: TranslateRequest):
    result = hybrid_translate(req.text, req.direction, req.pro_key)
    return {"translation": result}
    
@app.get("/pinyin")
async def pinyin_get(text: str = ""):
    return {"pinyin": get_pinyin(text.strip())}

class ImageTranslateRequest(BaseModel):
    image_base64: str
    direction: str = "CN ⇄ RU"
    pro_key: str = ""

@app.post("/translate-image")
async def translate_image_post(req: ImageTranslateRequest):
    clean_key = req.pro_key.strip()
    is_pro = clean_key in PRO_KEYS
    dict_filename = PRO_KEYS[clean_key] if is_pro else "dictionary.csv"
    pairs = load_dictionary_pairs(dict_filename)
    dict_text = "\n".join([f"- {cn} = {ru}" for cn, ru in pairs])

    target_info = (
        "Переводи весь найденный текст на РУССКИЙ язык (без пиньиня)."
        if req.direction == "CN ⇄ RU"
        else "Переводи весь найденный текст на УПРОЩЁННЫЙ КИТАЙСКИЙ язык (без пиньиня)."
    )

    prompt = (
            prompt = (
        f"Ты визуальный OCR-переводчик. {target_info} Обязательно используй словарь ниже. "
        "ВАЖНО: НИКОГДА не объединяй несколько строк в один блок! Каждая визуальная строчка текста на фото должна быть ОТДЕЛЬНЫМ элементом в списке blocks со своими точными координатами [ymin, xmin, ymax, xmax] по высоте этой одной строки. "
        "Верни ТОЛЬКО валидный JSON строго в таком формате без markdown:\n"
        '{"blocks": [{"orig": "текст одной строки", "text": "перевод этой строки", "box": [ymin, xmin, ymax, xmax]}]}\n\n'
        f"Словарь терминов:\n{dict_text}"
    )

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": req.image_base64}}
                    ]
                }
            ],
            temperature=0.1,
            max_tokens=2000,
        )
        raw = next(iter(response.choices)).message.content.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        return json.loads(raw)
    except Exception as e:
        return {"blocks": [], "error": str(e)}

if __name__ == "__main__":
    import uvicorn
    PORT = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=PORT)

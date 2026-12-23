import io
import json
import os
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

APP_VERSION = "1.1.0"
DEFAULT_MODEL = "gemini-3.8-flash"
DEFAULT_FALLBACK_MODELS = ["gemini-3.5-flash", "gemini-3.5-flash-lite"]

st.set_page_config(
    page_title="ICT Reversal AI Detector",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
.block-container {padding-top:1rem; padding-bottom:2rem; max-width:1100px;}
h1 {font-size:1.7rem !important;}
h2 {font-size:1.25rem !important;}
div[data-testid="stMetric"] {background:rgba(120,120,120,.08);padding:.65rem;border-radius:10px;}
.stButton button {width:100%; min-height:2.8rem; font-weight:650;}
.small-note {font-size:.82rem; opacity:.82;}
[data-testid="stFileUploader"] {border:1px dashed #888;border-radius:12px;padding:.5rem;}
</style>
""", unsafe_allow_html=True)

PROFILES = [
    "HTF PD Array Reversal",
    "Liquidity Raid Reversal",
    "Judas Swing",
    "Turtle Soup",
    "SMT Divergence",
    "FVG / IFVG Reversal",
    "Order Block Reversal",
    "ICT Market Maker Buy Model / Sell Model",
]

SCHEMA = {
    "market_direction": "Bullish, Bearish, or Neutral",
    "liquidity_pools": ["Describe only visible/identifiable pools; use null if unclear"],
    "bsl_raid": {"observed": False, "evidence": "string or null"},
    "ssl_raid": {"observed": False, "evidence": "string or null"},
    "displacement": {"observed": False, "direction": "Bullish/Bearish/Unclear", "evidence": "string or null"},
    "mss": {"observed": False, "direction": "Bullish/Bearish/Unclear", "evidence": "string or null"},
    "bos": {"observed": False, "direction": "Bullish/Bearish/Unclear", "evidence": "string or null"},
    "fvg": {"observed": False, "direction": "Bullish/Bearish/Unclear", "evidence": "string or null"},
    "ifvg": {"observed": False, "direction": "Bullish/Bearish/Unclear", "evidence": "string or null"},
    "order_block": {"observed": False, "direction": "Bullish/Bearish/Unclear", "evidence": "string or null"},
    "htf_sponsorship": {"verified": False, "timeframe": "Daily/H4/Unverified", "direction": "Bullish/Bearish/Neutral", "evidence": "string or null"},
    "ict_profiles": [{"profile": "one of the eight profile names", "status": "Possible/Not evidenced", "evidence": "string or null"}],
    "market_maker_buy_model": {"observed": False, "evidence": "string or null"},
    "market_maker_sell_model": {"observed": False, "evidence": "string or null"},
    "entry_zone": "Only visible/verifiable region description or null",
    "stop_loss_reference": "Structural reference description or null",
    "irl_target": "Description or null",
    "erl_target": "Description or null",
    "invalidation": "Observable invalidation condition or null",
    "visual_confidence": "Low/Medium/High",
    "limitations": ["uncertainties and missing context"],
}

def safe_text(value: Any, max_len: int = 500) -> str:
    if value is None:
        return ""
    return str(value).strip()[:max_len]

def image_quality(img: Image.Image) -> Dict[str, Any]:
    arr = np.array(img.convert("RGB"))
    h, w = arr.shape[:2]
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return {
        "width": int(w), "height": int(h),
        "aspect_ratio": round(w / max(h, 1), 3),
        "sharpness_score": round(sharpness, 2),
        "readability": "Good" if w >= 900 and h >= 450 and sharpness >= 18 else
                       "Limited" if w >= 600 and h >= 300 else "Poor",
        "notes": []
    }

def detect_colored_candle_columns(img: Image.Image) -> Dict[str, Any]:
    """Heuristic pixel scan. This is not OCR and does not recover OHLC prices."""
    rgb = np.array(img.convert("RGB"))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, w = hsv.shape[:2]

    # Common TradingView bullish green and bearish red candle colors.
    green = cv2.inRange(hsv, np.array([32, 45, 45]), np.array([100, 255, 255]))
    red1 = cv2.inRange(hsv, np.array([0, 55, 45]), np.array([12, 255, 255]))
    red2 = cv2.inRange(hsv, np.array([165, 55, 45]), np.array([180, 255, 255]))
    red = cv2.bitwise_or(red1, red2)

    # Restrict to central chart area to reduce UI/icon noise.
    y0, y1 = int(h * .08), int(h * .88)
    x0, x1 = int(w * .04), int(w * .96)
    g = green[y0:y1, x0:x1]
    r = red[y0:y1, x0:x1]

    def centers(mask):
        counts = np.count_nonzero(mask, axis=0)
        active = counts >= max(2, int(mask.shape[0] * .008))
        runs = []
        start = None
        for i, flag in enumerate(active):
            if flag and start is None:
                start = i
            elif not flag and start is not None:
                if i - start >= 1:
                    runs.append((start, i - 1))
                start = None
        if start is not None:
            runs.append((start, len(active) - 1))
        # Merge adjacent runs separated by 1-2 pixels.
        merged = []
        for a, b in runs:
            if merged and a - merged[-1][1] <= 2:
                merged[-1] = (merged[-1][0], b)
            else:
                merged.append((a, b))
        return merged

    gruns, rruns = centers(g), centers(r)
    all_runs = sorted([(a,b,"green") for a,b in gruns] + [(a,b,"red") for a,b in rruns])
    candle_cols = []
    for a,b,c in all_runs:
        if b-a <= max(12, int(w*.025)):
            candle_cols.append({"x_center": int(x0+(a+b)/2), "color": c})
    # Distinct x columns; color runs may overlap.
    dedup = []
    for item in candle_cols:
        if not dedup or item["x_center"] - dedup[-1]["x_center"] > 3:
            dedup.append(item)
    return {
        "approx_candle_columns": len(dedup),
        "columns": dedup[:250],
        "green_pixel_count": int(np.count_nonzero(g)),
        "red_pixel_count": int(np.count_nonzero(r)),
        "method": "HSV colored-column heuristic",
        "caveat": "Approximate visual pixels only; no exact OHLC, price, candle identity, or guaranteed swing detection."
    }

def cv_observations(img: Image.Image) -> Dict[str, Any]:
    quality = image_quality(img)
    candles = detect_colored_candle_columns(img)
    notes = []
    if candles["approx_candle_columns"] < 8:
        notes.append("Too few colored candle-like columns detected for useful pixel heuristics.")
    if quality["readability"] != "Good":
        notes.append("Screenshot resolution/sharpness may limit visual interpretation.")
    return {"quality": quality, "candles": candles, "notes": notes}

def _gemini_error_code(exc: Exception) -> Optional[int]:
    """Extract an HTTP/API status code from Google GenAI SDK exceptions."""
    for attr in ("code", "status_code", "http_status"):
        value = getattr(exc, attr, None)
        try:
            if value is not None:
                return int(value)
        except (TypeError, ValueError):
            pass
    match = re.search(r"\b(404|408|429|500|502|503|504)\b", str(exc))
    return int(match.group(1)) if match else None


def _parse_model_list(primary_model: str, fallback_models: Optional[List[str]]) -> List[str]:
    """Return unique model IDs in priority order."""
    candidates = [primary_model.strip()] if primary_model and primary_model.strip() else []
    for candidate in (fallback_models or []):
        candidate = str(candidate).strip()
        if candidate and candidate not in candidates:
            candidates.append(candidate)
    return candidates


def _generate_with_model_fallback(
    client: Any, models: List[str], contents: List[Any], config: Any
) -> Tuple[Any, str, List[str]]:
    """Try Gemini models in order after the SDK's transient-error retries fail."""
    attempted: List[str] = []
    errors: List[str] = []
    fallback_codes = {404, 408, 429, 500, 502, 503, 504}

    for model_id in models:
        attempted.append(model_id)
        try:
            response = client.models.generate_content(
                model=model_id, contents=contents, config=config
            )
            if not getattr(response, "text", None):
                raise RuntimeError(f"Gemini model {model_id} returned an empty response.")
            return response, model_id, attempted
        except Exception as exc:
            code = _gemini_error_code(exc)
            errors.append(
                f"{model_id}: HTTP/API {code if code is not None else 'unknown'} — {str(exc)[:350]}"
            )
            if code not in fallback_codes:
                raise RuntimeError(
                    "Gemini request failed with a non-fallback error. " + errors[-1]
                ) from exc

    details = "\n".join(errors)
    raise RuntimeError(
        "All configured Gemini models failed. No trading signal was generated.\n" + details
    )

def gemini_analyze(img: Image.Image, symbol: str, timeframe: str, session: str,
                   htf_context: str, cv_data: Dict[str, Any], model: str,
                   htf_img: Optional[Image.Image] = None,
                   htf_timeframe: str = "Not supplied",
                   fallback_models: Optional[List[str]] = None) -> Dict[str, Any]:
    api_key = None
    try:
        api_key = st.secrets.get("GEMINI_API_KEY", None)
    except Exception:
        api_key = os.environ.get("GEMINI_API_KEY")
    api_key = api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY. Add it in Streamlit Cloud → Settings → Secrets.")

    try:
        from google import genai
        from google.genai import types
    except Exception as exc:
        raise RuntimeError(f"Gemini SDK import failed: {exc}") from exc

    prompt = f"""
You are a cautious ICT chart-reading assistant, not a signal generator.
Analyze the attached TradingView screenshot as a VISUAL image. Never infer exact OHLC, prices,
pip distances, dates, or unseen candles. Do not claim Daily/H4 sponsorship from an M15 image
unless the user supplied explicit HTF context that supports it.

Instrument: {symbol}
Primary chart timeframe: {timeframe}
Session: {session}
Optional HTF screenshot timeframe: {htf_timeframe}
User-provided HTF context: {htf_context or "Not provided"}
OpenCV observations (heuristic, not market data): {json.dumps(cv_data, ensure_ascii=False)}

Return one JSON object only, matching this structure:
{json.dumps(SCHEMA, ensure_ascii=False)}

Rules:
- Mark observed/verified true only when the screenshot or supplied HTF context visibly supports it.
- If ambiguous, use false, Unclear, null, and explain uncertainty.
- Distinguish a liquidity raid from a confirmed reversal. A raid alone is never confirmation.
- A+ eligibility requires ALL: liquidity raid, directional displacement, MSS, at least one
  identifiable FVG/IFVG/Order Block, and verified Daily or H4 sponsorship aligned with direction.
- If a separate Daily/H4 screenshot is attached, use it as visual HTF evidence and state which screenshot supports sponsorship.
- If no separate HTF screenshot is attached, user text alone is not independent visual verification; sponsorship must remain unverified unless the context is sufficiently explicit and clearly labeled as user-supplied (do not claim you saw HTF candles).
- Use only the eight named ICT profiles. Profiles are possible interpretations, not proof.
- No fabricated entry prices, stop prices, targets, or levels. Use descriptive references or null.
- If mandatory evidence is missing or conflicting, leave all relevant booleans false and explain.
- Confidence refers to screenshot interpretation, not probability of winning.
- The output must include every top-level key in the schema.
"""
    client = genai.Client(api_key=api_key)
    contents = [prompt, img.convert("RGB")]
    if htf_img is not None:
        contents.extend(["Separate higher-timeframe screenshot (" + htf_timeframe + "):", htf_img.convert("RGB")])
    model_priority = _parse_model_list(
        model,
        fallback_models if fallback_models is not None else DEFAULT_FALLBACK_MODELS,
    )
    response, model_used, attempted_models = _generate_with_model_fallback(
        client=client,
        models=model_priority,
        contents=contents,
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
            max_output_tokens=3500,
        ),
    )
    raw = response.text or ""
    try:
        data = json.loads(raw)
    except Exception:
        match = re.search(r"\{.*\}", raw, flags=re.S)
        if not match:
            raise RuntimeError("Gemini returned no parseable JSON. No analysis was accepted.")
        data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise RuntimeError("Gemini response was not a JSON object.")
    data["_model_used"] = model_used
    data["_models_attempted"] = attempted_models
    return data

def obj(d: Dict[str, Any], key: str) -> Dict[str, Any]:
    value = d.get(key, {})
    return value if isinstance(value, dict) else {}

def confirmed_decision(data: Dict[str, Any]) -> Tuple[str, List[str]]:
    """Fail-closed gate: all mandatory components must be affirmatively evidenced."""
    reasons = []
    bsl = obj(data, "bsl_raid").get("observed") is True
    ssl = obj(data, "ssl_raid").get("observed") is True
    raid = bsl or ssl
    displacement = obj(data, "displacement").get("observed") is True
    mss = obj(data, "mss").get("observed") is True
    array = any(obj(data, k).get("observed") is True for k in ("fvg", "ifvg", "order_block"))
    htf = obj(data, "htf_sponsorship")
    sponsorship = htf.get("verified") is True and htf.get("timeframe") in ("Daily", "H4")
    if not raid: reasons.append("No verified BSL or SSL raid.")
    if not displacement: reasons.append("No verified displacement.")
    if not mss: reasons.append("No verified MSS.")
    if not array: reasons.append("No verified FVG, IFVG, or Order Block.")
    if not sponsorship: reasons.append("Daily/H4 sponsorship is not verified.")
    direction = safe_text(data.get("market_direction"), 30)
    htf_dir = safe_text(htf.get("direction"), 30)
    disp_dir = safe_text(obj(data, "displacement").get("direction"), 30)
    mss_dir = safe_text(obj(data, "mss").get("direction"), 30)
    if direction not in ("Bullish", "Bearish"):
        reasons.append("Market direction is not clearly directional.")
    if sponsorship and htf_dir != direction:
        reasons.append("HTF sponsorship does not align with the proposed direction.")
    for label, value in (("displacement", disp_dir), ("MSS", mss_dir)):
        if value != direction:
            reasons.append(f"{label.capitalize()} direction does not align or is unclear.")
    if not reasons:
        return "A+ CANDIDATE — MANUAL VALIDATION REQUIRED", []
    return "WAIT — NOT CONFIRMED / NO TRADE", reasons

def annotate_chart(img: Image.Image, cv_data: Dict[str, Any], ai: Dict[str, Any]) -> Image.Image:
    out = img.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", max(12, int(w * .014)))
    except Exception:
        font = ImageFont.load_default()

    # Draw subtle vertical ticks at heuristic colored candle columns only.
    cols = cv_data.get("candles", {}).get("columns", [])
    for c in cols:
        x = int(c.get("x_center", -1))
        if 0 <= x < w:
            color = (35, 175, 90) if c.get("color") == "green" else (220, 65, 65)
            draw.line((x, int(h*.84), x, int(h*.86)), fill=color, width=2)

    # No arbitrary horizontal price levels. AI evidence is listed in report,
    # not mapped to pixels unless trustworthy normalized coordinates exist (none requested).
    decision, _ = confirmed_decision(ai)
    banner = "AI VISUAL REVIEW • " + decision
    bbox = draw.textbbox((8, 8), banner, font=font)
    draw.rectangle((5, 5, bbox[2]+10, bbox[3]+10), fill=(20, 25, 32))
    draw.text((10, 8), banner, fill=(255, 215, 70) if decision.startswith("WAIT") else (90, 230, 130), font=font)
    return out

def clean_report(ai: Dict[str, Any], cv_data: Dict[str, Any], metadata: Dict[str, Any],
                 symbol: str, session: str, model: str) -> Dict[str, Any]:
    decision, blockers = confirmed_decision(ai)
    return {
        "app_version": APP_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "symbol": symbol,
        "timeframe": "M15",
        "session": session,
        "model": ai.get("_model_used", model),
        "models_attempted": ai.get("_models_attempted", [model]),
        "provider": "Google Gemini Developer API",
        "decision": decision,
        "mandatory_gate_blockers": blockers,
        "market_direction": ai.get("market_direction", "Neutral"),
        "liquidity_pools": ai.get("liquidity_pools", []),
        "bsl_raid": ai.get("bsl_raid", {}),
        "ssl_raid": ai.get("ssl_raid", {}),
        "displacement": ai.get("displacement", {}),
        "mss": ai.get("mss", {}),
        "bos": ai.get("bos", {}),
        "fvg": ai.get("fvg", {}),
        "ifvg": ai.get("ifvg", {}),
        "order_block": ai.get("order_block", {}),
        "htf_sponsorship": ai.get("htf_sponsorship", {}),
        "ict_profiles": ai.get("ict_profiles", []),
        "market_maker_buy_model": ai.get("market_maker_buy_model", {}),
        "market_maker_sell_model": ai.get("market_maker_sell_model", {}),
        "entry_zone": ai.get("entry_zone"),
        "stop_loss_reference": ai.get("stop_loss_reference"),
        "irl_target": ai.get("irl_target"),
        "erl_target": ai.get("erl_target"),
        "invalidation": ai.get("invalidation"),
        "visual_confidence": ai.get("visual_confidence", "Low"),
        "cv_observations": cv_data,
        "screenshot_metadata": metadata,
        "limitations": ai.get("limitations", []),
        "disclaimer": "Educational chart interpretation, not financial advice. A+ CANDIDATE is not an execution instruction or verified probability. Validate manually; no exact OHLC is derived from pixels."
    }

def show_evidence(label: str, value: Any):
    st.markdown(f"**{label}**")
    if isinstance(value, dict):
        observed = value.get("observed", value.get("verified", False))
        st.write(("Yes" if observed is True else "No / unverified") + (f" — {safe_text(value.get('direction') or value.get('timeframe'), 80)}" if value.get("direction") or value.get("timeframe") else ""))
        if value.get("evidence"):
            st.caption(safe_text(value.get("evidence"), 350))
    else:
        st.write(value if value not in (None, "", []) else "Not verifiable from supplied screenshot.")

st.title("📈 ICT Reversal AI Detector")
st.caption("M15 screenshot analysis • OpenCV visual heuristics + Gemini Vision • Fail-closed A+ gate")

with st.expander("How the detector decides", expanded=False):
    st.markdown("""
    **A+ candidate gate (all required):** BSL/SSL raid + directional displacement + MSS +
    at least one FVG/IFVG/Order Block + verified aligned Daily/H4 sponsorship.

    An M15 screenshot alone cannot prove Daily/H4 sponsorship. Upload a separate H4/Daily screenshot
    to provide visual HTF evidence; text context alone is not independent visual proof. A raid by itself always returns
    **WAIT — NOT CONFIRMED / NO TRADE**.
    """)

with st.sidebar:
    st.header("Configuration")
    model = st.text_input(
        "Primary Gemini model ID",
        value=os.environ.get("GEMINI_MODEL", DEFAULT_MODEL),
        help="Must be an image-capable model enabled for your Google AI Studio project.",
    )
    fallback_default = os.environ.get(
        "GEMINI_FALLBACK_MODELS", ",".join(DEFAULT_FALLBACK_MODELS)
    )
    fallback_text = st.text_input(
        "Backup Gemini model IDs",
        value=fallback_default,
        help="Tried in order if the primary model is overloaded, quota-limited, or unavailable. Gemini models only.",
    )
    fallback_models = [item.strip() for item in fallback_text.split(",") if item.strip()]
    st.caption(
        "Fallback order: primary, then backups. Free quota and model access depend on your Google AI Studio project; "
        "a backup is not guaranteed to be enabled or have free quota for your key."
    )

col1, col2 = st.columns([1, 1])
with col1:
    symbol = st.selectbox("Symbol", ["EURUSD", "GBPUSD", "XAUUSD", "USDJPY", "US30", "NAS100", "BTCUSD", "Other"])
    if symbol == "Other":
        symbol = st.text_input("Enter symbol", value="UNKNOWN")
    session = st.selectbox("Trading session", ["Asia", "London", "New York AM", "New York PM", "Overlap", "Unknown"])
with col2:
    timeframe = st.selectbox("Screenshot timeframe", ["M15"], index=0, disabled=True)
    htf_context = st.text_area("Daily / H4 context (optional)", placeholder="Describe only what you actually observed. Text alone is not visual HTF proof.", height=90)
    htf_upload = st.file_uploader("Optional Daily / H4 screenshot", type=["png", "jpg", "jpeg", "webp"], key="htf_upload")

uploaded = st.file_uploader("Upload TradingView M15 screenshot", type=["png", "jpg", "jpeg", "webp"], help="Use a clear chart screenshot with candles visible.")
if uploaded:
    try:
        raw_bytes = uploaded.getvalue()
        img = Image.open(io.BytesIO(raw_bytes))
        img.verify()
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        if img.width < 320 or img.height < 220:
            st.error("Image is too small. Upload a larger screenshot (at least 320×220).")
            st.stop()
        if len(raw_bytes) > 12 * 1024 * 1024:
            st.error("Image exceeds 12 MB. Resize/compress it and upload again.")
            st.stop()
        st.image(img, caption=f"Original screenshot • {img.width}×{img.height}", use_container_width=True)
        cv_data = cv_observations(img)
        htf_img = None
        htf_tf = "Not supplied"
        if htf_upload is not None:
            try:
                htf_raw = htf_upload.getvalue()
                if len(htf_raw) > 12 * 1024 * 1024:
                    st.error("HTF screenshot exceeds 12 MB.")
                    st.stop()
                htf_img = Image.open(io.BytesIO(htf_raw)).convert("RGB")
                if htf_img.width < 320 or htf_img.height < 220:
                    st.error("HTF screenshot is too small to review.")
                    st.stop()
                htf_tf = st.selectbox("HTF screenshot timeframe", ["H4", "Daily"], key="htf_tf")
                st.image(htf_img, caption=f"HTF context • {htf_tf}", use_container_width=True)
            except Exception as exc:
                st.error(f"HTF image could not be read: {exc}")
                st.stop()
        quality = cv_data["quality"]
        st.caption(f"Screenshot quality: {quality['readability']} • Sharpness heuristic: {quality['sharpness_score']} • Approx. colored candle columns: {cv_data['candles']['approx_candle_columns']}")
        if st.button("🔍 Analyze ICT reversal", type="primary"):
            # Never leave an earlier signal/report visible if this new request fails.
            st.session_state.pop("ict_result", None)
            with st.spinner("Running OpenCV checks and Gemini Vision analysis…"):
                try:
                    ai_data = gemini_analyze(img, symbol, "M15", session, htf_context, cv_data,
                                             model.strip(), htf_img=htf_img, htf_timeframe=htf_tf,
                                             fallback_models=fallback_models)
                    # Hard gate: HTF sponsorship cannot pass without a separate uploaded HTF chart.
                    if htf_img is None:
                        ai_data.setdefault("htf_sponsorship", {})
                        ai_data["htf_sponsorship"]["verified"] = False
                        ai_data["htf_sponsorship"]["evidence"] = (
                            "Unverified: no separate Daily/H4 screenshot was supplied. "
                            "Text context is not independent visual proof."
                        )
                    decision, blockers = confirmed_decision(ai_data)
                    used_model = ai_data.get("_model_used", model.strip())
                    if used_model != model.strip():
                        st.info(f"Primary model was unavailable. Analysis completed using backup model: {used_model}")
                    else:
                        st.success(f"Analysis completed using: {used_model}")
                    report = clean_report(ai_data, cv_data, quality, symbol, session, model.strip())
                    annotated = annotate_chart(img, cv_data, ai_data)
                    st.session_state["ict_result"] = {
                        "report": report,
                        "ai": ai_data,
                        "annotated": annotated,
                    }
                except Exception as exc:
                    msg = str(exc)
                    low = msg.lower()
                    if "503" in msg or "unavailable" in low or "high demand" in low:
                        st.error("Gemini is temporarily overloaded (503 UNAVAILABLE). The app retried automatically. Wait briefly and try again. No trading signal was generated.")
                    elif "429" in msg or "resource_exhausted" in low or "quota" in low or "rate" in low:
                        st.error("Gemini rate limit/quota response (429). The app made limited retries. If your free-tier quota is exhausted, wait for the quota window to reset or check AI Studio Rate Limits. No trading signal was generated.")
                    elif "403" in msg or "permission" in low or "not available" in low:
                        st.error("Gemini access is unavailable for this key/project/model. Check free-tier eligibility, API enablement, and model access in AI Studio. No fallback analysis was generated.")
                    elif "404" in msg or "not found" in low:
                        st.error(f"Configured Gemini models were not found or are unavailable to this project. Check model IDs and project access. Details: {msg}")
                    elif "all configured gemini models failed" in low:
                        st.error("All configured Gemini models are currently unavailable or quota-limited. No trading signal was generated. Wait for recovery or verify model access. Details: " + msg)
                    else:
                        st.error(f"Analysis failed: {msg}")
                    st.stop()
    except Exception as exc:
        st.error(f"Unsupported or unreadable image: {exc}")

result = st.session_state.get("ict_result")
if result:
    report = result["report"]
    ai = result["ai"]
    decision = report["decision"]
    st.divider()
    st.subheader("ICT reversal report")
    if decision.startswith("A+"):
        st.success(decision)
    else:
        st.warning(decision)
    m1, m2, m3 = st.columns(3)
    m1.metric("Direction", safe_text(report["market_direction"], 20) or "Neutral")
    m2.metric("Visual confidence", safe_text(report["visual_confidence"], 20) or "Low")
    m3.metric("Decision", "Candidate" if decision.startswith("A+") else "No trade")
    if report["mandatory_gate_blockers"]:
        st.markdown("**Mandatory evidence missing / not aligned**")
        for reason in report["mandatory_gate_blockers"]:
            st.write(f"• {reason}")
    st.markdown("#### Core evidence")
    ecols = st.columns(2)
    with ecols[0]:
        show_evidence("BSL raid", ai.get("bsl_raid"))
        show_evidence("Displacement", ai.get("displacement"))
        show_evidence("MSS", ai.get("mss"))
        show_evidence("FVG", ai.get("fvg"))
        show_evidence("IFVG", ai.get("ifvg"))
    with ecols[1]:
        show_evidence("SSL raid", ai.get("ssl_raid"))
        show_evidence("BOS", ai.get("bos"))
        show_evidence("Order Block", ai.get("order_block"))
        show_evidence("Daily / H4 sponsorship", ai.get("htf_sponsorship"))
        show_evidence("Market Maker Buy Model", ai.get("market_maker_buy_model"))
        show_evidence("Market Maker Sell Model", ai.get("market_maker_sell_model"))
    st.markdown("#### ICT profile review")
    profiles = ai.get("ict_profiles", [])
    if isinstance(profiles, list):
        for p in profiles:
            if isinstance(p, dict):
                st.write(f"**{safe_text(p.get('profile'), 100)}** — {safe_text(p.get('status'), 40)}")
                if p.get("evidence"):
                    st.caption(safe_text(p.get("evidence"), 250))
    st.markdown("#### Trade planning references")
    plan = [
        ("Entry zone", report.get("entry_zone")),
        ("Stop-loss structural reference", report.get("stop_loss_reference")),
        ("IRL target", report.get("irl_target")),
        ("ERL target", report.get("erl_target")),
        ("Invalidation", report.get("invalidation")),
    ]
    for label, val in plan:
        st.write(f"**{label}:** {val if val else 'Not verifiable — no level supplied.'}")
    st.markdown("#### Annotated screenshot")
    st.image(result["annotated"], use_container_width=True)
    st.caption("Annotations are deliberately conservative: the app marks the analysis banner and approximate candle-color pixel columns only. It does not draw unsupported price levels or claim exact candle OHLC.")
    st.markdown("#### OpenCV observations")
    st.json(report["cv_observations"])
    if report.get("limitations"):
        st.markdown("#### AI-reported limitations")
        for item in report["limitations"]:
            st.write(f"• {safe_text(item, 300)}")
    st.download_button(
        "⬇️ Download JSON report",
        data=json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8"),
        file_name=f"ICT_{re.sub(r'[^A-Za-z0-9_-]+','_',symbol)}_M15_report.json",
        mime="application/json",
        use_container_width=True,
    )

st.divider()
st.markdown("""
<div class="small-note">
<b>Important:</b> This is an experimental visual assistant, not a backtested trading strategy.
It does not read exact market prices from screenshot pixels, cannot independently verify hidden
HTF candles, and cannot establish win rate. An “A+ candidate” still requires human validation.
Never use the output as an automated execution instruction.
</div>
""", unsafe_allow_html=True)

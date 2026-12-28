"""VoxLingua AI — Multilingual Neural Text-to-Speech Converter (12 Languages).

Streamlit web dashboard connecting language management, multilingual text
processing, neural TTS synthesis (Coqui XTTS-v2 & Meta MMS-TTS), authorized
voice conditioning, document-to-speech extraction, and SQLite history.
"""

from __future__ import annotations

import base64
import html
from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from config import (
    APP_NAME,
    APP_SUBTITLE,
    APP_TITLE,
    APP_VERSION,
    DEFAULT_SPEED,
    ENGINE_METADATA,
    GENERATED_AUDIO_DIR,
    LOGO_PATH,
    MAX_SPEED,
    MAX_TEXT_CHARS,
    MIN_SPEED,
    SPEED_STEP,
    STYLES_PATH,
    VOICE_CONSENT_NOTICE,
)
from modules.audio_manager import AudioManager, AudioProcessingError
from modules.document_reader import DocumentReadError, DocumentReader
from modules.history_manager import HistoryDatabaseError, HistoryManager
from modules.language_manager import LanguageManager, UnsupportedLanguageError
from modules.model_loader import ModelLoader
from modules.speech_generator import SpeechGenerationError, SpeechGenerator
from modules.text_processor import TextProcessor
from modules.voice_manager import VoiceManager, VoiceValidationError


# ---------------------------------------------------------------------------
# Page Configuration & Cached Service Initialization
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=f"{APP_NAME} | 12-Language Neural TTS",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def get_services() -> dict[str, Any]:
    """Instantiate and cache shared backend service singletons."""
    lang_mgr = LanguageManager()
    text_proc = TextProcessor()
    model_loader = ModelLoader()
    audio_mgr = AudioManager(output_dir=GENERATED_AUDIO_DIR)
    voice_mgr = VoiceManager(language_manager=lang_mgr)
    history_mgr = HistoryManager()
    doc_reader = DocumentReader(max_chars=MAX_TEXT_CHARS)
    generator = SpeechGenerator(
        language_manager=lang_mgr,
        text_processor=text_proc,
        model_loader=model_loader,
        audio_manager=audio_mgr,
        voice_manager=voice_mgr,
    )
    return {
        "language_manager": lang_mgr,
        "text_processor": text_proc,
        "model_loader": model_loader,
        "audio_manager": audio_mgr,
        "voice_manager": voice_mgr,
        "history_manager": history_mgr,
        "document_reader": doc_reader,
        "speech_generator": generator,
    }


def init_session_state(lang_mgr: LanguageManager) -> None:
    """Initialize required Streamlit session state keys safely."""
    defaults: dict[str, Any] = {
        "active_page": "Home",
        "theme_mode": "Dark",
        "selected_language": "English",
        "selected_engine": lang_mgr.get_default_engine_key("English"),
        "selected_voice": lang_mgr.get_voices_for_language("English", "xtts_v2")[0]["id"],
        "tts_text": lang_mgr.get_sample_text("English"),
        "speed": DEFAULT_SPEED,
        "prefer_gpu": True,
        "cpml_agreed": True,
        "voice_ref_info": None,
        "voice_ref_consent": False,
        "last_result": None,
        "doc_extracted_text": "",
        "doc_meta": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def inject_styles(dark_mode: bool) -> None:
    """Load custom CSS and inject Light/Dark adaptive theme variables."""
    css_text = STYLES_PATH.read_text(encoding="utf-8") if STYLES_PATH.exists() else ""
    if dark_mode:
        theme_vars = """
        <style>
        :root {
            --vl-card-bg: rgba(30, 41, 59, 0.72);
            --vl-border: rgba(148, 163, 184, 0.25);
        }
        .stApp {
            background-color: #0B1120;
            color: #E2E8F0;
        }
        [data-testid="stSidebar"] {
            background-color: #0F172A;
            border-right: 1px solid rgba(148, 163, 184, 0.16);
        }
        </style>
        """
    else:
        theme_vars = """
        <style>
        :root {
            --vl-card-bg: #FFFFFF;
            --vl-border: #CBD5E1;
        }
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
        }
        [data-testid="stSidebar"] {
            background-color: #F1F5F9;
            border-right: 1px solid #E2E8F0;
        }
        </style>
        """
    theme_vars = "\n".join(line.strip() for line in theme_vars.splitlines())
    st.markdown(f"<style>{css_text}</style>\n{theme_vars}", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Reusable UI Components
# ---------------------------------------------------------------------------
def render_hero(title: str, subtitle: str, dark_mode: bool) -> None:
    """Render a rounded gradient hero banner."""
    cls = "vl-hero" if dark_mode else "vl-hero vl-hero-light"
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="vl-hero-title">{html.escape(title)}</div>
            <p class="vl-hero-sub">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    """Render a styled KPI metric card."""
    sub_html = f'<div class="vl-card-sub">{html.escape(subtext)}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="vl-card">
            <div class="vl-card-label">{html.escape(label)}</div>
            <div class="vl-card-value">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_custom_audio_player(wav_bytes: bytes, dark_mode: bool, player_id: str) -> None:
    """Render an HTML5 WAV audio player with explicit Play, Pause/Resume, and Stop controls."""
    b64 = base64.b64encode(wav_bytes).decode("ascii")
    bg = "#0F172A" if dark_mode else "#FFFFFF"
    border = "#334155" if dark_mode else "#CBD5E1"
    text_col = "#F8FAFC" if dark_mode else "#0F172A"
    sub_col = "#94A3B8" if dark_mode else "#475569"
    btn_bg = "#1E293B" if dark_mode else "#F1F5F9"
    safe_id = "".join(c for c in player_id if c.isalnum()) or "vlplayer"

    player_html = f"""
    <div style="background:{bg}; border:1px solid {border}; border-radius:14px; padding:12px 14px; font-family:Inter,sans-serif; color:{text_col};">
        <audio id="audio_{safe_id}" preload="metadata" style="width:100%; height:36px;" controls>
            <source src="data:audio/wav;base64,{b64}" type="audio/wav">
        </audio>
        <div style="display:flex; align-items:center; justify-content:space-between; margin-top:8px; flex-wrap:wrap; gap:8px;">
            <div style="display:flex; gap:8px;">
                <button onclick="vlPlay_{safe_id}()" style="background:#0891B2; color:#fff; border:none; border-radius:8px; padding:6px 12px; font-weight:600; cursor:pointer;">▶ Play / Resume</button>
                <button onclick="vlPause_{safe_id}()" style="background:{btn_bg}; color:{text_col}; border:1px solid {border}; border-radius:8px; padding:6px 12px; font-weight:600; cursor:pointer;">⏸ Pause</button>
                <button onclick="vlStop_{safe_id}()" style="background:#DC2626; color:#fff; border:none; border-radius:8px; padding:6px 12px; font-weight:600; cursor:pointer;">⏹ Stop</button>
            </div>
            <span id="status_{safe_id}" style="font-size:12px; color:{sub_col}; font-weight:500;">Ready</span>
        </div>
    </div>
    <script>
        (function() {{
            const aud = document.getElementById("audio_{safe_id}");
            const stEl = document.getElementById("status_{safe_id}");
            window.vlPlay_{safe_id} = function() {{
                if (aud) {{ aud.play(); stEl.textContent = "Playing..."; }}
            }};
            window.vlPause_{safe_id} = function() {{
                if (aud) {{ aud.pause(); stEl.textContent = "Paused"; }}
            }};
            window.vlStop_{safe_id} = function() {{
                if (aud) {{ aud.pause(); aud.currentTime = 0; stEl.textContent = "Stopped"; }}
            }};
            if (aud) {{
                aud.addEventListener("ended", () => {{ stEl.textContent = "Finished"; }});
                aud.addEventListener("play", () => {{ stEl.textContent = "Playing..."; }});
                aud.addEventListener("pause", () => {{
                    if (aud.currentTime > 0 && !aud.ended) stEl.textContent = "Paused";
                }});
            }}
        }})();
    </script>
    """
    components.html(player_html, height=112)


def sync_language_selection(lang_mgr: LanguageManager, new_language: str) -> None:
    """Update selected language and reset engine/voice cleanly to valid defaults."""
    st.session_state["selected_language"] = new_language
    usable = lang_mgr.get_usable_engine_keys(new_language)
    default_eng = lang_mgr.get_default_engine_key(new_language)
    if st.session_state.get("selected_engine") not in usable:
        st.session_state["selected_engine"] = default_eng

    voices = lang_mgr.get_voices_for_language(new_language, st.session_state["selected_engine"])
    voice_ids = [v["id"] for v in voices]
    if st.session_state.get("selected_voice") not in voice_ids and voice_ids:
        st.session_state["selected_voice"] = voice_ids[0]

    # Clear incompatible voice reference if switching to non-cloning engine
    if not lang_mgr.select_engine(new_language, st.session_state["selected_engine"]).voice_reference_supported:
        st.session_state["voice_ref_info"] = None


def execute_synthesis_and_record(
    services: dict[str, Any],
    text: str,
    language_name: str,
    engine_key: str,
    voice_id: str,
    speed: float,
    speaker_wav_path: Path | None,
) -> None:
    """Run neural TTS generation with progress indicator and persist SQLite history."""
    generator: SpeechGenerator = services["speech_generator"]
    history_mgr: HistoryManager = services["history_manager"]

    progress_bar = st.progress(0.0, text="Initializing synthesis pipeline...")

    def _on_progress(pct: float, msg: str) -> None:
        progress_bar.progress(pct, text=msg)

    try:
        result = generator.synthesize(
            text=text,
            language_name=language_name,
            engine_key=engine_key,
            voice_id=voice_id,
            speaker_wav_path=speaker_wav_path,
            speed=speed,
            prefer_gpu=st.session_state["prefer_gpu"],
            tos_agreed=st.session_state["cpml_agreed"],
            progress_callback=_on_progress,
        )
        history_mgr.insert_generation(
            {
                "text_preview": result.processed_text.preview,
                "language": result.selection.language_name,
                "language_code": result.selection.language_code,
                "ai_engine_name": result.selection.engine_name,
                "model_identifier": result.selection.model_id,
                "voice_identifier": result.voice_identifier,
                "audio_filename": result.audio_info.filename,
                "audio_duration": result.audio_info.duration_seconds,
                "file_size": result.audio_info.file_size_bytes,
                "speed": result.speed,
                "char_count": result.processed_text.char_count,
                "word_count": result.processed_text.word_count,
                "voice_ref_used": result.voice_ref_used,
            }
        )
        st.session_state["last_result"] = result
        progress_bar.empty()
        st.success(
            f"Generated {result.selection.language_name} speech in {result.generation_time_seconds:.2f}s "
            f"using {result.selection.engine_name} ({result.device_info.device_label})."
        )
        for warn in result.warnings:
            st.warning(warn)
    except (SpeechGenerationError, HistoryDatabaseError) as exc:
        progress_bar.empty()
        st.error(str(exc))
    except Exception:
        progress_bar.empty()
        st.error("An unexpected error occurred during speech generation. Please check your inputs and retry.")


def render_synthesis_output(services: dict[str, Any], dark_mode: bool) -> None:
    """Display generated audio player, waveform visualization, metadata, and WAV download."""
    result = st.session_state.get("last_result")
    if result is None:
        return

    audio_mgr: AudioManager = services["audio_manager"]
    info = result.audio_info
    if not info.file_path.exists():
        st.warning("The last generated WAV file is no longer available on disk.")
        return

    try:
        wav_bytes = audio_mgr.read_wav_bytes(info.file_path)
    except AudioProcessingError as exc:
        st.error(str(exc))
        return

    st.markdown("### Generated Audio Output")
    c_meta1, c_meta2, c_meta3, c_meta4 = st.columns(4)
    with c_meta1:
        render_kpi_card("Language", f"{result.selection.language_name} ({result.selection.language_code})", result.selection.native_name)
    with c_meta2:
        render_kpi_card("AI Engine", result.selection.engine_name, result.selection.model_id.split("/")[-1])
    with c_meta3:
        render_kpi_card("Duration", audio_mgr.format_duration(info.duration_seconds), f"{info.sample_rate} Hz • {info.subtype}")
    with c_meta4:
        render_kpi_card("File Size", info.file_size_formatted, f"Voice: {result.voice_identifier[:24]}")

    render_custom_audio_player(wav_bytes, dark_mode=dark_mode, player_id=info.filename)

    col_dl, col_info = st.columns([1, 2])
    with col_dl:
        st.download_button(
            label="⬇ Download WAV Audio",
            data=wav_bytes,
            file_name=info.filename,
            mime="audio/wav",
            type="primary",
            use_container_width=True,
        )
    with col_info:
        st.caption(
            f"File: `{info.filename}` | Segments: {len(result.processed_text.segments)} | "
            f"Speed: {result.speed:.2f}x | Compute: {result.device_info.device_label}"
        )

    try:
        wave_png = audio_mgr.generate_waveform_image(
            info.file_path,
            dark_theme=dark_mode,
            title=f"Audio Waveform — {result.selection.language_name} ({info.duration_seconds:.2f}s)",
        )
        st.image(wave_png, caption="Time-Domain Speech Waveform", use_container_width=True)
    except AudioProcessingError:
        pass


# ---------------------------------------------------------------------------
# Dashboard Pages
# ---------------------------------------------------------------------------
def page_home(services: dict[str, Any], dark_mode: bool) -> None:
    """Render Home dashboard overview, KPIs, quick TTS widget, and statistics."""
    lang_mgr: LanguageManager = services["language_manager"]
    history_mgr: HistoryManager = services["history_manager"]
    audio_mgr: AudioManager = services["audio_manager"]
    model_loader: ModelLoader = services["model_loader"]

    render_hero(
        f"{APP_NAME} — Multilingual Neural Speech Studio",
        f"{APP_TITLE} • Supporting 12 verified global & Indian languages via Coqui XTTS-v2 and Meta MMS-TTS (VITS).",
        dark_mode=dark_mode,
    )

    metrics = history_mgr.get_summary_metrics()
    device_info = model_loader.detect_device(prefer_gpu=st.session_state["prefer_gpu"])
    sel = lang_mgr.select_engine(st.session_state["selected_language"], st.session_state["selected_engine"])

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_kpi_card("Supported Languages", "12", "6 Global/Indo-Aryan + 6 Regional Indic")
    with col2:
        render_kpi_card(
            "Generated Audio Files",
            str(metrics["total_generations"]),
            f"Total Duration: {audio_mgr.format_duration(metrics['total_duration_seconds'])}",
        )
    with col3:
        render_kpi_card("Selected Language", f"{sel.language_name} ({sel.language_code})", sel.native_name)
    with col4:
        render_kpi_card("Selected AI Engine", sel.engine_name, device_info.device_label)

    st.markdown("---")
    left_col, right_col = st.columns([1.35, 1.0], gap="large")

    with left_col:
        st.subheader("Quick Speech Generation")
        chosen_lang = st.selectbox(
            "Select Language",
            options=lang_mgr.get_supported_languages(),
            index=lang_mgr.get_supported_languages().index(st.session_state["selected_language"]),
            key="home_quick_lang",
        )
        if chosen_lang != st.session_state["selected_language"]:
            sync_language_selection(lang_mgr, chosen_lang)
            st.session_state["tts_text"] = lang_mgr.get_sample_text(chosen_lang)
            st.rerun()

        quick_sel = lang_mgr.select_engine(chosen_lang, st.session_state["selected_engine"])
        st.markdown(
            f'<span class="vl-badge vl-badge-cyan">Engine: {html.escape(quick_sel.engine_name)}</span>'
            f'<span class="vl-badge vl-badge-violet">Voice: {html.escape(st.session_state["selected_voice"])}</span>',
            unsafe_allow_html=True,
        )

        quick_text = st.text_area(
            "Quick Input Text",
            value=st.session_state["tts_text"],
            height=130,
            max_chars=MAX_TEXT_CHARS,
            key="home_quick_text_area",
        )
        st.session_state["tts_text"] = quick_text

        b1, b2 = st.columns(2)
        with b1:
            if st.button("🔊 Generate Quick Speech", type="primary", use_container_width=True):
                execute_synthesis_and_record(
                    services=services,
                    text=quick_text,
                    language_name=chosen_lang,
                    engine_key=st.session_state["selected_engine"],
                    voice_id=st.session_state["selected_voice"],
                    speed=st.session_state["speed"],
                    speaker_wav_path=None,
                )
        with b2:
            if st.button("🎛 Open Full TTS Studio", use_container_width=True):
                st.session_state["active_page"] = "Text-to-Speech"
                st.rerun()

    with right_col:
        st.subheader("Recent Generations")
        recent = history_mgr.get_history(limit=4)
        if not recent:
            st.info("No generations recorded yet. Click **Generate Quick Speech** to create your first WAV file.")
        else:
            for item in recent:
                with st.container(border=True):
                    st.markdown(
                        f"**{item['language']}** (`{item['language_code']}`) • "
                        f"*{item['ai_engine_name']}* • {audio_mgr.format_duration(item['audio_duration'])}"
                    )
                    st.caption(f"{item['text_preview']} — {item['generation_timestamp']}")
                    if item["file_exists"]:
                        st.audio(item["audio_path"], format="audio/wav")

    render_synthesis_output(services, dark_mode=dark_mode)

    stats = history_mgr.get_language_statistics()
    if stats:
        st.markdown("---")
        st.subheader("Language-Wise Generation Statistics")
        chart_data = {row["language"]: row["generation_count"] for row in stats}
        st.bar_chart(chart_data)


def page_tts_studio(services: dict[str, Any], dark_mode: bool) -> None:
    """Render the full Text-to-Speech workspace."""
    lang_mgr: LanguageManager = services["language_manager"]
    voice_mgr: VoiceManager = services["voice_manager"]

    render_hero(
        "Text-to-Speech Synthesis Studio",
        "Enter native Unicode text, choose a verified neural engine and voice, optionally condition with an authorized speaker clip, and download studio-grade WAV audio.",
        dark_mode=dark_mode,
    )

    col_ctrl, col_input = st.columns([1.0, 1.45], gap="large")

    with col_ctrl:
        st.markdown("#### 1. Language & Engine")
        languages = lang_mgr.get_supported_languages()
        selected_lang = st.selectbox(
            "Target Language (12 Supported)",
            options=languages,
            index=languages.index(st.session_state["selected_language"]),
            format_func=lambda name: f"{name} — {lang_mgr.get_language_info(name)['native_name']} ({lang_mgr.get_language_info(name)['code']})",
        )
        if selected_lang != st.session_state["selected_language"]:
            sync_language_selection(lang_mgr, selected_lang)
            st.rerun()

        engines = lang_mgr.get_available_engines(selected_lang)
        usable_keys = [e["engine_key"] for e in engines if e["available"]]
        eng_labels = {
            e["engine_key"]: f"{e['engine_name']} {'(Primary)' if e['is_default'] else '(Lightweight)'}"
            for e in engines
            if e["available"]
        }

        chosen_eng = st.radio(
            "AI TTS Engine",
            options=usable_keys,
            index=usable_keys.index(st.session_state["selected_engine"]) if st.session_state["selected_engine"] in usable_keys else 0,
            format_func=lambda k: eng_labels[k],
        )
        st.session_state["selected_engine"] = chosen_eng

        # Show explicit unavailability status for non-supported engines
        for eng in engines:
            if not eng["available"]:
                st.caption(f"⚠️ {eng['engine_name']}: {eng['status']}")

        selection = lang_mgr.select_engine(selected_lang, chosen_eng)

        st.markdown("#### 2. Voice & Speed Settings")
        voices = voice_mgr.get_voices(selected_lang, chosen_eng)
        voice_map = {v["id"]: f"{v['label']} — {v['style']}" for v in voices}
        voice_ids = list(voice_map.keys())
        cur_voice = st.session_state.get("selected_voice")
        if cur_voice not in voice_ids:
            cur_voice = voice_ids[0]
        selected_voice = st.selectbox(
            "Available AI Voice",
            options=voice_ids,
            index=voice_ids.index(cur_voice),
            format_func=lambda vid: voice_map[vid],
        )
        st.session_state["selected_voice"] = selected_voice

        speed = st.slider(
            "Speech Speed",
            min_value=MIN_SPEED,
            max_value=MAX_SPEED,
            value=float(st.session_state["speed"]),
            step=SPEED_STEP,
            format="%.2fx",
        )
        st.session_state["speed"] = speed

        # Voice-reference conditioning (only when supported by engine)
        st.markdown("#### 3. Authorized Voice Reference")
        ref_path_to_use: Path | None = None
        if selection.voice_reference_supported:
            use_ref = st.toggle(
                "Use Authorized Reference Voice Clip",
                value=st.session_state.get("voice_ref_info") is not None,
            )
            if use_ref:
                st.markdown(
                    f'<div class="vl-notice-box">{html.escape(VOICE_CONSENT_NOTICE)}</div>',
                    unsafe_allow_html=True,
                )
                consent = st.checkbox(
                    "I confirm explicit speaker authorization / ownership",
                    value=bool(st.session_state.get("voice_ref_consent", False)),
                )
                st.session_state["voice_ref_consent"] = consent
                uploaded_ref = st.file_uploader(
                    "Upload Reference Audio (WAV, MP3, FLAC, OGG • 3–60s)",
                    type=["wav", "mp3", "flac", "ogg"],
                    key="tts_ref_uploader",
                )
                if uploaded_ref is not None:
                    if st.button("Validate & Attach Reference Clip", use_container_width=True):
                        try:
                            ref_info = voice_mgr.validate_and_save_reference(
                                file_obj=uploaded_ref,
                                filename=uploaded_ref.name,
                                consent_confirmed=consent,
                                language_name=selected_lang,
                                engine_key=chosen_eng,
                            )
                            st.session_state["voice_ref_info"] = ref_info
                            st.success(f"Reference attached ({ref_info.duration_seconds}s @ 24kHz WAV).")
                        except VoiceValidationError as exc:
                            st.error(str(exc))

                active_ref = st.session_state.get("voice_ref_info")
                if active_ref is not None and active_ref.file_path.exists():
                    ref_path_to_use = active_ref.file_path
                    st.caption(f"Active Reference: `{active_ref.original_filename}` ({active_ref.duration_seconds}s)")
                    if st.button("Remove Reference Clip", use_container_width=True):
                        voice_mgr.delete_voice_reference(active_ref.file_path)
                        st.session_state["voice_ref_info"] = None
                        st.rerun()
        else:
            st.info(
                f"Voice-reference conditioning is not supported by {selection.engine_name} "
                f"for {selection.language_name}. Using native neural speaker."
            )

    with col_input:
        st.markdown("#### Text Input")
        t_btn1, t_btn2 = st.columns(2)
        with t_btn1:
            if st.button(f"Load {selected_lang} Sample Text", use_container_width=True):
                st.session_state["tts_text"] = lang_mgr.get_sample_text(selected_lang)
                st.rerun()
        with t_btn2:
            if st.button("Clear Text", use_container_width=True):
                st.session_state["tts_text"] = ""
                st.rerun()

        user_text = st.text_area(
            f"Enter or paste text in {selected_lang} ({selection.native_name})",
            value=st.session_state["tts_text"],
            height=240,
            max_chars=MAX_TEXT_CHARS,
            placeholder=f"Type or paste {selected_lang} text here...",
        )
        st.session_state["tts_text"] = user_text

        char_cnt, word_cnt = TextProcessor.count_stats(user_text.strip())
        st.markdown(
            f'<span class="vl-badge vl-badge-cyan">Characters: {char_cnt} / {MAX_TEXT_CHARS}</span>'
            f'<span class="vl-badge vl-badge-violet">Words: {word_cnt}</span>'
            f'<span class="vl-badge vl-badge-green">Model: {html.escape(selection.model_id)}</span>',
            unsafe_allow_html=True,
        )

        # Live script compatibility hint before generation
        if user_text.strip():
            for warn in TextProcessor.check_script_compatibility(user_text.strip(), selected_lang):
                st.warning(warn)

        if selection.engine_key == "xtts_v2":
            st.session_state["cpml_agreed"] = st.checkbox(
                "I acknowledge Coqui XTTS-v2 CPML non-commercial academic license terms.",
                value=bool(st.session_state.get("cpml_agreed", True)),
            )

        if st.button("🎙️ Generate Speech", type="primary", use_container_width=True):
            execute_synthesis_and_record(
                services=services,
                text=user_text,
                language_name=selected_lang,
                engine_key=chosen_eng,
                voice_id=selected_voice,
                speed=speed,
                speaker_wav_path=ref_path_to_use,
            )

    render_synthesis_output(services, dark_mode=dark_mode)


def page_language_selection(services: dict[str, Any], dark_mode: bool) -> None:
    """Display verified 12-language matrix, script details, and quick selector."""
    lang_mgr: LanguageManager = services["language_manager"]
    render_hero(
        "12-Language Verification & Engine Matrix",
        "Every language maps strictly to verified neural TTS engines with authentic Unicode support and explicit unavailability reporting.",
        dark_mode=dark_mode,
    )

    matrix = lang_mgr.get_language_matrix()
    st.dataframe(matrix, use_container_width=True, hide_index=True)

    st.markdown("### Explore Languages & Load Sample")
    cols = st.columns(3)
    for idx, name in enumerate(lang_mgr.get_supported_languages()):
        info = lang_mgr.get_language_info(name)
        default_eng = info["engines"][info["default_engine"]]
        with cols[idx % 3]:
            with st.container(border=True):
                st.markdown(f"#### {info['order']}. {info['name']} ({info['native_name']})")
                st.caption(
                    f"Code: `{info['code']}` / `{info['iso_639_3']}` • Script: **{info['script_name']}**"
                )
                st.markdown(
                    f'<span class="vl-badge vl-badge-cyan">{html.escape(default_eng["engine_name"])}</span>'
                    f'<span class="vl-badge vl-badge-green">{default_eng["sample_rate"]} Hz</span>',
                    unsafe_allow_html=True,
                )
                st.write(info["sample_text"][:95] + ("..." if len(info["sample_text"]) > 95 else ""))
                if st.button(f"Select {info['name']}", key=f"lang_pick_{info['code']}", use_container_width=True):
                    sync_language_selection(lang_mgr, info["name"])
                    st.session_state["tts_text"] = info["sample_text"]
                    st.session_state["active_page"] = "Text-to-Speech"
                    st.rerun()


def page_voice_settings(services: dict[str, Any], dark_mode: bool) -> None:
    """Manage voice catalog, authorized voice-reference uploads, and compute hardware."""
    lang_mgr: LanguageManager = services["language_manager"]
    voice_mgr: VoiceManager = services["voice_manager"]
    model_loader: ModelLoader = services["model_loader"]

    render_hero(
        "Voice Settings & Compute Configuration",
        "Inspect language-specific neural voices, manage authorized speaker-reference recordings, and configure CPU/GPU model caching.",
        dark_mode=dark_mode,
    )

    col_left, col_right = st.columns(2, gap="large")

    with col_left:
        st.subheader("Authorized Voice-Reference Conditioning")
        st.markdown(
            f'<div class="vl-notice-box">{html.escape(VOICE_CONSENT_NOTICE)}</div>',
            unsafe_allow_html=True,
        )
        consent = st.checkbox(
            "I confirm I have permission to use the uploaded voice recording",
            value=bool(st.session_state.get("voice_ref_consent", False)),
            key="vs_consent_cb",
        )
        st.session_state["voice_ref_consent"] = consent

        up_voice = st.file_uploader(
            "Upload Authorized Speaker Clip (WAV/MP3/FLAC/OGG, 3–60s)",
            type=["wav", "mp3", "flac", "ogg"],
            key="vs_uploader",
        )
        if up_voice is not None and st.button("Validate & Prepare Voice Reference", type="primary"):
            try:
                ref_info = voice_mgr.validate_and_save_reference(
                    file_obj=up_voice,
                    filename=up_voice.name,
                    consent_confirmed=consent,
                )
                st.session_state["voice_ref_info"] = ref_info
                st.success(
                    f"Validated '{ref_info.original_filename}' ({ref_info.duration_seconds}s) "
                    "and converted to 24 kHz mono WAV for XTTS-v2."
                )
            except VoiceValidationError as exc:
                st.error(str(exc))

        active_ref = st.session_state.get("voice_ref_info")
        if active_ref is not None and active_ref.file_path.exists():
            st.audio(str(active_ref.file_path), format="audio/wav")
            st.caption(f"Stored safely as `{active_ref.filename}` ({active_ref.duration_seconds}s @ 24kHz)")

        if st.button("🧹 Clear All Stored Uploaded Voice Clips", use_container_width=True):
            removed = voice_mgr.clear_uploaded_voices()
            st.session_state["voice_ref_info"] = None
            st.info(f"Removed {removed} stored voice-reference file(s).")

    with col_right:
        st.subheader("Hardware Compute & Model Cache")
        dev = model_loader.detect_device(prefer_gpu=st.session_state["prefer_gpu"])
        render_kpi_card(
            "Active Inference Device",
            dev.device_label,
            f"RAM: {dev.available_ram_gb:.2f} GB free / {dev.total_ram_gb:.2f} GB total",
        )
        prefer_gpu = st.toggle(
            "Prefer CUDA GPU when available (automatically falls back to CPU)",
            value=bool(st.session_state["prefer_gpu"]),
        )
        st.session_state["prefer_gpu"] = prefer_gpu

        cache_info = model_loader.get_cache_status()
        st.write("**Cached XTTS-v2 Models:**", cache_info["xtts_loaded"] or "None")
        st.write("**Cached MMS-TTS Models:**", cache_info["mms_loaded"] or "None")

        if st.button("♻ Unload Cached AI Models (Free RAM)", use_container_width=True):
            model_loader.clear_cache("all")
            st.success("Cleared in-memory model cache and freed RAM.")

        st.subheader("Built-In Voices for Selected Language")
        cur_lang = st.session_state["selected_language"]
        cur_eng = st.session_state["selected_engine"]
        voices = lang_mgr.get_voices_for_language(cur_lang, cur_eng)
        st.dataframe(voices, use_container_width=True, hide_index=True)


def page_audio_history(services: dict[str, Any], dark_mode: bool) -> None:
    """Display, play, download, and delete SQLite generation history records."""
    history_mgr: HistoryManager = services["history_manager"]
    audio_mgr: AudioManager = services["audio_manager"]
    lang_mgr: LanguageManager = services["language_manager"]

    render_hero(
        "Audio Generation History",
        "Browse, replay, download WAV files, inspect synthesis metadata, and manage your SQLite history.",
        dark_mode=dark_mode,
    )

    f_col1, f_col2, f_col3 = st.columns([1.2, 1.5, 1.0])
    with f_col1:
        filter_lang = st.selectbox(
            "Filter by Language",
            options=["All"] + lang_mgr.get_supported_languages(),
        )
    with f_col2:
        search_q = st.text_input("Search text preview", placeholder="Type keyword...")
    with f_col3:
        st.write("")
        st.write("")
        if st.button("🗑 Clear All History", use_container_width=True):
            count = history_mgr.clear_all_history(delete_audio_files=True)
            st.success(f"Cleared {count} history record(s) and audio files.")
            st.rerun()

    records = history_mgr.get_history(language_filter=filter_lang)
    if search_q.strip():
        q_low = search_q.strip().lower()
        records = [r for r in records if q_low in r["text_preview"].lower()]

    if not records:
        st.info("No matching generation records found.")
        return

    for rec in records:
        with st.container(border=True):
            c1, c2, c3 = st.columns([2.2, 1.2, 0.9])
            with c1:
                st.markdown(
                    f"**#{rec['id']} • {rec['language']} (`{rec['language_code']}`)** — *{rec['ai_engine_name']}*"
                )
                st.write(rec["text_preview"])
                st.caption(
                    f"Model: `{rec['model_identifier']}` | Voice: `{rec['voice_identifier']}` | "
                    f"Speed: {rec['speed']:.2f}x | Generated: {rec['generation_timestamp']}"
                )
            with c2:
                st.caption(
                    f"File: `{rec['audio_filename']}`\n\n"
                    f"Duration: **{audio_mgr.format_duration(rec['audio_duration'])}** | "
                    f"Size: **{audio_mgr.format_file_size(rec['file_size'])}**"
                )
                if rec["file_exists"]:
                    st.audio(rec["audio_path"], format="audio/wav")
                else:
                    st.warning("WAV file missing on disk.")
            with c3:
                if rec["file_exists"]:
                    try:
                        wav_bytes = audio_mgr.read_wav_bytes(rec["audio_path"])
                        st.download_button(
                            "⬇ Download",
                            data=wav_bytes,
                            file_name=rec["audio_filename"],
                            mime="audio/wav",
                            key=f"dl_hist_{rec['id']}",
                            use_container_width=True,
                        )
                    except AudioProcessingError:
                        pass
                if st.button("🗑 Delete", key=f"del_hist_{rec['id']}", use_container_width=True):
                    history_mgr.delete_record(rec["id"], delete_audio_file=True)
                    st.rerun()


def page_document_to_speech(services: dict[str, Any], dark_mode: bool) -> None:
    """Upload PDF or TXT documents, extract text cleanly, and synthesize speech."""
    doc_reader: DocumentReader = services["document_reader"]
    lang_mgr: LanguageManager = services["language_manager"]

    render_hero(
        "Document-to-Speech Converter (PDF & TXT)",
        "Upload plain text (.txt) or multi-page PDF (.pdf) files to extract clean Unicode text and convert documents into downloadable WAV speech.",
        dark_mode=dark_mode,
    )

    uploaded_doc = st.file_uploader(
        "Upload Document (.pdf or .txt, max 20 MB)",
        type=["pdf", "txt"],
        key="doc_uploader",
    )

    if uploaded_doc is not None:
        try:
            extraction = doc_reader.extract_from_file_obj(uploaded_doc, uploaded_doc.name)
            st.session_state["doc_extracted_text"] = extraction.extracted_text
            st.session_state["doc_meta"] = extraction
            st.success(
                f"Extracted {extraction.char_count} characters ({extraction.word_count} words) "
                f"from {extraction.file_type} ({extraction.page_count} page(s))."
            )
            if extraction.truncated:
                st.warning(
                    f"Document exceeded {MAX_TEXT_CHARS} characters and was safely truncated to {MAX_TEXT_CHARS} characters."
                )
        except DocumentReadError as exc:
            st.error(str(exc))

    doc_text = st.text_area(
        "Extracted Document Text (Editable before synthesis)",
        value=st.session_state.get("doc_extracted_text", ""),
        height=230,
        max_chars=MAX_TEXT_CHARS,
    )
    st.session_state["doc_extracted_text"] = doc_text

    c1, c2, c3 = st.columns(3)
    with c1:
        doc_lang = st.selectbox(
            "Speech Language",
            options=lang_mgr.get_supported_languages(),
            index=lang_mgr.get_supported_languages().index(st.session_state["selected_language"]),
            key="doc_lang_select",
        )
    with c2:
        usable = lang_mgr.get_usable_engine_keys(doc_lang)
        doc_eng = st.selectbox(
            "AI TTS Engine",
            options=usable,
            format_func=lambda k: ENGINE_METADATA[k]["display_name"],
            key="doc_eng_select",
        )
    with c3:
        doc_speed = st.slider(
            "Reading Speed",
            min_value=MIN_SPEED,
            max_value=MAX_SPEED,
            value=1.0,
            step=SPEED_STEP,
            key="doc_speed_slider",
        )

    voices = lang_mgr.get_voices_for_language(doc_lang, doc_eng)
    doc_voice = st.selectbox(
        "Voice",
        options=[v["id"] for v in voices],
        format_func=lambda vid: next(v["label"] for v in voices if v["id"] == vid),
        key="doc_voice_select",
    )

    if st.button("📄 Convert Document to Speech", type="primary", use_container_width=True):
        execute_synthesis_and_record(
            services=services,
            text=doc_text,
            language_name=doc_lang,
            engine_key=doc_eng,
            voice_id=doc_voice,
            speed=doc_speed,
            speaker_wav_path=None,
        )

    render_synthesis_output(services, dark_mode=dark_mode)


def page_about(services: dict[str, Any], dark_mode: bool) -> None:
    """Display project overview, verified engine licenses, architecture, and references."""
    render_hero(
        f"About {APP_NAME} (v{APP_VERSION})",
        "Final-Year Academic Software Architecture: Modular 12-Language Neural Text-to-Speech System",
        dark_mode=dark_mode,
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader("Verified Neural TTS Engines")
        for key, meta in ENGINE_METADATA.items():
            with st.container(border=True):
                st.markdown(f"#### {meta['display_name']}")
                st.write(f"**Model Identifier:** `{meta['model_id']}`")
                st.write(f"**Architecture:** {meta['architecture']}")
                st.write(f"**License:** {meta['license']}")
                st.write(f"**Sample Rate:** {meta['sample_rate']} Hz")
                st.write(f"**Voice Conditioning:** {'Supported' if meta['voice_reference_supported'] else 'Not Supported'}")
                st.write(f"**Docs:** {meta['docs_url']}")

    with c2:
        st.subheader("System Modules & Architecture")
        st.markdown(
            """
            - **UI Layer (`app.py`, `assets/styles.css`)**: Responsive 7-section Streamlit dashboard with Dark/Light themes, live waveform plotting, and custom audio playback controls.
            - **Configuration (`config.py`)**: Centralized 12-language to engine mapping, official codes, sample texts, and license boundaries.
            - **Language & Text Pipeline (`language_manager.py`, `text_processor.py`, `document_reader.py`)**: Unicode NFC validation, Indic ZWJ/ZWNJ preservation, number normalization, sentence segmentation, and TXT/PDF extraction.
            - **Deep Learning Inference (`model_loader.py`, `speech_generator.py`)**: Automatic CPU/CUDA detection, memory-aware LRU caching, Coqui XTTS-v2, and Meta MMS-TTS VITS inference.
            - **Audio & Persistence (`audio_manager.py`, `voice_manager.py`, `history_manager.py`)**: 16-bit PCM WAV export, fade/pause concatenation, ethical speaker consent validation, and parameterized SQLite logging.
            """
        )
        st.subheader("Ethical AI & Licensing Compliance")
        st.info(
            "Both Coqui XTTS-v2 (CPML) and Meta MMS-TTS (CC-BY-NC-4.0) are restricted to non-commercial "
            "research and academic use. Voice-reference conditioning strictly requires explicit speaker authorization."
        )


# ---------------------------------------------------------------------------
# Main Application Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    services = get_services()
    lang_mgr: LanguageManager = services["language_manager"]
    init_session_state(lang_mgr)

    dark_mode = st.session_state["theme_mode"] == "Dark"
    inject_styles(dark_mode=dark_mode)

    with st.sidebar:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=92)
        st.title(APP_NAME)
        st.caption(APP_SUBTITLE)

        theme_choice = st.radio(
            "Interface Theme",
            options=["Dark", "Light"],
            index=0 if dark_mode else 1,
            horizontal=True,
        )
        if theme_choice != st.session_state["theme_mode"]:
            st.session_state["theme_mode"] = theme_choice
            st.rerun()

        st.markdown("---")
        pages = [
            "Home",
            "Text-to-Speech",
            "Language Selection",
            "Voice Settings",
            "Audio History",
            "Document-to-Speech",
            "About Project",
        ]
        nav_page = st.radio(
            "Navigation",
            options=pages,
            index=pages.index(st.session_state["active_page"]),
        )
        if nav_page != st.session_state["active_page"]:
            st.session_state["active_page"] = nav_page
            st.rerun()

        st.markdown("---")
        cur_sel = lang_mgr.select_engine(
            st.session_state["selected_language"],
            st.session_state["selected_engine"],
        )
        st.caption(
            f"**Active Language:** {cur_sel.language_name} (`{cur_sel.language_code}`)\n\n"
            f"**Active Engine:** {cur_sel.engine_name}"
        )

    page_handlers = {
        "Home": page_home,
        "Text-to-Speech": page_tts_studio,
        "Language Selection": page_language_selection,
        "Voice Settings": page_voice_settings,
        "Audio History": page_audio_history,
        "Document-to-Speech": page_document_to_speech,
        "About Project": page_about,
    }
    handler = page_handlers.get(st.session_state["active_page"], page_home)
    handler(services, dark_mode)


if __name__ == "__main__":
    main()

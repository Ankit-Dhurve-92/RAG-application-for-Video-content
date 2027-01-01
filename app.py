"""AI Video Assistant. Run from the project root: python -m streamlit run app.py"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import shutil
import sys
import time
import wave
from html import escape
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
load_dotenv(ROOT / ".env")  # before core.transcriber is imported

LIBRARY = ROOT / "video_library"
Segment = tuple[float, str]
Record = dict[str, Any]



# ---------- theme ----------
CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');
.stApp{background:radial-gradient(900px 500px at 85% -10%,#2a1f6b55,transparent),#0B0F1D;font-family:Inter,sans-serif}
h1,h2,h3,h4,.brand{font-family:'Plus Jakarta Sans',Inter,sans-serif!important;letter-spacing:-.02em}
.block-container{max-width:1120px;padding-top:3.5rem}
[data-testid="stSidebar"]{background:#090C17;border-right:1px solid #ffffff12}
[data-testid="stSidebar"] button{justify-content:flex-start;border:0;background:transparent;color:#A7AECB}
[data-testid="stSidebar"] button>div{justify-content:flex-start}
[data-testid="stSidebar"] button:hover{background:#ffffff0d;color:#fff}
[data-testid="stSidebar"] button[kind="primary"]{background:#7c6cff26;color:#fff;box-shadow:inset 2px 0 #7C6CFF}
.stButton button,.stDownloadButton button{border-radius:10px;transition:.2s}
.block-container button[kind="primary"]{background:linear-gradient(100deg,#7C3AED,#4F46E5,#2563EB);border:0;color:#fff;min-height:2.9rem}
.block-container button:hover{transform:translateY(-1px);box-shadow:0 8px 24px #4f46e540}
[class*="st-key-card"]{background:#ffffff08;backdrop-filter:blur(14px);border:1px solid #ffffff14;border-radius:18px;padding:1.25rem;box-shadow:0 12px 32px #0004}
.stTextInput input{min-height:3rem;font-size:1rem}
[data-testid="stFileUploaderDropzone"]{border:1px dashed #7c6cff80;background:#7c6cff0a;border-radius:14px}
[data-testid="stChatMessage"]{border:1px solid #ffffff12;border-radius:16px;padding:1rem;background:#ffffff08}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]),[class*="st-key-user"] [data-testid="stChatMessage"]{background:#4f46e52e;border-color:#7c6cff55;margin-left:12%}
.brand{display:flex;gap:.7rem;align-items:center;font-weight:800;margin-bottom:1rem}
.logo{display:flex;gap:3px;align-items:center;justify-content:center;width:38px;height:38px;border-radius:11px;background:linear-gradient(135deg,#7C3AED,#2563EB)}
.logo i{width:3px;height:10px;border-radius:2px;background:#fff}.logo i:nth-child(2){height:22px}.logo i:nth-child(3){height:15px}
.hero h1{font-size:clamp(2rem,4.5vw,3.3rem);line-height:1.1;max-width:17ch;padding:0;margin:0 0 .8rem}
.hero p{color:#A7AECB;max-width:58ch}
.wave{display:flex;align-items:center;gap:5px;height:44px;margin:1rem 0 1.5rem;overflow:hidden}
.wave i{flex:none;width:4px;border-radius:4px;background:linear-gradient(#8B5CF6,#3B82F6)}
.stage{display:flex;align-items:center;gap:.8rem;padding:.7rem 1rem;margin:.35rem 0;border:1px solid #ffffff12;border-radius:12px;color:#8E96B5}
.stage b{width:14px;height:14px;border-radius:50%;border:2px solid #3B4263}.stage span{margin-left:auto;font-size:.8rem}
.stage.active{color:#fff;border-color:#7c6cff88;background:#7c6cff14}
.stage.active b{border-color:#7C6CFF;border-top-color:transparent;animation:spin .8s linear infinite}
.stage.done{color:#E8EAF6}.stage.done b{background:#34D399;border-color:#34D399}
.stage.error{color:#FCA5A5;border-color:#f8717166}.stage.error b{background:#F87171;border-color:#F87171}
@keyframes spin{to{transform:rotate(360deg)}}
@media(max-width:700px){.block-container{padding:3.5rem 1rem}[data-testid="stChatMessage"]{margin-left:0!important}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>"""

LOGO = '<div class="brand"><span class="logo"><i></i><i></i><i></i></span>AI Video Assistant</div>'


def hero() -> None:
    bars = "".join(f'<i style="height:{8 + (n * 17 + n * n * 3) % 34}px"></i>' for n in range(70))
    st.markdown(
        '<div class="hero"><h1>Your Meetings, Intelligently Organized.</h1>'
        "<p>Turn a recording into a summary, decisions, action items and a chat "
        f'that answers from the transcript.</p><div class="wave">{bars}</div></div>',
        unsafe_allow_html=True,
    )


def stages_html(items: list[tuple[str, str]], states: dict[str, str]) -> str:
    words = {"pending": "Waiting", "active": "In progress", "done": "Complete", "error": "Failed"}
    return "".join(
        f'<div class="stage {states.get(k, "pending")}"><b></b>{escape(label)}'
        f"<span>{words[states.get(k, 'pending')]}</span></div>"
        for k, label in items
    )


# ---------- backend adapters ----------
def mod(name: str) -> ModuleType:
    return importlib.import_module(name)


def fmt(seconds: float) -> str:
    return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"


def ask_llm(system: str, human: str, module: str = "core.summarizer") -> str:
    if not os.getenv("MISTRAL_API_KEY"):
        raise RuntimeError("MISTRAL_API_KEY is missing from .env")
    try:
        llm = mod(module).get_llm()
    except (ImportError, AttributeError):
        from langchain_mistralai import ChatMistralAI
        llm = ChatMistralAI(model="mistral-small-latest", temperature=0.3)
    return str(llm.invoke([("system", system), ("human", human)]).content)


@st.cache_resource(show_spinner="Loading vector store…")
def store() -> Any:
    return mod("core.vector_store").load_vector_store()


def load_library() -> dict[str, Record]:
    records: dict[str, Record] = {}
    for path in sorted(LIBRARY.glob("*.json")):
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
            records[rec["id"]] = rec
        except (OSError, ValueError, KeyError):
            st.warning(f"Skipped unreadable library file: {path.name}")
    return records


def save(rec: Record) -> None:
    (LIBRARY / f"{rec['id']}.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")


def transcribe(chunks: list[str], language: str, progress: Callable[[int, int], None]) -> list[Segment]:
    """Timestamped segments. Sarvam returns no timings, so it is stamped per audio chunk."""
    tr = mod("core.transcriber")
    segments: list[Segment] = []
    offset = 0.0
    for i, path in enumerate(chunks):
        progress(i + 1, len(chunks))
        if language == "english" and hasattr(tr, "load_model"):
            result = tr.load_model().transcribe(path, task="transcribe")
            segments += [(offset + s["start"], s["text"].strip()) for s in result["segments"]]
        elif hasattr(tr, "transcribe_chunk"):
            segments.append((offset, tr.transcribe_chunk(path, language=language)))
        else:
            segments.append((offset, tr.transcribe_all([path], language)))
        with wave.open(path, "rb") as audio:
            offset += audio.getnframes() / audio.getframerate()
    return [(start, text) for start, text in segments if text]


def index(rec: Record) -> None:
    """Add ~500-character chunks tagged with video_id and start time."""
    from langchain_core.documents import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    blocks: list[Segment] = []
    for start, text in rec["segments"]:
        if blocks and len(blocks[-1][1]) + len(text) < 500:
            blocks[-1] = (blocks[-1][0], f"{blocks[-1][1]} {text}")
        else:
            blocks.append((start, text))
    docs = [Document(page_content=piece, metadata={"video_id": rec["id"], "start": start})
            for start, text in blocks for piece in splitter.split_text(text)]
    vs = store()
    old = vs.get(where={"video_id": rec["id"]})["ids"]
    if old:
        vs.delete(ids=old)
    vs.add_documents(docs)


def answer(question: str, ids: list[str], library: dict[str, Record], history: list[Record]) -> Record:
    where = {"video_id": ids[0]} if len(ids) == 1 else {"video_id": {"$in": ids}}
    docs = store().similarity_search(question, k=5, filter=where)
    if not docs:
        return {"role": "assistant", "content": "I found nothing indexed for this selection.", "sources": []}
    sources = [{"title": library[d.metadata["video_id"]]["title"], "time": fmt(d.metadata["start"]),
                "text": d.page_content} for d in docs]
    context = "\n\n".join(f"[{s['time']}] ({s['title']}) {s['text']}" for s in sources)
    recent = "\n".join(f"{m['role']}: {m['content']}" for m in history[-4:])
    reply = ask_llm(
        "Answer only from the transcript excerpts. Cite timestamps as [MM:SS] after each claim, "
        "and name the video if there are several. If the answer is not there, say so.",
        f"Earlier chat:\n{recent}\n\nExcerpts:\n{context}\n\nQuestion: {question}",
        "core.rag_engine",
    )
    return {"role": "assistant", "content": reply, "sources": sources}


st.set_page_config(page_title="AI Video Assistant", page_icon=":material/graphic_eq:", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
LIBRARY.mkdir(exist_ok=True)

ALL = "All meetings"
STAGES = [("audio", "Audio processing"), ("transcript", "Speech transcription"),
          ("title", "Title generation"), ("summary", "AI summarization"),
          ("extract", "Information extraction"), ("rag", "RAG engine initialization")]
EXTRACTS = [("action_items", "Action items", "extract_action_items", ":material/task_alt:"),
            ("key_decisions", "Key decisions", "extract_key_decisions", ":material/gavel:"),
            ("open_questions", "Open questions", "extract_questions", ":material/help:")]
PAGES = [("Dashboard", "dashboard"), ("New Analysis", "add_circle"), ("Meeting History", "history"),
         ("Transcripts", "description"), ("Meeting Summary", "summarize"),
         ("Action Items", "task_alt"), ("Key Decisions", "gavel"), ("AI Chat", "forum"),
         ("Settings", "settings")]

for key, default in {"result": None, "chat_history": {}, "processing": False,
                     "pipeline_done": False, "pipeline_steps": {}, "page": "Dashboard"}.items():
    st.session_state.setdefault(key, default)
state = st.session_state
library = dict(sorted(load_library().items(), key=lambda kv: -kv[1].get("created", 0)))


def go(page: str, vid: str | None = None) -> None:
    state.page = page
    if vid:
        state.result = library.get(vid)


# ---------- pipeline ----------
def analyze(source: str, language: str, rec: Record | None = None) -> None:
    """Run each real stage; finished work is saved, so a failed run can be resumed."""
    rec = rec or {"id": hashlib.sha1(source.encode()).hexdigest()[:10], "source": source,
                  "created": time.time()}
    states: dict[str, str] = {}
    state.pipeline_steps, state.pipeline_done, state.processing = states, False, True
    bar, note, panel = st.progress(0.0), st.empty(), st.empty()
    current = "audio"

    def mark(key: str, value: str) -> None:
        states[key] = value
        bar.progress(sum(v == "done" for v in states.values()) / len(STAGES))
        panel.markdown(stages_html(STAGES, states), unsafe_allow_html=True)

    def start(key: str) -> None:
        nonlocal current
        current = key
        mark(key, "active")

    try:
        start("audio")
        if "segments" not in rec:
            chunks = mod("utils.audio_processor").process_input(source)
            mark("audio", "done")
            start("transcript")
            rec["segments"] = transcribe(chunks, language,
                                         lambda i, n: note.caption(f"Transcribing part {i} of {n}"))
            if not rec["segments"]:
                raise RuntimeError("No speech was detected.")
            save(rec)
        mark("audio", "done")
        mark("transcript", "done")
        text = " ".join(t for _, t in rec["segments"])

        start("title")
        if not rec.get("title"):
            summarizer = mod("core.summarizer")
            if hasattr(summarizer, "generate_title"):
                rec["title"] = summarizer.generate_title(text)
            else:
                rec["title"] = ask_llm("Reply with only a short meeting title.",
                                       text[:3000]).strip(' "#*')[:90] or "Untitled Video"
            save(rec)
        mark("title", "done")

        start("summary")
        if "chapters" not in rec:
            rec["summary"] = mod("core.summarizer").summarize(text)
            rec["overview"] = ask_llm("Write a 3-4 sentence overview from this summary.", rec["summary"])
            windows: dict[int, list[str]] = {}
            for at, piece in rec["segments"]:
                windows.setdefault(int(at // 360), []).append(piece)
            rec["chapters"] = [(n * 360, ask_llm("Give a bold chapter heading, then 2 sentences.",
                                                 " ".join(p))) for n, p in sorted(windows.items())]
            save(rec)
        mark("summary", "done")

        start("extract")
        for field, _, function, _ in EXTRACTS:
            if field not in rec:
                rec[field] = getattr(mod("core.extractor"), function)(text)
                save(rec)
        mark("extract", "done")

        start("rag")
        index(rec)
        rec["indexed"] = True
        save(rec)
        mark("rag", "done")
    except Exception as exc:
        mark(current, "error")
        st.error(f"{dict(STAGES)[current]} failed: {exc}")
        if "segments" in rec:
            state.result = rec
            st.button("Open what was saved", on_click=go, args=("Meeting Summary",))
        return
    finally:
        state.processing = False
    note.empty()
    state.result, state.pipeline_done = rec, True
    state.chat_history.pop(rec["id"], None)
    library[rec["id"]] = rec
    st.success("Analysis complete.")
    st.button("Open meeting workspace", type="primary", on_click=go, args=("Meeting Summary",))


def intake() -> None:
    with st.container(key="card_intake"):
        url = st.text_input("YouTube URL or local file path",
                            placeholder="https://youtube.com/watch?v=…").strip().strip('"')
        upload = st.file_uploader("Or upload audio / video",
                                  type=["mp3", "wav", "m4a", "mp4", "mkv", "mov", "webm"])
        left, right = st.columns([2, 1], vertical_alignment="bottom")
        language = left.selectbox("Language", ["english", "hinglish"], format_func=str.title)
        run = right.button("Start Analysis", type="primary", icon=":material/auto_awesome:",
                           use_container_width=True)
    if not run:
        return
    source = url
    if upload:
        folder = ROOT / "uploads"
        folder.mkdir(exist_ok=True)
        digest = hashlib.sha1(upload.getvalue()).hexdigest()[:8]
        path = folder / f"{digest}_{Path(upload.name).name}"
        path.write_bytes(upload.getvalue())
        source = str(path)
    if not source:
        st.error("Add a URL, a file path or an upload first.")
    elif not source.startswith(("http://", "https://")) and not Path(source).is_file():
        st.error("That file doesn't exist. Check the path.")
    elif not shutil.which("ffmpeg"):
        st.error("ffmpeg wasn't found. Install it, add it to PATH and restart.")
    else:
        analyze(source, language)


# ---------- views ----------
def meeting_list(items: list[Record], prefix: str) -> None:
    if not items:
        st.info("No meetings yet. Start an analysis to see it here.")
    for rec in items:
        with st.container(key=f"card_{prefix}_{rec['id']}"):
            left, right = st.columns([5, 1], vertical_alignment="center")
            left.markdown(f"**{rec.get('title', 'Untitled Video')}**")
            when = time.strftime("%d %b %Y", time.localtime(rec["created"])) if "created" in rec else ""
            left.caption(f"{when}  {rec.get('source', '')}")
            right.button("Open", key=f"{prefix}{rec['id']}", on_click=go,
                         args=("Meeting Summary", rec["id"]), use_container_width=True)


def pick() -> Record | None:
    if not library:
        st.info("No meetings yet.")
        st.button("Start an analysis", type="primary", on_click=go, args=("New Analysis",))
        return None
    ids = list(library)
    current = state.result["id"] if state.result else ids[0]
    vid = st.selectbox("Meeting", ids, index=ids.index(current) if current in ids else 0,
                       format_func=lambda v: library[v].get("title", "Untitled Video"))
    state.result = library[vid]
    return state.result


def card(key: str, heading: str, icon: str, body: str | None) -> None:
    with st.container(key=f"card_{key}"):
        st.markdown(f"#### {icon} {heading}")
        st.markdown(body or "Not generated yet.")


def transcript(rec: Record) -> None:
    lines = [f"[{fmt(at)}] {text}" for at, text in rec["segments"]]
    query = st.text_input("Search transcript").lower()
    hits = [line for line in lines if query in line.lower()]
    with st.container(height=420, key="card_transcript"):
        st.text("\n\n".join(hits) or "No matches.")
    st.download_button("Download .txt", "\n".join(lines), f"transcript_{rec['id']}.txt")
    with st.popover("Copy transcript"):
        st.code("\n".join(lines), language=None)


def workspace(rec: Record) -> None:
    st.title(rec.get("title", "Untitled Video"))
    st.markdown(rec.get("overview", ""))
    if "indexed" not in rec:
        if st.button("Finish analysis", type="primary"):
            analyze(rec.get("source", ""), "english", rec)
    st.button("Chat with this meeting", icon=":material/forum:", on_click=go, args=("AI Chat",))
    card("summary", "Summary", ":material/summarize:", rec.get("summary"))
    for column, (field, heading, _, icon) in zip(st.columns(3), EXTRACTS):
        with column:
            card(field, heading, icon, rec.get(field))
    chapters = "\n\n".join(f"**[{fmt(at)}]** {body}" for at, body in rec.get("chapters", []))
    if chapters:
        card("chapters", "Chapters", ":material/segment:", chapters)
    report = "\n\n".join([f"# {rec.get('title')}", rec.get("overview", ""), rec.get("summary", "")]
                         + [f"## {h}\n{rec.get(f, '')}" for f, h, _, _ in EXTRACTS] + [chapters])
    st.download_button("Download Markdown", report, f"meeting_{rec['id']}.md")
    with st.popover("Copy Markdown"):
        st.code(report, language="markdown")
    with st.expander("Complete transcript", icon=":material/description:"):
        transcript(rec)


def bubble(msg: Record, n: int) -> None:
    user = msg["role"] == "user"
    with st.container(key=f"{'user' if user else 'bot'}_{n}"):
        with st.chat_message(msg["role"],
                             avatar=":material/person:" if user else ":material/auto_awesome:"):
            st.markdown(msg["content"])
            if not user:
                with st.popover("Copy", icon=":material/content_copy:"):
                    st.code(msg["content"], language=None)
            if msg.get("sources"):
                with st.expander("Retrieved chunks"):
                    for s in msg["sources"]:
                        st.caption(f"[{s['time']}] {s['title']}")
                        st.text(s["text"])


def chat() -> None:
    st.title("AI Chat")
    indexed = [v for v, r in library.items() if r.get("indexed") or "summary" in r]
    if not indexed:
        st.info("Analyze a meeting first, then ask questions about it here.")
        return
    current = state.result["id"] if state.result else None
    options = [ALL, *indexed]
    scope = st.selectbox("Answer from", options,
                         index=options.index(current) if current in options else 0,
                         format_func=lambda v: library[v].get("title", v) if v in library else v)
    history = state.chat_history.setdefault(scope, [])
    for n, msg in enumerate(history):
        bubble(msg, n)
    if history and st.button("Clear chat", icon=":material/delete:"):
        history.clear()
        st.rerun()
    question = st.chat_input("What were the main decisions?")
    if question:
        asked = {"role": "user", "content": question}
        bubble(asked, len(history))
        try:
            with st.spinner("Searching the transcript…"):
                reply = answer(question, indexed if scope == ALL else [scope], library, history)
        except Exception as exc:
            st.error(f"Couldn't answer: {exc}")
            return
        history += [asked, reply]
        st.rerun()


def settings() -> None:
    st.title("Settings")
    with st.container(key="card_status"):
        for label, ok in [("Mistral API key", os.getenv("MISTRAL_API_KEY")),
                          ("Sarvam API key (Hinglish)", os.getenv("SARVAM_API_KEY")),
                          ("ffmpeg", shutil.which("ffmpeg"))]:
            st.markdown(f"{':material/check_circle:' if ok else ':material/cancel:'} {label}")
        st.caption(f"Whisper model: {os.getenv('WHISPER_MODEL', 'small')}. Change keys and model in .env.")
        st.caption(f"Saved meetings: {len(library)}. Active ID: {state.result['id'] if state.result else 'none'}")
        if st.button("Check ChromaDB"):
            try:
                st.caption(f"{len(store().get(include=[])['ids'])} chunks indexed")
            except Exception as exc:
                st.error(f"ChromaDB unavailable: {exc}")


# ---------- layout ----------
with st.sidebar:
    st.markdown(LOGO, unsafe_allow_html=True)
    for name, icon in PAGES:
        st.button(name, icon=f":material/{icon}:", key=f"nav_{name}", on_click=go, args=(name,),
                  type="primary" if state.page == name else "secondary", use_container_width=True)

page = state.page
if page == "Dashboard":
    hero()
    intake()
    st.subheader("Recent meetings")
    meeting_list(list(library.values())[:4], "recent")
elif page == "New Analysis":
    st.title("New Analysis")
    intake()
elif page == "Meeting History":
    st.title(page)
    meeting_list(list(library.values()), "history")
elif page == "AI Chat":
    chat()
elif page == "Settings":
    settings()
else:
    chosen = pick()
    if chosen and page == "Meeting Summary":
        workspace(chosen)
    elif chosen and page == "Transcripts":
        st.title(page)
        transcript(chosen)
    elif chosen:
        field, heading, _, icon = EXTRACTS[0 if page == "Action Items" else 1]
        card(field, heading, icon, chosen.get(field))
import os
import json
import io
import re
import logging
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from gtts import gTTS
from elevenlabs.client import ElevenLabs

# 1. SETUP PAGE CONFIG & MUTE WARNINGS
st.set_page_config(page_title="AI Tutor Agent", page_icon="🎓", layout="wide")
logging.getLogger("pypdf").setLevel(logging.ERROR)

# 2. INITIALIZE API CLIENTS SECURELY
GROQ_API_KEY = st.secrets.get("GROQ_API_KEY", os.environ.get("GROQ_API_KEY", ""))
ELEVENLABS_API_KEY = st.secrets.get("ELEVENLABS_API_KEY", os.environ.get("ELEVENLABS_API_KEY", ""))

client = Groq(api_key=GROQ_API_KEY)
eleven_client = ElevenLabs(api_key=ELEVENLABS_API_KEY) if ELEVENLABS_API_KEY else None

# 3. DIRECTORY & SMART LOADER
BASE_NOTES_DIR = "notes"
if not os.path.exists(BASE_NOTES_DIR):
    os.makedirs(BASE_NOTES_DIR)

def get_subjects():
    dirs = [d for d in os.listdir(BASE_NOTES_DIR) if os.path.isdir(os.path.join(BASE_NOTES_DIR, d))]
    direct_files = [f for f in os.listdir(BASE_NOTES_DIR) if f.endswith(('.pdf', '.txt'))]
    if direct_files:
        dirs.insert(0, "Main Notes")
    if not dirs:
        os.makedirs(os.path.join(BASE_NOTES_DIR, "General_Study"), exist_ok=True)
        dirs = ["General_Study"]
    return dirs

@st.cache_data(show_spinner="📖 Indexing textbooks and chapters...")
def load_all_course_files(subject):
    folder = BASE_NOTES_DIR if subject == "Main Notes" else os.path.join(BASE_NOTES_DIR, subject)
    docs = {}
    
    if os.path.exists(folder):
        for file in sorted(os.listdir(folder)):
            p = os.path.join(folder, file)
            text = ""
            if file.endswith(".pdf"):
                try:
                    reader = PdfReader(p)
                    total_pages = min(len(reader.pages), 500)
                    for i in range(total_pages):
                        page_text = reader.pages[i].extract_text()
                        if page_text:
                            text += f"\n[Page {i+1}]\n" + page_text
                except Exception as e:
                    print(f"Error reading {file}: {e}")
            elif file.endswith(".txt"):
                with open(p, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
                    
            if text.strip():
                docs[file] = text
    return docs

def sample_full_chapter(chapter_text, max_chars=18000):
    """
    If a chapter is 50 pages long, takes Beginning + Middle + End 
    so ALL Learning Objectives are included without exceeding Groq token limits!
    """
    if len(chapter_text) <= max_chars:
        return chapter_text
    
    part1 = chapter_text[:7000]  # Start: Learning Objectives + Obj 1 & 2
    mid_idx = len(chapter_text) // 2
    part2 = chapter_text[mid_idx - 3000 : mid_idx + 3000]  # Middle: Obj 3 & 4
    part3 = chapter_text[-5000:]  # End: Obj 5 + Chapter Summary
    
    return f"{part1}\n\n... [MIDDLE OF CHAPTER] ...\n\n{part2}\n\n... [END OF CHAPTER] ...\n\n{part3}"

def get_relevant_content(docs_dict, user_message):
    targeted_content = ""
    msg = user_message.lower()

    match = re.search(r'\b(?:chapter|ch)\s*(\d+)\b', msg)
    requested_num = match.group(1) if match else None

    # --- STRATEGY 1: Separate Slide/Chapter files ---
    if requested_num:
        for filename, content in docs_dict.items():
            fname_clean = filename.lower().replace("_", " ").replace("-", " ")
            if re.search(rf'\b(?:chapter|ch)\s*0*{requested_num}\b', fname_clean):
                targeted_content += f"\n=== FROM FILE: {filename} ===\n" + sample_full_chapter(content, 18000)

    # --- STRATEGY 2: Single Large Textbook (Find exact start & end of Chapter N) ---
    if requested_num and not targeted_content:
        next_num = str(int(requested_num) + 1)
        for filename, content in docs_dict.items():
            lo_pattern = rf'(?i)chapter\s+{requested_num}\b[\s\S]{{0,600}}learning\s+objectives'
            lo_match = re.search(lo_pattern, content)
            
            if lo_match:
                start_pos = lo_match.start()
                # Try to find where the NEXT chapter starts to get the whole chapter boundary
                next_pattern = rf'(?i)chapter\s+{next_num}\b[\s\S]{{0,600}}learning\s+objectives'
                next_match = re.search(next_pattern, content[start_pos + 1000:])
                
                if next_match:
                    end_pos = start_pos + 1000 + next_match.start()
                else:
                    end_pos = start_pos + 65000
                    
                full_chapter = content[start_pos : end_pos]
                targeted_content = f"\n=== CHAPTER {requested_num} (FULL COVERAGE) FROM {filename} ===\n" + sample_full_chapter(full_chapter, 18000)
                break
                
            # Fallback if 'Learning Objectives' phrasing differs
            if not targeted_content:
                title_pattern = rf'(?i)chapter\s+{requested_num}\b[:\s\-–—]+[^\n]+'
                for m in re.finditer(title_pattern, content):
                    if m.start() > 10000:
                        targeted_content = f"\n=== CHAPTER {requested_num} FROM {filename} ===\n" + sample_full_chapter(content[m.start() : m.start() + 50000], 18000)
                        break

    # --- STRATEGY 3: Keyword / Topic Match ---
    if not targeted_content:
        keywords = [w for w in msg.split() if len(w) > 3 and w not in ["study", "explain", "chapter", "please", "teach", "proceed"]]
        for filename, content in docs_dict.items():
            for kw in keywords:
                pos = content.lower().find(kw)
                if pos != -1 and pos > 5000:
                    start = max(0, pos - 300)
                    targeted_content += f"\n=== TOPIC '{kw}' FROM {filename} ===\n" + content[start : start + 14000]
                    break
            if len(targeted_content) > 10000:
                break

    if not targeted_content:
        for filename, content in docs_dict.items():
            targeted_content += sample_full_chapter(content, 14000)
            break

    return targeted_content[:20000]

def get_memory_file(subject):
    return f"memory_{subject.lower().replace(' ', '_')}.json"

def load_memory(subject):
    mem_file = get_memory_file(subject)
    if os.path.exists(mem_file):
        with open(mem_file, "r") as f:
            return json.load(f)
    return {"mastered_topics": [], "weak_topics": []}

def save_memory(subject, memory):
    with open(get_memory_file(subject), "w") as f:
        json.dump(memory, f, indent=2)

def get_clean_models():
    try:
        raw_models = client.models.list().data
        valid = [
            m.id for m in raw_models 
            if not any(bad in m.id.lower() for bad in ["whisper", "guard", "canopylabs", "vision"])
        ]
        return valid if valid else ["llama-3.1-8b-instant", "mixtral-8x7b-32768"]
    except Exception:
        return ["llama-3.1-8b-instant", "mixtral-8x7b-32768"]

def ask_ai(prompt, model_name):
    chat_completion = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model=model_name,
        temperature=0.6,
        max_tokens=4096,  # Allows long, complete multi-objective lessons without cutting off
    )
    return chat_completion.choices[0].message.content.strip()

# 4. CLEAN TEXT & VOICE ENGINE
def clean_html_tags(text):
    if not text:
        return ""
    text = re.sub(r'<\s*br\s*/?>', '\n', text, flags=re.IGNORECASE)
    text = re.sub(r'<\s*li\s*>', '\n* ', text, flags=re.IGNORECASE)
    text = re.sub(r'</\s*(li|ul|ol|p|div)\s*>', '\n', text, flags=re.IGNORECASE)
    text = re.sub(r'<\s*b\s*>', '**', text, flags=re.IGNORECASE)
    text = re.sub(r'</\s*b\s*>', '**', text, flags=re.IGNORECASE)
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

def clean_text_for_speech(text):
    if not text:
        return ""
    text = clean_html_tags(text)
    lines = text.split("\n")
    processed_lines = []
    
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if re.match(r'^\|?[\s\-:|]+\|?$', stripped):
            continue
        if "|" in stripped:
            cells = [c.strip() for c in stripped.split("|") if c.strip()]
            processed_lines.append(", ".join(cells) + ".")
        else:
            if not stripped.endswith(('.', '!', '?', ':', ';')):
                stripped += "."
            processed_lines.append(stripped)

    full_speech = " ".join(processed_lines)
    full_speech = re.sub(r'[*#_~`>]', ' ', full_speech)
    full_speech = re.sub(r'\[.*?\]', '', full_speech)
    full_speech = re.sub(r'\s*,\s*\.', '.', full_speech)
    full_speech = re.sub(r'\.{2,}', '.', full_speech)
    full_speech = re.sub(r'\s+', ' ', full_speech).strip()
    return full_speech

def text_to_speech(text):
    spoken_text = clean_text_for_speech(text)[:450000]
    if eleven_client and ELEVENLABS_API_KEY:
        try:
            audio_generator = eleven_client.text_to_speech.convert(
                voice_id="21m00Tcm4TlvDq8ikWAM",
                text=spoken_text,
                model_id="eleven_multilingual_v2"
            )
            return b"".join(audio_generator)
        except Exception as e:
            print(f"ElevenLabs error: {e}")

    try:
        tts = gTTS(text=spoken_text, lang='en', slow=False)
        fp = io.BytesIO()
        tts.write_to_fp(fp)
        return fp.getvalue()
    except Exception:
        return None

# 5. SIDEBAR CONTROLS
st.sidebar.title("📚 Study Dashboard")

available_models = get_clean_models()
selected_model = st.sidebar.selectbox("🤖 Choose AI Model", available_models)

subjects = get_subjects()
selected_subject = st.sidebar.selectbox("Select Subject", subjects)

docs_dict = load_all_course_files(selected_subject)
if not docs_dict:
    st.sidebar.warning("⚠️ No materials found in this folder!")
else:
    st.sidebar.success(f"📚 {len(docs_dict)} Course Files Active")

language_mode = st.sidebar.selectbox(
    "🇬🇭 Tutor Language Style",
    [
        "English with Ghanaian Real-Life Context", 
        "Twi (Asante / Akuapem) + English Mix",
        "Ghanaian Pidgin (Informal & Fun)",
        "Ga + English Mix",
        "Ewe + English Mix"
    ]
)

st.sidebar.subheader("Upload Material")
uploaded_file = st.sidebar.file_uploader("Add PDF/TXT", type=["pdf", "txt"])
if uploaded_file is not None:
    dest_dir = BASE_NOTES_DIR if selected_subject == "Main Notes" else os.path.join(BASE_NOTES_DIR, selected_subject)
    with open(os.path.join(dest_dir, uploaded_file.name), "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.cache_data.clear()
    st.sidebar.success(f"Saved {uploaded_file.name}! Refresh to load.")

enable_voice = st.sidebar.checkbox("🔊 Read answers out loud", value=True)

if st.sidebar.button("🗑️ Clear Chat / New Session", use_container_width=True):
    st.session_state.active_question = None
    st.session_state.active_concept = None
    st.session_state.messages = [
        {"role": "assistant", "content": f"Session cleared! Ready to study **{selected_subject}**. Which chapter should we cover?"}
    ]
    st.rerun()

memory = load_memory(selected_subject)
st.sidebar.divider()
st.sidebar.subheader("📈 Mastery Progress")
col1, col2 = st.sidebar.columns(2)
col1.metric("Mastered", len(memory["mastered_topics"]))
col2.metric("Weak Spots", len(memory["weak_topics"]))

with st.sidebar.expander("View Weak Topics"):
    for t in memory["weak_topics"]:
        st.write(f"- ⚠️ {t}")
with st.sidebar.expander("View Mastered Topics"):
    for t in memory["mastered_topics"]:
        st.write(f"- ✅ {t}")

# 6. MAIN WORKSPACE & CHAT
st.title(f"🎓 AI Tutor: {selected_subject}")
st.caption(f"Connected to `{selected_model}` | Style: `{language_mode}`")

if "active_question" not in st.session_state:
    st.session_state.active_question = None
if "active_concept" not in st.session_state:
    st.session_state.active_concept = None
if "messages" not in st.session_state or st.session_state.get("last_subject") != selected_subject:
    st.session_state.last_subject = selected_subject
    st.session_state.active_question = None
    st.session_state.active_concept = None
    st.session_state.messages = [
        {"role": "assistant", "content": f"Hello! Ready to study **{selected_subject}**. Which chapter should we tackle?"}
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "audio" in msg and msg["audio"]:
            st.audio(msg["audio"], format="audio/mp3")

# ==============================================================================
# 🎯 DEDICATED QUIZ & GRADING WORKSPACE
# ==============================================================================
if st.session_state.active_question:
    st.divider()
    with st.container():
        st.markdown(f"### 🎯 Chapter Comprehension Test ({st.session_state.active_concept})\n{st.session_state.active_question}")
        
        with st.form("quiz_answer_form"):
            quiz_answer = st.text_area(
                "Type your complete answer below:",
                placeholder="Write your explanation or use Win + H to speak...",
                height=150,
                key="quiz_input_box"
            )
            submit_quiz = st.form_submit_button("Submit Answer for Grading 📝", use_container_width=True)

        if submit_quiz and quiz_answer.strip():
            with st.spinner("Grading your answer against the lecture notes..."):
                grading_prompt = f"""
                You are an objective, encouraging academic evaluator for {selected_subject}.
                Language style: {language_mode}

                QUESTION ASKED:
                "{st.session_state.active_question}"

                CONCEPT TESTED:
                "{st.session_state.active_concept}"

                STUDENT'S ANSWER:
                "{quiz_answer}"

                FORMATTING RULE:
                - Output in clean Markdown ONLY. NEVER use HTML tags (<br>, <li>, <b>, etc.).

                Task:
                1. Explicitly state the verdict at the top:
                   ✅ FULLY CORRECT  OR  ⚠️ PARTIALLY CORRECT  OR  ❌ INCORRECT
                2. Grade each part of their answer strictly against the course principles.
                3. If they missed anything, use a quick Ghanaian real-life example to fix the mental model.
                4. Tell them which chapter or topic to move to next.
                """
                grade_feedback = clean_html_tags(ask_ai(grading_prompt, selected_model))
                grade_audio = text_to_speech(grade_feedback) if enable_voice else None

                concept = st.session_state.active_concept or "Chapter Exam"
                if "FULLY CORRECT" in grade_feedback.upper():
                    if concept not in memory["mastered_topics"]: memory["mastered_topics"].append(concept)
                    if concept in memory["weak_topics"]: memory["weak_topics"].remove(concept)
                elif "INCORRECT" in grade_feedback.upper():
                    if concept not in memory["weak_topics"]: memory["weak_topics"].append(concept)
                save_memory(selected_subject, memory)

                st.session_state.messages.append({"role": "user", "content": f"**My Answer:**\n{quiz_answer}"})
                st.session_state.messages.append({"role": "assistant", "content": f"### 📊 Evaluation Result\n\n{grade_feedback}", "audio": grade_audio})
                
                st.session_state.active_question = None
                st.session_state.active_concept = None
                st.rerun()

# ==============================================================================
# 💬 LESSON & CHAPTER CHAT
# ==============================================================================
user_input = st.chat_input("Request a chapter (e.g. 'Chapter 2') or ask a question...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    # Reset previous active quiz so stale questions never appear
    st.session_state.active_question = None
    st.session_state.active_concept = None

    with st.chat_message("user"):
        st.markdown(user_input)

    relevant_notes = get_relevant_content(docs_dict, user_input)

    if not relevant_notes.strip():
        bot_response = "⚠️ No notes found for this subject. Please upload your PDFs in the sidebar."
        st.session_state.messages.append({"role": "assistant", "content": bot_response})
        st.rerun()
    else:
        with st.spinner("Tutor is preparing the full chapter lesson..."):
            combined_prompt = f"""
            You are a master academic tutor teaching {selected_subject}.
            Language/Style: {language_mode}

            LECTURE NOTES (INCLUDING BEGINNING, MIDDLE, AND END OF CHAPTER):
            {relevant_notes}

            STUDENT TRACKER:
            Mastered: {memory['mastered_topics']}
            Weak Spots: {memory['weak_topics']}

            STUDENT MESSAGE: "{user_input}"

            ==================================================
            COMPREHENSIVE CHAPTER TEACHING PROTOCOL:
            ==================================================
            1. EXTRACT ALL LEARNING OBJECTIVES:
               - List ALL core Learning Objectives from the chapter text (usually 4 to 6 objectives).

            2. TEACH EVERY SINGLE OBJECTIVE THOROUGHLY (DO NOT STOP AT OBJECTIVE 1!):
               - Teach Objective 1, Objective 2, Objective 3, Objective 4, and Objective 5 (all of them!) sequentially in clear, dedicated sub-sections.
               - Ground every explanation in exact frameworks, terms, and concepts from the notes.
               - Use tables or bullet points where helpful to organize comparisons.

            3. REAL-WORLD GHANAIAN SCENARIO & CHAPTER BRIDGE:
               - Include a clear section showing how this chapter links to previous chapters.
               - Include a vivid Ghanaian real-life scenario (MoMo, trotro, telecom rollout, Accra construction, Bank of Ghana, etc.) tying the chapter concepts together.

            4. FORMATTING RULE:
               - Output in clean, pure Markdown ONLY. NEVER use HTML tags (<br>, <li>, <b>, <p>).

            5. FINAL COMPREHENSIVE TEST (REQUIRED EXACT FORMAT):
               - Do NOT put the quiz questions in the main chat text above!
               - Put the comprehensive test at the VERY END inside these exact tags so the app can render the answer box cleanly:

               [[QUIZ_CONCEPT]]
               Chapter Overview Concept Name
               [[/QUIZ_CONCEPT]]

               [[QUIZ_QUESTION]]
               Write a detailed, multi-part Ghanaian scenario question here that tests the student across the chapter's learning objectives.
               1. First part of the question...
               2. Second part of the question...
               [[/QUIZ_QUESTION]]
            """

            raw_reply = ask_ai(combined_prompt, selected_model)

            # Extract Quiz cleanly using double-bracket tags (prevents truncation!)
            q_match = re.search(r'\[\[QUIZ_QUESTION\]\](.*?)\[\[/QUIZ_QUESTION\]\]', raw_reply, re.DOTALL)
            c_match = re.search(r'\[\[QUIZ_CONCEPT\]\](.*?)\[\[/QUIZ_CONCEPT\]\]', raw_reply, re.DOTALL)

            if q_match:
                st.session_state.active_question = clean_html_tags(q_match.group(1).strip())
                st.session_state.active_concept = clean_html_tags(c_match.group(1).strip()) if c_match else "Chapter Mastery"
                # Remove the quiz tags from the lesson chat bubble
                lesson_body = raw_reply.split("[[QUIZ_CONCEPT]]")[0].split("[[QUIZ_QUESTION]]")[0].strip()
            else:
                lesson_body = raw_reply

            clean_reply = clean_html_tags(lesson_body)
            audio_fp = text_to_speech(clean_reply) if enable_voice else None

            st.session_state.messages.append({
                "role": "assistant", 
                "content": clean_reply,
                "audio": audio_fp
            })
            st.rerun()
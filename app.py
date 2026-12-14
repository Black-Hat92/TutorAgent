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
    if len(chapter_text) <= max_chars:
        return chapter_text
    
    part1 = chapter_text[:7000]
    mid_idx = len(chapter_text) // 2
    part2 = chapter_text[mid_idx - 3000 : mid_idx + 3000]
    part3 = chapter_text[-5000:]
    return f"{part1}\n\n... [MIDDLE OF CHAPTER] ...\n\n{part2}\n\n... [END OF CHAPTER] ...\n\n{part3}"

def get_relevant_content(docs_dict, user_message):
    targeted_content = ""
    msg = user_message.lower()

    match = re.search(r'\b(?:chapter|ch)\s*(\d+)\b', msg)
    requested_num = match.group(1) if match else None

    # --- STRATEGY 1: Separate Chapter files ---
    if requested_num:
        for filename, content in docs_dict.items():
            fname_clean = filename.lower().replace("_", " ").replace("-", " ")
            if re.search(rf'\b(?:chapter|ch)\s*0*{requested_num}\b', fname_clean):
                targeted_content += f"\n=== FROM FILE: {filename} ===\n" + sample_full_chapter(content, 18000)

    # --- STRATEGY 2: Single Large Textbook (Chapter Boundary Match) ---
    if requested_num and not targeted_content:
        next_num = str(int(requested_num) + 1)
        for filename, content in docs_dict.items():
            lo_pattern = rf'(?i)chapter\s+{requested_num}\b[\s\S]{{0,600}}learning\s+objectives'
            lo_match = re.search(lo_pattern, content)
            
            if lo_match:
                start_pos = lo_match.start()
                next_pattern = rf'(?i)chapter\s+{next_num}\b[\s\S]{{0,600}}learning\s+objectives'
                next_match = re.search(next_pattern, content[start_pos + 1000:])
                end_pos = (start_pos + 1000 + next_match.start()) if next_match else (start_pos + 65000)
                full_chapter = content[start_pos : end_pos]
                targeted_content = f"\n=== CHAPTER {requested_num} FROM {filename} ===\n" + sample_full_chapter(full_chapter, 18000)
                break
                
            if not targeted_content:
                title_pattern = rf'(?i)chapter\s+{requested_num}\b[:\s\-–—]+[^\n]+'
                for m in re.finditer(title_pattern, content):
                    if m.start() > 10000:
                        targeted_content = f"\n=== CHAPTER {requested_num} FROM {filename} ===\n" + sample_full_chapter(content[m.start() : m.start() + 50000], 18000)
                        break

    # --- STRATEGY 3: Smart Keyword Scoring (Finds exact section for Direct Questions!) ---
    if not targeted_content:
        stop_words = {"what", "when", "where", "which", "explain", "teach", "about", "with", "from", "their", "respective", "please", "tell", "give", "conditions", "application"}
        keywords = [w for w in re.findall(r'\b\w+\b', msg) if len(w) > 3 and w not in stop_words]
        if not keywords:
            keywords = [w for w in re.findall(r'\b\w+\b', msg) if len(w) > 2]

        scored_chunks = []
        for filename, content in docs_dict.items():
            # Split document into 4500-char chunks with slight overlap
            chunk_size = 4500
            for i in range(0, len(content), 4000):
                chunk = content[i : i + chunk_size]
                chunk_lower = chunk.lower()
                # Score chunk by how many distinct keywords match + total occurrences
                score = sum(3 for kw in keywords if kw in chunk_lower) + sum(chunk_lower.count(kw) for kw in keywords)
                if score > 0:
                    scored_chunks.append((score, filename, chunk))

        # Pick top 3 best-matching sections across all books/slides
        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        for score, fname, chunk in scored_chunks[:3]:
            targeted_content += f"\n=== BEST MATCH FROM {fname} ===\n{chunk}\n"

    # Default fallback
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
        max_tokens=4096,
    )
    return chat_completion.choices[0].message.content.strip()

# 4. CLEAN TEXT & INCREASED VOICE ENGINE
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
    # Increased length from 1200 to 4500 characters (reads full multi-minute lessons!)
    spoken_text = clean_text_for_speech(text)[:4500]
    if eleven_client and ELEVENLABS_API_KEY:
        try:
            audio_generator = eleven_client.text_to_speech.convert(
                voice_id="21m00Tcm4TlvDq8ikWAM",
                text=spoken_text,
                model_id="eleven_multilingual_v2"
            )
            return b"".join(audio_generator)
        except Exception as e:
            print(f"ElevenLabs error (falling back to gTTS): {e}")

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
    st.session_state.active_chapter_notes = ""
    st.session_state.obj_index = 1
    st.session_state.active_chapter_name = ""
    st.session_state.last_topic_notes = ""
    st.session_state.messages = [
        {"role": "assistant", "content": f"Session cleared! Ready to study **{selected_subject}**. Ask any topic question directly, or type a chapter (e.g., `Chapter 2`) for a full objective-by-objective walkthrough!"}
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

for key, default in [
    ("active_question", None),
    ("active_concept", None),
    ("active_chapter_notes", ""),
    ("active_chapter_name", ""),
    ("last_topic_notes", ""),
    ("obj_index", 1)
]:
    if key not in st.session_state:
        st.session_state[key] = default

if "messages" not in st.session_state or st.session_state.get("last_subject") != selected_subject:
    st.session_state.last_subject = selected_subject
    st.session_state.active_question = None
    st.session_state.active_chapter_notes = ""
    st.session_state.active_chapter_name = ""
    st.session_state.last_topic_notes = ""
    st.session_state.obj_index = 1
    st.session_state.messages = [
        {"role": "assistant", "content": f"Hello! Ready to study **{selected_subject}**. Ask any specific question directly, or type a chapter (e.g., `Chapter 1`) for an objective-by-objective lecture!"}
    ]

# Helper for Chapter Mode (Learning Outcomes)
def teach_objective(chapter_name, notes_text, obj_num):
    show_roadmap = "List ALL the Learning Objectives from the chapter first as a numbered roadmap, then immediately dive deep into teaching ONLY Objective 1." if obj_num == 1 else f"Focus exclusively on teaching Objective {obj_num} in deep, comprehensive detail."
    
    deep_prompt = f"""
    You are a university-level Master Professor and Personal Tutor teaching {selected_subject}.
    Language/Style: {language_mode}
    Chapter: {chapter_name}

    LECTURE NOTES (GROUND TRUTH):
    {notes_text}

    ==================================================
    STRICT DEPTH & CLARITY RULES (NO SHALLOW TABLES!):
    ==================================================
    1. DO NOT BE LAZY OR BRIEF:
       - NEVER just drop acronyms or a tiny summary table without explaining them!
       - Every single concept, framework, or step MUST be unpacked in clear, rich paragraphs:
         * What does it stand for?
         * How does it work step-by-step?
         * What are its exact guidelines/conditions?

    2. OBJECTIVE FOCUS:
       - {show_roadmap}
       - Do NOT ask quiz questions yet—testing happens after finishing the objectives.

    3. GHANAIAN REAL-LIFE WALKTHROUGH:
       - Dedicate a detailed section applying this exact objective to a concrete Ghanaian company or real-world situation (MTN Ghana, Melcom, MoMo fintech, etc.).

    4. FORMATTING RULE (STRICT):
    - NEVER use Markdown tables (DO NOT use '|' pipes to draw tables). Tables shift columns and are hard to read.
    - Instead, give EVERY concept or strategy its own clean Heading (###), followed by bold labeled sections:
      * **What it means:** ...
      * **Guidelines / When it applies:** (use clean bullet points)
      * **🇬🇭 Ghanaian Example:** ...
    - Pure Markdown ONLY. NEVER use HTML tags (<br>, <li>, <b>).
       - If Objective {obj_num} doesn't exist, say: "🎉 We have covered ALL Learning Objectives for this chapter! Click 'Finish Chapter & Take Exam' below to test your mastery."
    """
    return clean_html_tags(ask_ai(deep_prompt, selected_model))

# Render Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "audio" in msg and msg["audio"]:
            st.audio(msg["audio"], format="audio/mp3")

# ==============================================================================
# ➡️ PROGRESSION BAR (SHOWS ONLY WHEN IN CHAPTER MODE)
# ==============================================================================
if st.session_state.active_chapter_name and st.session_state.active_chapter_notes and not st.session_state.active_question:
    col_next, col_exam = st.columns(2)
    with col_next:
        if st.button(f"➡️ Continue to Objective {st.session_state.obj_index + 1}", use_container_width=True):
            st.session_state.obj_index += 1
            with st.spinner(f"Preparing deep-dive lecture for Objective {st.session_state.obj_index}..."):
                reply = teach_objective(
                    st.session_state.active_chapter_name, 
                    st.session_state.active_chapter_notes, 
                    st.session_state.obj_index
                )
                audio = text_to_speech(reply) if enable_voice else None
                st.session_state.messages.append({"role": "user", "content": f"Continue to Objective {st.session_state.obj_index}"})
                st.session_state.messages.append({"role": "assistant", "content": reply, "audio": audio})
                st.rerun()

    with col_exam:
        if st.button("📝 Finish Chapter & Take Exam", use_container_width=True):
            with st.spinner("Creating your Comprehensive Chapter Exam..."):
                exam_prompt = f"""
                You are an examiner for {selected_subject}.
                Language/Style: {language_mode}
                NOTES: {st.session_state.active_chapter_notes}

                Task: Create a comprehensive 3-part Ghanaian Scenario Exam testing the core Learning Objectives in {st.session_state.active_chapter_name}.
                Output ONLY using these exact markers (no HTML tags):

                [[QUIZ_CONCEPT]]
                {st.session_state.active_chapter_name} Mastery Exam
                [[/QUIZ_CONCEPT]]

                [[QUIZ_QUESTION]]
                Write a rich, realistic Ghanaian business/IT scenario here, followed by 3 analytical questions testing different learning objectives from the chapter:
                1. Question 1...
                2. Question 2...
                3. Question 3...
                [[/QUIZ_QUESTION]]
                """
                raw_exam = ask_ai(exam_prompt, selected_model)
                q_match = re.search(r'\[\[QUIZ_QUESTION\]\](.*?)\[\[/QUIZ_QUESTION\]\]', raw_exam, re.DOTALL)
                c_match = re.search(r'\[\[QUIZ_CONCEPT\]\](.*?)\[\[/QUIZ_CONCEPT\]\]', raw_exam, re.DOTALL)
                
                if q_match:
                    st.session_state.active_question = clean_html_tags(q_match.group(1).strip())
                    st.session_state.active_concept = clean_html_tags(c_match.group(1).strip()) if c_match else "Chapter Exam"
                else:
                    st.session_state.active_question = clean_html_tags(raw_exam)
                    st.session_state.active_concept = st.session_state.active_chapter_name
                st.rerun()

# Optional Quiz Button for Direct Topic Questions
elif st.session_state.last_topic_notes and not st.session_state.active_question:
    if st.button("📝 Test My Knowledge on This Topic", use_container_width=True):
        with st.spinner("Generating scenario test for this topic..."):
            topic_exam_prompt = f"""
            Based strictly on this lesson content:
            {st.session_state.last_topic_notes[:10000]}
            Create ONE practical Ghanaian scenario question testing the topic just explained.
            Output using these exact markers (no HTML tags):
            [[QUIZ_CONCEPT]]
            Topic Mastery Check
            [[/QUIZ_CONCEPT]]
            [[QUIZ_QUESTION]]
            Your detailed Ghanaian scenario question here...
            [[/QUIZ_QUESTION]]
            """
            raw_exam = ask_ai(topic_exam_prompt, selected_model)
            q_match = re.search(r'\[\[QUIZ_QUESTION\]\](.*?)\[\[/QUIZ_QUESTION\]\]', raw_exam, re.DOTALL)
            c_match = re.search(r'\[\[QUIZ_CONCEPT\]\](.*?)\[\[/QUIZ_CONCEPT\]\]', raw_exam, re.DOTALL)
            st.session_state.active_question = clean_html_tags(q_match.group(1).strip()) if q_match else clean_html_tags(raw_exam)
            st.session_state.active_concept = clean_html_tags(c_match.group(1).strip()) if c_match else "Topic Check"
            st.rerun()

# ==============================================================================
# 🎯 DEDICATED QUIZ & GRADING WORKSPACE
# ==============================================================================
if st.session_state.active_question:
    st.divider()
    with st.container():
        st.markdown(f"### 🎯 {st.session_state.active_concept}\n{st.session_state.active_question}")
        
        with st.form("quiz_answer_form"):
            quiz_answer = st.text_area(
                "Type your complete answer below:",
                placeholder="Write your detailed response or use Win + H to speak...",
                height=160,
                key="quiz_input_box"
            )
            submit_quiz = st.form_submit_button("Submit Answer for Grading 📝", use_container_width=True)

        if submit_quiz and quiz_answer.strip():
            with st.spinner("Grading your answer against the textbook..."):
                ref_notes = st.session_state.active_chapter_notes or st.session_state.last_topic_notes
                grading_prompt = f"""
                You are an objective academic evaluator for {selected_subject}.
                Language style: {language_mode}

                QUESTIONS:
                "{st.session_state.active_question}"

                STUDENT'S ANSWERS:
                "{quiz_answer}"

                REFERENCE NOTES:
                {ref_notes[:10000]}

                FORMATTING RULE: Clean Markdown ONLY. NO HTML tags.

                Task:
                1. State the verdict at the top:
                   ✅ FULLY CORRECT  OR  ⚠️ PARTIALLY CORRECT  OR  ❌ INCORRECT
                2. Grade their response strictly against the course principles.
                3. Use a relatable Ghanaian analogy for any point they missed.
                """
                grade_feedback = clean_html_tags(ask_ai(grading_prompt, selected_model))
                grade_audio = text_to_speech(grade_feedback) if enable_voice else None

                concept = st.session_state.active_concept or "Topic Exam"
                if "FULLY CORRECT" in grade_feedback.upper():
                    if concept not in memory["mastered_topics"]: memory["mastered_topics"].append(concept)
                    if concept in memory["weak_topics"]: memory["weak_topics"].remove(concept)
                elif "INCORRECT" in grade_feedback.upper():
                    if concept not in memory["weak_topics"]: memory["weak_topics"].append(concept)
                save_memory(selected_subject, memory)

                st.session_state.messages.append({"role": "user", "content": f"**My Answer:**\n{quiz_answer}"})
                st.session_state.messages.append({"role": "assistant", "content": f"### 📊 Evaluation\n\n{grade_feedback}", "audio": grade_audio})
                
                st.session_state.active_question = None
                st.session_state.active_concept = None
                st.rerun()

# ==============================================================================
# 💬 CHAT INPUT: ROUTING CHAPTERS VS DIRECT QUESTIONS
# ==============================================================================
user_input = st.chat_input("Ask a direct topic question OR type 'Chapter 2'...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.session_state.active_question = None

    with st.chat_message("user"):
        st.markdown(user_input)

    # Check if user explicitly asked for a chapter (e.g., "Chapter 2", "ch 4")
    ch_match = re.search(r'\b(?:chapter|ch)\s*(\d+)\b', user_input.lower())
    
    if ch_match:
        # --- CHAPTER MODE (Uses Learning Outcomes Roadmap) ---
        relevant_notes = get_relevant_content(docs_dict, user_input)
        if not relevant_notes.strip():
            st.session_state.messages.append({"role": "assistant", "content": "⚠️ No notes found for this subject. Please upload your PDFs in the sidebar."})
            st.rerun()

        st.session_state.active_chapter_notes = relevant_notes
        st.session_state.active_chapter_name = f"Chapter {ch_match.group(1)}"
        st.session_state.obj_index = 1

        with st.spinner("Preparing deep-dive lecture for Objective 1..."):
            lesson = teach_objective(st.session_state.active_chapter_name, st.session_state.active_chapter_notes, 1)
            audio_fp = text_to_speech(lesson) if enable_voice else None
            st.session_state.messages.append({"role": "assistant", "content": lesson, "audio": audio_fp})
            st.rerun()
    else:
        # --- DIRECT TOPIC / QUESTION MODE (Skips Learning Objectives, Teaches Directly!) ---
        # Clear chapter mode unless it's a short follow-up inside a chapter
        relevant_notes = get_relevant_content(docs_dict, user_input)
        if not relevant_notes.strip():
            st.session_state.messages.append({"role": "assistant", "content": "⚠️ No notes found for this subject. Please upload your PDFs in the sidebar."})
            st.rerun()

        st.session_state.last_topic_notes = relevant_notes

        with st.spinner("Searching your textbooks and preparing a deep explanation..."):
            direct_prompt = f"""
            You are a master university professor and personal tutor for {selected_subject}.
            Language/Style: {language_mode}

            RELEVANT COURSE NOTES & TEXTBOOK EXCERPTS:
            {relevant_notes}

            STUDENT'S SPECIFIC QUESTION / TOPIC REQUEST:
            "{user_input}"

            ==================================================
            DIRECT IN-DEPTH TEACHING RULES:
            ==================================================
            1. DO NOT list chapter learning objectives! Answer the student's exact question directly.
            2. GO IN-DEPTH (NO LAZY TABLES OR UNEXPLAINED TERMS):
               - Fully break down every single category, strategy, guideline, condition, or mechanism mentioned in the notes.
               - Explain *what* each one is, *when/why* it applies (exact conditions/guidelines), and *how* it works in practice.
            3. GHANAIAN REAL-LIFE SCENARIOS:
               - For each major category or concept you teach, give a real-world Ghanaian business/tech example (e.g., MTN Ghana, Melcom, Kasapreko, GCB Bank, Hubtel, or local startups) showing the exact conditions in action.
            4. FORMATTING:
               - Pure Markdown ONLY. NEVER use HTML tags (<br>, <li>, <b>).
            """
            direct_reply = clean_html_tags(ask_ai(direct_prompt, selected_model))
            audio_fp = text_to_speech(direct_reply) if enable_voice else None
            st.session_state.messages.append({"role": "assistant", "content": direct_reply, "audio": audio_fp})
            st.rerun()
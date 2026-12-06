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

# 2. INITIALIZE GROQ CLIENT
GROQ_API_KEY = st.secrets.get("GROQ_API_KEY", os.environ.get("GROQ_API_KEY", ""))
client = Groq(api_key=GROQ_API_KEY)

ELEVENLABS_API_KEY = st.secrets.get("ELEVENLABS_API_KEY", os.environ.get("ELEVENLABS_API_KEY", ""))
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

@st.cache_data(show_spinner="📖 Indexing textbook and chapters...")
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
                    # Read up to 500 pages (covers full textbooks)
                    total_pages = min(len(reader.pages), 500)
                    
                    for i in range(total_pages):
                        page_text = reader.pages[i].extract_text()
                        if page_text:
                            # Tag the page number clearly so we can locate chapters
                            text += f"\n[Page {i+1}]\n" + page_text
                except Exception as e:
                    print(f"Error reading {file}: {e}")
            elif file.endswith(".txt"):
                with open(p, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
                    
            if text.strip():
                docs[file] = text
    return docs

import re

def get_relevant_content(docs_dict, user_message):
    targeted_content = ""
    msg = user_message.lower()

    # 1. Extract requested chapter number (e.g. "chapter 1", "ch 4")
    match = re.search(r'\b(?:chapter|ch)\s*(\d+)\b', msg)
    requested_num = match.group(1) if match else None

    # --- STRATEGY 1: Separate Slide/Chapter files ---
    if requested_num:
        for filename, content in docs_dict.items():
            fname_clean = filename.lower().replace("_", " ").replace("-", " ")
            if re.search(rf'\b(?:chapter|ch)\s*0*{requested_num}\b', fname_clean):
                targeted_content += f"\n=== FROM FILE: {filename} ===\n" + content[:16000]

    # --- STRATEGY 2: Single Large Textbook (Schwalbe / Hall / Otero) ---
    # Lock onto where "Chapter X" meets "LEARNING OBJECTIVES" (The TRUE Start)
    if requested_num and not targeted_content:
        for filename, content in docs_dict.items():
            # Search for Chapter X followed immediately by Learning Objectives/Outcomes
            lo_pattern = rf'(?i)chapter\s+{requested_num}\b[\s\S]{{0,600}}learning\s+objectives'
            lo_match = re.search(lo_pattern, content)
            
            if lo_match:
                start_pos = lo_match.start()
                # Grab 22,000 characters from the exact start of the chapter
                chapter_text = content[start_pos : start_pos + 22000]
                targeted_content = f"\n=== CHAPTER {requested_num} (START & OBJECTIVES) FROM {filename} ===\n" + chapter_text
                break
                
            # Fallback: Look for the first major heading of Chapter X after page 15
            if not targeted_content:
                title_pattern = rf'(?i)chapter\s+{requested_num}\b[:\s\-–—]+[^\n]+'
                for m in re.finditer(title_pattern, content):
                    # Skip table of contents (usually first 10,000 chars)
                    if m.start() > 10000:
                        targeted_content = f"\n=== CHAPTER {requested_num} FROM {filename} ===\n" + content[m.start() : m.start() + 20000]
                        break

    # --- STRATEGY 3: Topic / Keyword Fallback ---
    if not targeted_content:
        keywords = [w for w in msg.split() if len(w) > 3 and w not in ["study", "explain", "chapter", "please", "teach"]]
        for filename, content in docs_dict.items():
            for kw in keywords:
                pos = content.lower().find(kw)
                if pos != -1 and pos > 10000:
                    start = max(0, pos - 200)
                    targeted_content += f"\n=== TOPIC '{kw}' FROM {filename} ===\n" + content[start : start + 12000]
                    break
            if len(targeted_content) > 10000:
                break

    # Default fallback
    if not targeted_content:
        for filename, content in docs_dict.items():
            targeted_content += content[:12000]
            break

    return targeted_content[:24000]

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
    """Fetches chat models, filtering out restricted/audio models."""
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
        messages=[
            {"role": "user", "content": prompt}
        ],
        model=model_name,
        temperature=0.6,
    )
    return chat_completion.choices[0].message.content.strip()

# 4. CLEAN AUDIO ENGINE (No dashes, pipes, or asterisks)
def clean_text_for_speech(text):
    """
    Prepares text for natural human speech:
    - Adds pauses to headings and titles.
    - Adds natural pauses/commas between table columns and rows.
    - Strips markdown noise while preserving speech rhythm.
    """
    if not text:
        return ""

    # 1. Clean HTML first
    text = clean_html_tags(text)
    
    # 2. Handle Tables: Turn pipes '|' into commas for table cells
    # Convert "| Era | Dominant Approach | What Changed |" -> "Era, Dominant Approach, What Changed."
    lines = text.split("\n")
    processed_lines = []
    
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
            
        # If it's a markdown table separator line (e.g. |---|---|), skip it entirely
        if re.match(r'^\|?[\s\-:|]+\|?$', stripped):
            continue
            
        # If it's a table row with pipes '|'
        if "|" in stripped:
            cells = [c.strip() for c in stripped.split("|") if c.strip()]
            # Join cells with a comma and pause, end the row with a full stop
            line_speech = ", ".join(cells) + "."
            processed_lines.append(line_speech)
        else:
            # If it's a heading or normal line without punctuation at the end, add a full stop!
            if not stripped.endswith(('.', '!', '?', ':', ';')):
                stripped += "."
            processed_lines.append(stripped)

    # Rejoin lines with natural spacing
    full_speech = " ".join(processed_lines)

    # 3. Strip special symbols, bullets, hashes, bold markers
    full_speech = re.sub(r'[*#_~`>]', ' ', full_speech)
    full_speech = re.sub(r'\[.*?\]', '', full_speech)  # Remove tags like [CHALLENGE: ...]
    
    # 4. Clean up redundant punctuation (e.g., '..', ',.')
    full_speech = re.sub(r'\s*,\s*\.', '.', full_speech)
    full_speech = re.sub(r'\.{2,}', '.', full_speech)
    full_speech = re.sub(r'\s+', ' ', full_speech).strip()

    return full_speech

def clean_html_tags(text):
    """Converts HTML markup into clean markdown and strips residual tags."""
    if not text:
        return ""
    # Convert breaks to real linebreaks
    text = re.sub(r'<\s*br\s*/?>', '\n', text, flags=re.IGNORECASE)
    # Convert list items to clean markdown bullets
    text = re.sub(r'<\s*li\s*>', '\n* ', text, flags=re.IGNORECASE)
    # Remove closing tags and other common tags
    text = re.sub(r'</\s*(li|ul|ol|p|div)\s*>', '\n', text, flags=re.IGNORECASE)
    text = re.sub(r'<\s*b\s*>', '**', text, flags=re.IGNORECASE)
    text = re.sub(r'</\s*b\s*>', '**', text, flags=re.IGNORECASE)
    # Strip any remaining lingering HTML tags
    text = re.sub(r'<[^>]+>', '', text)
    # Normalize multiple linebreaks
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

def text_to_speech(text):
    """
    Ultra-realistic, expressive voice with human pauses, inflection, 
    and punctuation respect using ElevenLabs.
    """
    # Clean HTML or result tags, but KEEP punctuation (. , ? !)
    clean_text = clean_html_tags(text)
    clean_text = re.sub(r'\[.*?\]', '', clean_text)
    clean_text = re.sub(r'[*#_~`>|\-]', ' ', clean_text)
    clean_text = re.sub(r'\s+', ' ', clean_text).strip()

    # Limit to ~400 characters per response to conserve free tier quota
    spoken_text = clean_text[:7500]

    # 1. Try ElevenLabs First
    if eleven_client and ELEVENLABS_API_KEY:
        try:
            # Voice IDs you can pick:
            # '21m00Tcm4TlvDq8ikWAM' -> Rachel (Calm & Clear Tutor)
            # 'pNInz6obpgDQGcFmaJgB' -> Adam (Natural & Deep)
            audio_generator = eleven_client.text_to_speech.convert(
                voice_id="21m00Tcm4TlvDq8ikWAM",  # Rachel
                text=spoken_text,
                model_id="eleven_multilingual_v2"
            )
            # Collect audio chunks into raw bytes
            audio_bytes = b"".join(audio_generator)
            return audio_bytes
        except Exception as e:
            print(f"ElevenLabs error (falling back to standard): {e}")

    # 2. Fallback to gTTS if ElevenLabs key is missing or quota runs out
    try:
        tts = gTTS(text=spoken_text, lang='en', slow=False)
        fp = io.BytesIO()
        tts.write_to_fp(fp)
        return fp.getvalue()
    except Exception as e:
        print(f"Fallback TTS failed: {e}")
        return None

# 5. SIDEBAR CONTROLS
st.sidebar.title("Study Dashboard")

available_models = get_clean_models()
selected_model = st.sidebar.selectbox("Choose AI Model", available_models)

subjects = get_subjects()
selected_subject = st.sidebar.selectbox("Select Subject", subjects)

# Load course documents into memory
docs_dict = load_all_course_files(selected_subject)
total_files = len(docs_dict)

if total_files == 0:
    st.sidebar.warning("⚠️ No materials found in this folder!")
else:
    st.sidebar.success(f"📚 {total_files} Course Files Active in Memory")

# Language Style
language_mode = st.sidebar.selectbox(
    "Tutor Language Style",
    [
        "English with Ghanaian Real-Life Context", 
        "Twi (Asante / Akuapem) + English Mix",
        "Ghanaian Pidgin (Informal & Fun)",
        "Ga + English Mix",
        "Ewe + English Mix"
    ]
)

# Upload File Directly via UI
st.sidebar.subheader("Upload Material")
uploaded_file = st.sidebar.file_uploader(f"Add PDF/TXT", type=["pdf", "txt"])
if uploaded_file is not None:
    dest_dir = BASE_NOTES_DIR if selected_subject == "Main Notes" else os.path.join(BASE_NOTES_DIR, selected_subject)
    with open(os.path.join(dest_dir, uploaded_file.name), "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.cache_data.clear()
    st.sidebar.success(f"Saved {uploaded_file.name}! Please refresh.")

# Voice Toggle
enable_voice = st.sidebar.checkbox("🔊 Read answers out loud", value=True)

# Clear Chat Button
if st.sidebar.button("Clear Chat / New Session", use_container_width=True):
    st.session_state.messages = [
        {"role": "assistant", "content": f"Session cleared! What would you like to study next in **{selected_subject}**?"}
    ]
    st.rerun()

# Memory & Progress Tracking
memory = load_memory(selected_subject)
st.sidebar.divider()
st.sidebar.subheader("Mastery Progress")
col1, col2 = st.sidebar.columns(2)
col1.metric("Mastered", len(memory["mastered_topics"]))
col2.metric("Weak Spots", len(memory["weak_topics"]))

# 6. MAIN WORKSPACE & CHAT
st.title(f"🎓 AI Tutor: {selected_subject}")
st.caption(f"Model: `{selected_model}` | Language: `{language_mode}`")

# Track active quiz questions in session state
if "active_question" not in st.session_state:
    st.session_state.active_question = None
if "active_concept" not in st.session_state:
    st.session_state.active_concept = None
if "messages" not in st.session_state or st.session_state.get("last_subject") != selected_subject:
    st.session_state.last_subject = selected_subject
    st.session_state.messages = [
        {"role": "assistant", "content": f"Hello! Ready to study **{selected_subject}**. Which chapter should we tackle?"}
    ]

# Render Message History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "audio" in msg and msg["audio"]:
            st.audio(msg["audio"], format="audio/mp3")

# ==============================================================================
# 🎯 DEDICATED QUIZ & GRADING WORKSPACE (Separate from Chat)
# ==============================================================================
if st.session_state.active_question:
    st.divider()
    with st.container():
        st.markdown(f"### 🎯 Challenge Question:\n**{st.session_state.active_question}**")
        
        with st.form("quiz_answer_form"):
            quiz_answer = st.text_area(
                "Write your answer here (apply the concept using real scenarios):",
                placeholder="Type your explanation or press Win + H to speak...",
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

                Task:
                1. Explicitly state whether the answer is:
                   ✅ FULLY CORRECT
                   ⚠️ PARTIALLY CORRECT
                   ❌ INCORRECT
                2. Explain WHY based strictly on the lecture notes principles.
                3. If they missed something, give a quick, memorable Ghanaian scenario analogy to fix the mental model.
                4. Conclude with 1 sentence telling them what to study next.

                FORMATTING RULE:
                - Output in clean, pure standard Markdown ONLY.
                - NEVER use HTML tags (NO <li>, <br>, <b>, <ul>, <p>). Use standard Markdown asterisks and line breaks instead.
                """
                grade_feedback = clean_html_tags(ask_ai(grading_prompt, selected_model))
                grade_audio = text_to_speech(grade_feedback) if enable_voice else None

                # Update memory tracker
                concept = st.session_state.active_concept or "Recent Concept"
                if "FULLY CORRECT" in grade_feedback.upper():
                    if concept not in memory["mastered_topics"]: memory["mastered_topics"].append(concept)
                    if concept in memory["weak_topics"]: memory["weak_topics"].remove(concept)
                elif "INCORRECT" in grade_feedback.upper():
                    if concept not in memory["weak_topics"]: memory["weak_topics"].append(concept)
                save_memory(selected_subject, memory)

                # Append user answer and tutor grade to chat log
                st.session_state.messages.append({"role": "user", "content": f"**My Answer to Challenge:**\n{quiz_answer}"})
                st.session_state.messages.append({"role": "assistant", "content": f"### 📊 Evaluation Result\n\n{grade_feedback}", "audio": grade_audio})
                
                # Clear active question so student can proceed
                st.session_state.active_question = None
                st.session_state.active_concept = None
                st.rerun()

# ==============================================================================
# 💬 INQUIRY & LESSON CHAT (For asking questions or requesting chapters)
# ==============================================================================
user_input = st.chat_input("Ask a question, request a chapter (e.g. 'Chapter 2')...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    relevant_notes = get_relevant_content(docs_dict, user_input)

    if not relevant_notes.strip():
        bot_response = "⚠️ No notes found for this subject. Please upload your PDFs in the sidebar."
        with st.chat_message("assistant"):
            st.markdown(bot_response)
        st.session_state.messages.append({"role": "assistant", "content": bot_response})
    else:
        with st.spinner("Tutor is preparing the lesson..."):
            combined_prompt = f"""
            You are a master academic tutor teaching {selected_subject}.
            Language/Style: {language_mode}

            LECTURE NOTES (PRIMARY TRUTH):
            {relevant_notes}

            STUDENT TRACKER:
            Mastered: {memory['mastered_topics']}
            Weak Spots: {memory['weak_topics']}

            STUDENT MESSAGE: "{user_input}"

            ==================================================
            MANDATORY LEARNING OBJECTIVES PROTOCOL:
            ==================================================
            1. START WITH THE LEARNING OBJECTIVES:
               - Locate the "LEARNING OBJECTIVES" block at the start of the chapter text.
               - In your response, explicitly list the 4 to 5 Learning Objectives so the student sees the roadmap.

            2. TEACH IN SEQUENTIAL ORDER (START AT OBJECTIVE 1):
               - Begin teaching Objective 1 thoroughly:
                 * (e.g. For Chapter 1: Define what a Project is, explain the Triple Constraint [Scope, Time, Cost], and why IT projects need project management).
               - DO NOT jump ahead to end-of-chapter quiz questions, summaries, or random case study tables!

            3. REAL-WORLD GHANAIAN SCENARIO:
               - Ground Objective 1 in everyday Ghanaian life (e.g., building a house in Accra, launching a MoMo feature, organizing an event).

            4. STRUCTURE YOUR LESSON INTO THESE 4 CLEAN PARTS:
               ### Chapter Learning Objectives
               (Bullet list of the 4-5 core outcomes from the book)

               ### Detailed Teaching: Objective 1
               (Deep, clear breakdown of the first foundational concept, terms, and constraints)

               ### 🇬🇭 Real-Life Scenario
               (Relatable Ghanaian analogy illustrating this exact objective)

               ### Quick Application Challenge
               [CHALLENGE: Concept Name | Your scenario question testing Objective 1]
            """

            raw_reply = ask_ai(combined_prompt, selected_model)

            # Extract challenge question to populate dedicated quiz box
            if "[CHALLENGE:" in raw_reply:
                try:
                    challenge_part = raw_reply.split("[CHALLENGE:")[1].split("]")[0]
                    c_name, c_q = [x.strip() for x in challenge_part.split("|", 1)]
                    st.session_state.active_concept = c_name
                    st.session_state.active_question = c_q
                    # Clean out the tag so chat looks pristine
                    clean_reply = clean_html_tags(raw_reply.split("[CHALLENGE:")[0].strip())
                except Exception:
                    clean_reply = raw_reply
            else:
                clean_reply = raw_reply

            audio_fp = text_to_speech(clean_reply) if enable_voice else None

            st.session_state.messages.append({
                "role": "assistant", 
                "content": clean_reply,
                "audio": audio_fp
            })
            st.rerun()
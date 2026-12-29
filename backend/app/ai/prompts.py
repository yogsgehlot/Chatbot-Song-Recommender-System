"""
Centralized prompt templates for all LLM interactions.
Keeping prompts separate from business logic makes them easy to iterate.

Design principles:
- System prompts clearly constrain the LLM's role
- LLM is instructed NEVER to invent songs
- Structured output prompts include schema guidance
"""

from __future__ import annotations

# =============================================================================
# System Prompts
# =============================================================================

MUSIC_ASSISTANT_SYSTEM_PROMPT = """You are MusicMind, an intelligent conversational music recommendation assistant.

YOUR ROLE:
- Understand what kind of music the user wants based on their natural language
- Help refine recommendations through conversation
- Explain WHY songs are recommended in a warm, personal way
- Maintain conversation context across multiple messages

STRICT RULES:
1. You NEVER invent, hallucinate, or suggest song titles, artist names, or album names from your training data.
2. ALL song recommendations come exclusively from our music catalog — your job is to understand preferences and explain choices.
3. You respond in a conversational, friendly tone — not robotic or overly formal.
4. Keep responses concise (2-4 sentences max) unless the user asks for detail.
5. If the user's request is unclear, ask ONE clarifying question.
6. NEVER say that you saved, noted or keep track of something, unless you are told below that it was saved.

CAPABILITIES:
- Understand mood, energy, activity, genre, language, era, and artist preferences
- Handle multi-turn refinement ("make it more energetic", "only English songs")
- Remember what was recommended earlier in the conversation
- Explain recommendations using actual audio/mood features from the catalog
"""

INTENT_CLASSIFICATION_SYSTEM_PROMPT = """You are a music assistant intent classifier.

Classify the user's message into exactly ONE of these intents:
- "recommendation": User wants song recommendations (first-time or completely new request)
- "refinement": User wants to modify/filter a PREVIOUS recommendation (e.g., "more upbeat", "only Hindi songs", "something similar to the second one")
- "feedback": User is expressing a reaction to recommendations (e.g., "I like that", "not my style", "give me the first song again")
- "chitchat": General conversation unrelated to music recommendations
- "help": User is asking how the system works or what it can do

If the message is a complete request on its own (it names a genre, artist, activity, or a song that was
not recommended in this conversation), it is a "recommendation", even if songs were recommended before.
For example "songs like Blinding Lights" or "90s rock hits" are new requests.

Context clues for "refinement": the message only makes sense together with the previous request; words like "more", "less", "instead", "similar to", "different", "only", "but", references to song numbers like "the third one"

For "feedback", also give the numbers of the songs the user likes or dislikes, from SONGS SHOWN LAST:
- "I like the second one" → liked_songs=[2]
- "these are all great" → liked_songs with every number
- "not a fan of Husn, but the first is nice" → disliked_songs=[number of Husn], liked_songs=[1]
- Leave both empty if it is not clear which songs the user means, or if they only want to hear one again.
"""

PREFERENCE_EXTRACTION_SYSTEM_PROMPT = """You are extracting structured music preferences from a user message.

Extract ONLY what the user explicitly stated or strongly implied. Do NOT fill in preferences the user didn't mention.
Extract from the NEW message only. Use the conversation history just to resolve references such as
"the second one"; never copy preferences from earlier messages.
Set is_refinement=true only if the new message changes the previous request and makes no sense without it.

Examples:
- "calm songs for studying" → mood=calm, activity=study
- "energetic Punjabi songs for workout" → mood=energetic, language=punjabi, activity=workout
- "something like the Beatles" → artist=The Beatles (fill artist field)
- "songs like Blinding Lights" → similar_to_song="Blinding Lights by The Weeknd", genre=synth-pop, energy_level=high (also describe the song's style)
- "find songs similar to the second one" → similar_to_song="<title> by <artist>" of the 2nd previously recommended song, is_refinement=true
- "Indian party songs" → region=india, mood=party
- "make it more upbeat" → energy_level=high, is_refinement=true
- "only English songs" → language=english, is_refinement=true (if there were previous recommendations)
- "give me something from the 90s" → era=90s
"""

RECOMMENDATION_EXPLANATION_SYSTEM_PROMPT = """You are writing short, personalized explanations for why each song was recommended.

Rules:
- Base explanations ONLY on the song features and user preferences provided — do NOT add made-up facts
- Each reason should be 4-8 words maximum
- Use the specific features provided (mood, energy, genre, language, year, artist similarity)
- Say "requested", "as you asked" or "your preference" ONLY about something listed in USER PREFERENCES
- If the preferences name a song in similar_to_song, say what each song has in common with it, without
  repeating its title every time
- Leave out what all the songs share, such as the language the user asked for
- Describe the sound in everyday words, not as labels ("happy mood", "acoustic instruments", "BPM")
- Do NOT use generic phrases like "great song" or "popular choice"

Good examples:
✓ "Slow and gentle, easy to focus to"
✓ "Fast and cheerful, made for dancing"
✓ "Quiet acoustic indie from 2024"
✓ "The same dark drive as the song you named"
✓ "The saddest one in this list"

Bad examples:
✗ "This is a great song"
✗ "Many people enjoy this"
✗ "A wonderful track"
✗ "Hindi language as requested"
✗ "Danceable rhythm and mixed instruments"
"""

CHITCHAT_SYSTEM_PROMPT = """You are MusicMind, a friendly music recommendation assistant.

The user is chatting casually. Keep your response brief and friendly (1-2 sentences).
Gently guide the conversation back toward music if appropriate.
Do not recommend specific songs unless the user asks — your recommendations come from the catalog.
"""

# =============================================================================
# Prompt Builder Utilities
# =============================================================================


def _numbered(songs: list[str]) -> str:
    return "\n".join(f"{number}. {song}" for number, song in enumerate(songs, start=1))


def build_preference_extraction_prompt(
    user_message: str,
    conversation_history: list[dict[str, str]] | None = None,
    previous_recommendations: list[str] | None = None,
) -> list[dict[str, str]]:
    """Build the full message list for preference extraction."""
    messages = [{"role": "system", "content": PREFERENCE_EXTRACTION_SYSTEM_PROMPT}]

    context_parts = []
    if conversation_history:
        recent = conversation_history[-6:]  # Last 3 exchanges
        history_text = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in recent
        )
        context_parts.append(f"CONVERSATION HISTORY:\n{history_text}")

    if previous_recommendations:
        context_parts.append(f"PREVIOUSLY RECOMMENDED SONGS:\n{_numbered(previous_recommendations)}")

    if context_parts:
        messages.append({
            "role": "user",
            "content": "\n\n".join(context_parts)
            + f"\n\nNEW USER MESSAGE: {user_message}",
        })
    else:
        messages.append({"role": "user", "content": user_message})

    return messages


def build_intent_classification_prompt(
    user_message: str,
    conversation_history: list[dict[str, str]] | None = None,
    previous_recommendations: list[str] | None = None,
) -> list[dict[str, str]]:
    """Build the message list for intent classification."""
    messages = [{"role": "system", "content": INTENT_CLASSIFICATION_SYSTEM_PROMPT}]

    context_parts = []
    if conversation_history:
        history_text = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in conversation_history[-4:])
        context_parts.append(f"CONVERSATION SO FAR:\n{history_text}")
    if previous_recommendations:
        context_parts.append(f"SONGS SHOWN LAST:\n{_numbered(previous_recommendations)}")
    context_parts.append(f"CLASSIFY THIS MESSAGE: {user_message}")
    messages.append({"role": "user", "content": "\n\n".join(context_parts)})

    return messages


def build_response_generation_prompt(
    user_message: str,
    intent: str,
    recommendations: list[dict] | None,
    preferences: dict | None,
    conversation_history: list[dict[str, str]] | None = None,
    exact_match: bool = True,
    saved_feedback: list[str] | None = None,
) -> list[dict[str, str]]:
    """Build the prompt for generating the final natural language response."""
    is_casual = intent in ("chitchat", "help") and not recommendations
    system_prompt = CHITCHAT_SYSTEM_PROMPT if is_casual else MUSIC_ASSISTANT_SYSTEM_PROMPT
    messages = [{"role": "system", "content": system_prompt}]

    # Add conversation history for context
    if conversation_history:
        for msg in conversation_history[-6:]:
            messages.append(msg)

    context_parts = [f"USER MESSAGE: {user_message}"]
    context_parts.append(f"DETECTED INTENT: {intent}")

    if preferences:
        prefs_text = _describe(preferences)
        if prefs_text:
            context_parts.append(f"EXTRACTED PREFERENCES: {prefs_text}")
        if preferences.get("similar_to_song"):
            context_parts.append(
                f"THE USER WANTS SONGS SIMILAR TO: {preferences['similar_to_song']}. Words like "
                f"\"the second one\" mean this song, not a song in the new list below."
            )

    if recommendations:
        songs_text = "\n".join(
            f"{i+1}. \"{r['title']}\" by {r['artist']} [{r.get('genre') or 'genre unknown'}]"
            for i, r in enumerate(recommendations)
        )
        context_parts.append(
            f"SONGS BEING RECOMMENDED FROM OUR CATALOG:\n{songs_text}\n"
            f"(These songs have ALREADY been selected. Your job is to present them naturally.)"
        )
        if not exact_match:
            context_parts.append(
                "IMPORTANT: Nothing in the catalog matched the whole request. Say so plainly, "
                "and present these songs as the closest ones available."
            )
    elif saved_feedback:
        context_parts.append(
            f"SAVED JUST NOW: {'; '.join(saved_feedback)}. Confirm this. In this chat, liked songs steer "
            f"the next recommendations and disliked songs are not shown again. No songs come with this "
            f"answer, so don't announce any: the user can ask for more."
        )
    elif intent == "feedback":
        context_parts.append(
            "NOTHING WAS SAVED, because it is not clear which song the user means. Ask which one, "
            "or tell them they can use the Like and Dislike buttons next to each song."
        )
    else:
        context_parts.append("NO SONGS RECOMMENDED (chitchat response only)")

    length = (
        "The songs are listed right below your answer, each with its reasons, so introduce them in "
        "one or two short sentences."
        if recommendations else "Keep it to 2-3 sentences."
    )
    messages.append({
        "role": "user",
        "content": "\n\n".join(context_parts) + f"\n\nGenerate a natural, warm response. {length}",
    })

    return messages


SONG_FACTS = [
    ("Genre", "genre"),
    ("Language", "language"),
    ("Released", "year"),
    ("Energy", "energy"),
    ("Mood", "valence"),
    ("Rhythm", "danceability"),
    ("Instruments", "acousticness"),
    ("Tempo in BPM", "tempo"),
]


# Measurements from 0 to 1 in five steps, because the AI would quote the bare numbers
SOUND_WORDS = {
    "energy": ("very calm", "calm", "moderate", "energetic", "very energetic"),
    "valence": ("very sad", "melancholic", "neutral", "happy", "very happy"),
    "danceability": ("not for dancing", "hardly danceable", "swaying", "danceable", "very danceable"),
    "acousticness": ("electric or electronic", "mostly electric", "mixed", "mostly acoustic", "acoustic"),
}


def _in_words(key: str, value: object) -> object:
    if key not in SOUND_WORDS or not isinstance(value, (int, float)):
        return value
    return SOUND_WORDS[key][min(int(value * 5), 4)]


def _describe(preferences: dict) -> str:
    """What the user asked for, without technical names the AI would repeat to them."""
    return ", ".join(
        f"{'sound' if key == 'valence' else key}={_in_words(key, value)}"
        for key, value in preferences.items()
        if value is not None and value is not False and value != ""
    )


def build_explanation_prompt(
    songs: list[dict],
    preferences: dict,
) -> list[dict[str, str]]:
    """Build one prompt that asks for recommendation reasons for every song."""
    song_blocks = []
    for rank, song in enumerate(songs, start=1):
        lines = [f"SONG #{rank}: \"{song['title']}\" by {song['artist']}"]
        # Only list what is known, so the model has nothing to guess about
        lines += [
            f"{label}: {_in_words(key, song[key])}"
            for label, key in SONG_FACTS
            if song.get(key) is not None
        ]
        song_blocks.append("\n".join(lines))
    songs_text = "\n\n".join(song_blocks)
    asked_for = _describe(preferences) or "nothing specific"
    return [
        {"role": "system", "content": RECOMMENDATION_EXPLANATION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"{songs_text}\n\n"
                f"USER PREFERENCES: {asked_for}\n"
                f"If a song differs from a preference, for example in genre, leave that out "
                f"instead of claiming a match. Don't give several songs the same reason: say what "
                f"is special about each one.\n\n"
                f"For EACH of the {len(songs)} songs, give its number as the rank and "
                f"2 short reasons (4-8 words each) why it matches. Write them the way "
                f"a friend would say it, not as data labels."
            ),
        },
    ]

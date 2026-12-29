"""
LangGraph conversational workflow for the music recommendation assistant.

State machine with nodes:
  classify_intent → extract_preferences → retrieve_candidates → rank_results →
  generate_explanations + generate_response (run at the same time)

Conditional routing:
  - recommendation/refinement → full recommendation pipeline
  - chitchat/help → direct LLM response
  - feedback → find out which songs are meant, respond (the chat service saves it)
"""

from __future__ import annotations

import logging
from typing import Any

from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from app.config import get_settings

logger = logging.getLogger(__name__)

RATE_LIMIT_ERROR = "LLM usage limit reached"
RATE_LIMIT_MESSAGE = (
    "I've reached the AI service's usage limit, so I can't read your message right now. "
    "Please wait a minute and try again."
)


# =============================================================================
# State
# =============================================================================


class ConversationState(TypedDict):
    """The full state passed between LangGraph nodes."""

    # Input
    session_id: str
    current_message: str

    # Conversation history — list of {"role": str, "content": str}
    messages: list[dict[str, str]]

    # Classification
    intent: str  # "recommendation" | "refinement" | "feedback" | "chitchat" | "help"

    # Preferences extracted from current message
    current_preferences: dict[str, Any]

    # Accumulated preferences across the session (merged)
    accumulated_preferences: dict[str, Any]

    # Region, language and genre picked on the page; these override what the message says
    filters: dict[str, Any]

    # Songs already recommended this session (IDs)
    recommended_song_ids: list[str]

    # The songs shown last, in order, so "the second one" can be resolved
    previous_recommendations: list[str]
    previous_song_ids: list[str]

    # Likes and dislikes said in this message: song ID → "like" or "dislike"
    feedback: dict[str, str]

    # Session feedback
    liked_song_ids: list[str]
    disliked_song_ids: list[str]

    # Recommendation pipeline results
    raw_candidates: list[dict[str, Any]]
    final_recommendations: list[dict[str, Any]]

    # Output
    response_text: str
    error: str | None


# =============================================================================
# Node Functions
# =============================================================================


def _is_rate_limit(error: Exception) -> bool:
    """True if the LLM provider refused the call because a usage limit was reached."""
    return "429" in str(error)


def _active_preferences(state: ConversationState) -> dict[str, Any]:
    """What the songs were selected by: the conversation so far plus the page's filters."""
    filters = {k: v for k, v in (state.get("filters") or {}).items() if v not in (None, "")}
    return {**state.get("accumulated_preferences", {}), **filters}


def node_classify_intent(state: ConversationState, llm_client: Any, prompts: Any) -> dict:
    """Classify the user's intent using the LLM, and which songs they said they like or dislike."""
    from app.models.schemas import IntentClassification

    feedback: dict[str, str] = {}
    try:
        messages = prompts.build_intent_classification_prompt(
            user_message=state["current_message"],
            conversation_history=state["messages"],
            previous_recommendations=state.get("previous_recommendations"),
        )
        classification: IntentClassification = llm_client.structured_output(
            messages, IntentClassification
        )
        intent = classification.intent
        logger.debug("Intent classified as %r (confidence=%.2f)", intent, classification.confidence)
        if intent == "feedback":
            song_ids = dict(enumerate(state.get("previous_song_ids", []), start=1))
            for numbers, kind in ((classification.liked_songs, "like"), (classification.disliked_songs, "dislike")):
                feedback.update({song_ids[number]: kind for number in numbers if number in song_ids})
    except Exception as e:
        logger.warning("Intent classification failed: %s — defaulting to 'recommendation'", e)
        intent = "recommendation"

    return {"intent": intent, "feedback": feedback}


def node_extract_preferences(
    state: ConversationState, llm_client: Any, prompts: Any
) -> dict:
    """Extract structured preferences from the user message using the LLM."""
    from app.models.schemas import MusicPreference

    try:
        messages = prompts.build_preference_extraction_prompt(
            user_message=state["current_message"],
            conversation_history=state["messages"],
            previous_recommendations=state.get("previous_recommendations"),
        )
        prefs: MusicPreference = llm_client.structured_output(messages, MusicPreference)
        current_prefs = {k: v for k, v in prefs.model_dump().items() if v is not None}
    except Exception as e:
        logger.warning("Preference extraction failed: %s — keeping previous preferences", e)
        return {
            "current_preferences": {},
            "error": RATE_LIMIT_ERROR if _is_rate_limit(e) else "Could not understand the request",
        }

    # Merge with accumulated preferences
    is_refinement = current_prefs.pop("is_refinement", False)
    accumulated = dict(state.get("accumulated_preferences", {}))

    if is_refinement or state["intent"] == "refinement":
        # Only update fields that the user explicitly mentioned
        accumulated.update({k: v for k, v in current_prefs.items() if v})
    else:
        # Fresh request: forget the earlier ones. A language for every request is set by the page's filter
        accumulated = current_prefs

    logger.debug("Merged preferences: %s", accumulated)
    return {
        "current_preferences": current_prefs,
        "accumulated_preferences": accumulated,
        "error": None,
    }


def node_retrieve_candidates(
    state: ConversationState, engine: Any
) -> dict:
    """Retrieve candidate songs from the recommendation engine."""
    prefs = state.get("accumulated_preferences", {})
    liked_ids = list(state.get("liked_song_ids", []))
    # The user already has the songs they liked, so show new ones that sound similar
    exclude_ids = [*state.get("disliked_song_ids", []), *liked_ids]

    # For refinements, also exclude what we've already shown
    if state.get("intent") == "refinement":
        exclude_ids.extend(state.get("recommended_song_ids", []))

    try:
        candidates = engine.recommend(
            preferences=prefs,
            n=get_settings().default_recommendation_count,
            exclude_ids=exclude_ids,
            liked_ids=liked_ids,
            filters=state.get("filters"),
        )
    except Exception as e:
        logger.error("Recommendation engine error: %s", e)
        # Fallback: return popular songs
        return {
            "raw_candidates": engine.get_popular(n=get_settings().default_recommendation_count),
            "error": "Recommendation engine failed",
        }

    logger.debug("Retrieved %d candidates", len(candidates))
    return {"raw_candidates": candidates}


def node_rank_results(state: ConversationState) -> dict:
    """Publish the engine's ranking; explanations and response both start from it."""
    return {"final_recommendations": state.get("raw_candidates", [])}


def node_generate_explanations(
    state: ConversationState, llm_client: Any, prompts: Any
) -> dict:
    """Generate LLM-written explanations for all recommended songs in one call."""
    from app.models.schemas import SongExplanationBatch

    recommendations = state.get("final_recommendations", [])
    if not recommendations:
        return {}

    preferences = _active_preferences(state)
    if preferences.get("similar_to_song"):
        # The rest is the AI's own description of that song, not something the user asked for
        preferences = {"similar_to_song": preferences["similar_to_song"], **state.get("filters", {})}

    try:
        messages = prompts.build_explanation_prompt(songs=recommendations, preferences=preferences)
        batch: SongExplanationBatch = llm_client.structured_output(messages, SongExplanationBatch)
        reasons_by_rank = {e.rank: e.reasons for e in batch.explanations if e.reasons}
        if not reasons_by_rank:
            raise ValueError("LLM returned no explanations")
    except Exception as e:
        logger.warning("Failed to generate explanations: %s - keeping basic reasons", e)
        return {}

    enriched_recs = []
    for rank, song in enumerate(recommendations, start=1):
        new_song = dict(song)
        if rank in reasons_by_rank:
            # The LLM doesn't know the likes, so keep that reason of the engine. Up to 3 in total
            facts = [
                r for r in new_song.get("reasons") or [] if r.startswith("Similar to songs you liked")
            ]
            new_song["reasons"] = (facts + reasons_by_rank[rank])[:3]
        enriched_recs.append(new_song)

    return {"final_recommendations": enriched_recs}


def node_generate_response(
    state: ConversationState, llm_client: Any, prompts: Any
) -> dict:
    """Generate the natural language response using the LLM."""
    intent = state.get("intent", "recommendation")
    recommendations = state.get("final_recommendations", [])
    prefs = _active_preferences(state)
    feedback = state.get("feedback") or {}
    shown = zip(state.get("previous_song_ids", []), state.get("previous_recommendations", []), strict=False)
    saved_feedback = [f"{feedback[song_id]} for {name}" for song_id, name in shown if song_id in feedback]

    # Build a summary of recommended songs for the LLM
    song_dicts = [
        {"title": r["title"], "artist": r["artist"], "genre": r.get("genre")}
        for r in recommendations
    ]

    if intent in ("recommendation", "refinement"):
        # Update tracked recommended IDs
        new_ids = [r["id"] for r in recommendations if r.get("id")]
        updated_ids = list(set(state.get("recommended_song_ids", [])) | set(new_ids))
    else:
        updated_ids = state.get("recommended_song_ids", [])

    if recommendations and state.get("error"):
        # These songs were not matched to the request, so don't claim they were
        if state["error"] == RATE_LIMIT_ERROR:
            response_text = f"{RATE_LIMIT_MESSAGE} Until then, these songs may not fit your request."
        else:
            response_text = (
                "Sorry, I had trouble working out exactly what you wanted, "
                "so these songs may not fit. Please try asking again!"
            )
        return {"response_text": response_text, "recommended_song_ids": updated_ids}

    try:
        messages = prompts.build_response_generation_prompt(
            user_message=state["current_message"],
            intent=intent,
            recommendations=song_dicts if recommendations else None,
            preferences=prefs,
            conversation_history=state.get("messages", []),
            exact_match=all(r.get("exact_match", True) for r in recommendations),
            saved_feedback=saved_feedback,
        )
        response_text = llm_client.chat(messages)
    except Exception as e:
        logger.error("Response generation failed: %s", e)
        if recommendations:
            response_text = (
                f"I found {len(recommendations)} songs that match your preferences! "
                f"Here are my recommendations based on what you're looking for."
            )
        elif feedback:
            response_text = "Got it, I've saved that and will use it for your next songs in this chat."
        elif _is_rate_limit(e):
            response_text = RATE_LIMIT_MESSAGE
        else:
            response_text = (
                "I'm here to help you discover music! "
                "Tell me what kind of songs you're in the mood for."
            )

    return {
        "response_text": response_text,
        "recommended_song_ids": updated_ids,
    }


# =============================================================================
# Routing
# =============================================================================


def route_by_intent(state: ConversationState) -> str:
    """Conditional edge — route based on classified intent."""
    intent = state.get("intent", "recommendation")
    if intent in ("recommendation", "refinement"):
        return "extract_preferences"
    elif intent in ("chitchat", "help", "feedback"):
        return "generate_response"
    else:
        return "extract_preferences"


# =============================================================================
# Graph Builder
# =============================================================================


def build_conversation_graph(llm_client: Any, engine: Any, prompts_module: Any) -> Any:
    """
    Build and compile the LangGraph conversation workflow.

    Returns a compiled graph that can be invoked with a ConversationState.
    """
    import functools

    # Bind dependencies to node functions
    classify = functools.partial(node_classify_intent, llm_client=llm_client, prompts=prompts_module)
    extract = functools.partial(node_extract_preferences, llm_client=llm_client, prompts=prompts_module)
    retrieve = functools.partial(node_retrieve_candidates, engine=engine)
    explain = functools.partial(node_generate_explanations, llm_client=llm_client, prompts=prompts_module)
    respond = functools.partial(node_generate_response, llm_client=llm_client, prompts=prompts_module)

    # Build graph
    builder = StateGraph(ConversationState)

    # Add nodes
    builder.add_node("classify_intent", classify)
    builder.add_node("extract_preferences", extract)
    builder.add_node("retrieve_candidates", retrieve)
    builder.add_node("rank_results", node_rank_results)
    builder.add_node("generate_explanations", explain)
    builder.add_node("generate_response", respond)

    # Edges
    builder.add_edge(START, "classify_intent")
    builder.add_conditional_edges("classify_intent", route_by_intent)
    builder.add_edge("extract_preferences", "retrieve_candidates")
    builder.add_edge("retrieve_candidates", "rank_results")
    builder.add_edge("rank_results", "generate_explanations")
    builder.add_edge("rank_results", "generate_response")
    builder.add_edge("generate_explanations", END)
    builder.add_edge("generate_response", END)

    return builder.compile()

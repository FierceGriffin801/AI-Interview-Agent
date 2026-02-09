import os
import aiohttp
import logging
import json
import uuid
from livekit import api

logger = logging.getLogger("uvicorn") # Use uvicorn logger for visibility

# Switch to LiveAvatar.com credentials
LIVEAVATAR_API_KEY = os.getenv("LIVEAVATAR_API_KEY") 
# Fallback to HEYGEN_API_KEY if LIVEAVATAR_API_KEY not set (migration support)
if not LIVEAVATAR_API_KEY:
    LIVEAVATAR_API_KEY = os.getenv("HEYGEN_API_KEY")

LIVEAVATAR_API_URL = "https://api.liveavatar.com/v1"

LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")
LIVEKIT_URL = os.getenv("LIVEKIT_URL")

async def create_token(avatar_id: str, lk_token: str, lk_url: str, room_name: str):
    """
    Generates a session token from LiveAvatar API using X-API-KEY.
    """
    logger.info(f"Creating LiveAvatar token for {avatar_id}...") # DEBUG: Entry log
    url = f"{LIVEAVATAR_API_URL}/sessions/token"
    headers = {
        "X-Api-Key": LIVEAVATAR_API_KEY,
        "Content-Type": "application/json"
    }
    
    try:
        async with aiohttp.ClientSession() as session:
            # API requires 'mode' discriminator to be UPPERCASE and 'avatar_id'
            # Schema from Error Log: livekit_url, livekit_room, livekit_client_token
            payload = {
                "mode": "CUSTOM",
                "avatar_id": avatar_id,
                "livekit_config": {
                    "livekit_url": lk_url,
                    "livekit_room": room_name,
                    "livekit_client_token": lk_token
                }
            }
            async with session.post(url, headers=headers, json=payload) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    # Structure: { "data": { "session_token": "..." } }
                    token = data.get("data", {}).get("session_token")
                    return token
                else:
                    logger.error(f"LiveAvatar Token Error ({resp.status}): {await resp.text()}")
                    return None
    except Exception as e:
        logger.error(f"Failed to create LiveAvatar token: {e}")
        return None

async def create_session(room_name: str, avatar_id: str, voice_id: str = "alloy"):
    """
    Creates a new LiveAvatar session connected to our LiveKit room.
    """
    if not LIVEAVATAR_API_KEY:
        logger.warning("LIVEAVATAR_API_KEY not set. Returning mock session.")
        return "mock_session_id"
    
    if not all([LIVEKIT_API_KEY, LIVEKIT_API_SECRET, LIVEKIT_URL]):
        logger.error("LiveKit credentials missing. Cannot create LiveAvatar session.")
        return None

    # 1. Generate LiveKit Token for the Avatar (MOVED UP)
    avatar_identity = f"avatar_{uuid.uuid4().hex[:8]}"
    
    lk_token = api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET) \
        .with_identity(avatar_identity) \
        .with_name("Interviewer Avatar") \
        .with_grants(api.VideoGrants(
            room_join=True,
            room=room_name,
            can_publish=True,
            can_subscribe=True
        )).to_jwt()

    # 2. Get Session Token (Authentication Step 1 - Now with Config)
    session_token = await create_token(avatar_id, lk_token, LIVEKIT_URL, room_name)
    if not session_token:
        logger.error("Failed to authenticate with LiveAvatar (Could not get session token).")
        return None

    # 3. Call LiveAvatar API to start session
    url = f"{LIVEAVATAR_API_URL}/sessions/start"
    
    # Payload for "Bring Your Own LiveKit" pattern
    # We pass it here too just in case, but token creation is the primary binding spot for Custom Mode usually
    payload = {
        "avatar_id": avatar_id,
        "voice_id": voice_id,
        "quality": "medium",
        "livekit_config": { 
            "provider": "livekit",
            "token": lk_token,
            "url": LIVEKIT_URL
        },
        "disable_idle_timeout": True
    }
    
    # AUTHENTICATE WITH BEARER TOKEN (Step 2)
    headers = {
        "Authorization": f"Bearer {session_token}",
        "Content-Type": "application/json"
    }

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, headers=headers) as resp:
                if resp.status in [200, 201]: # API returns 201 Created
                    data = await resp.json()
                    # Return FULL data object (includes session_id, ws_url, etc.)
                    session_data = data.get("data", {})
                    # If data is directly at root (some API versions)
                    if not session_data and "session_id" in data:
                        session_data = data
                        
                    if session_data.get("session_id"):
                        logger.info(f"LiveAvatar session started: {session_data.get('session_id')}")
                        return session_data
                    else:
                        logger.error(f"LiveAvatar Response missing session_id: {data}")
                        return None
                else:
                    logger.error(f"LiveAvatar API Error ({resp.status}): {await resp.text()}")
                    return None
            
    except Exception as e:
        logger.error(f"Failed to create LiveAvatar session: {e}")
        return None

async def send_text(session_id: str, text: str):
    """
    Sends text to the LiveAvatar to speak.
    """
    if not LIVEAVATAR_API_KEY or session_id.startswith("mock_"):
        logger.info(f"[Mock LiveAvatar] Speaking: {text}")
        return

    # Endpoint: Try HeyGen V1 API which is standard for tasks
    url = "https://api.heygen.com/v1/streaming.task"
    
    headers = {
        "X-Api-Key": LIVEAVATAR_API_KEY,
        "Content-Type": "application/json"
    }
    payload = {
        "session_id": session_id,
        "text": text,
        "task_type": "repeat"
    }

    try:
        async with aiohttp.ClientSession() as session:
             async with session.post(url, json=payload, headers=headers) as resp:
                 if resp.status != 200:
                      logger.error(f"LiveAvatar Speak Error({resp.status}): {await resp.text()}")
                 else:
                      logger.info(f"Sent text to LiveAvatar: {text[:30]}...")
    except Exception as e:
        logger.error(f"Failed to send text to LiveAvatar: {e}")

async def stop_session(session_id: str):
    """
    Stops a LiveAvatar session.
    """
    if not LIVEAVATAR_API_KEY or session_id.startswith("mock_"):
        logger.info(f"[Mock LiveAvatar] Stopping session: {session_id}")
        return

    # Endpoint: Use consistent LIVEAVATAR API
    url = f"{LIVEAVATAR_API_URL}/sessions/stop"
    headers = {
        "X-Api-Key": LIVEAVATAR_API_KEY,
        "Content-Type": "application/json"
    }
    payload = {
        "session_id": session_id
    }

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, headers=headers) as resp:
                if resp.status not in [200, 204]:
                     logger.error(f"LiveAvatar Stop Error: {await resp.text()}")
            logger.info(f"Stopped LiveAvatar session {session_id}")
    except Exception as e:
        logger.error(f"Failed to stop LiveAvatar session: {e}")

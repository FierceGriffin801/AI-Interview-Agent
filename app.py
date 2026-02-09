import os
import logging
import json
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from livekit import api
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Allow all for dev, or specific ["http://localhost:5173"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
logger = logging.getLogger("uvicorn")

# LiveKit Credentials
LIVEKIT_URL = os.getenv("LIVEKIT_URL")
LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")

if not all([LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET]):
    logger.warning("LiveKit credentials not found in environment variables. Functionality will be limited.")

class DispatchRequest(BaseModel):
    university: str
    country: str
    room_name: str
    participant_identity: str

def check_workflow_exists(university: str, country: str) -> str:
    workflow_id = f"{university}_{country}"
    # Assuming workflows are in the 'workflows' directory relative to this file
    workflow_path = os.path.join(os.path.dirname(__file__), "workflows", workflow_id)
    if os.path.isdir(workflow_path) and os.path.exists(os.path.join(workflow_path, "config.json")):
        return workflow_id
    return None

@app.post("/dispatch")
async def dispatch_agent(request: DispatchRequest):
    workflow_id = check_workflow_exists(request.university, request.country)
    if not workflow_id:
        raise HTTPException(status_code=404, detail=f"Workflow not found for {request.university} - {request.country}")

    logger.info(f"Dispatching agent for {workflow_id} to room {request.room_name}")

    try:
        lk_api = api.LiveKitAPI(LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
        
        # Initialize HeyGen Session (if applicable)
        # We need to read the avatar_id from the workflow config first
        workflow_path = os.path.join(os.path.dirname(__file__), "workflows", workflow_id)
        config_path = os.path.join(workflow_path, "config.json")
        heygen_session_id = None
        
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                config = json.load(f)
                avatar_id = config.get("avatar_id")
                voice_id = config.get("voice_id", "alloy")
                if avatar_id and avatar_id != "default_avatar_id_replace_me":
                    try:
                        # Handle import paths for both module and script execution
                        try:
                            # When running as module (python -m backend.app)
                            from .heygen import create_session
                        except ImportError:
                            try:
                                # When running as script from root (python backend/app.py) but failing relative
                                from backend.heygen import create_session
                            except ImportError:
                                # When running INSIDE backend dir or as script where backend is not package
                                import sys
                                sys.path.append(os.path.dirname(__file__))
                                from heygen import create_session
                            
                        logger.info(f"Initializing Avatar session for {avatar_id}...")
                        session_data = await create_session(request.room_name, avatar_id, voice_id)
                        
                        if isinstance(session_data, dict):
                             heygen_session_id = session_data.get("session_id")
                             heygen_ws_url = session_data.get("ws_url")
                        else:
                             # Fallback if it returned just a string (mocks)
                             heygen_session_id = session_data
                             heygen_ws_url = None
                             
                    except Exception as e:
                        logger.error(f"Failed to initialize Avatar session: {e}")
                        # Don't block the agent dispatch!
                        heygen_session_id = None
        
        rooms = await lk_api.room.list_rooms(api.ListRoomsRequest(names=[request.room_name]))
        if not rooms.rooms:
             raise HTTPException(status_code=404, detail="Room not found. Observer must join first.")
        
        # Update metadata including HeyGen session ID
        metadata_dict = {"workflow_id": workflow_id, "explicit_dispatch": True}
        if heygen_session_id:
            metadata_dict["heygen_session_id"] = heygen_session_id
            if heygen_ws_url:
                 metadata_dict["heygen_ws_url"] = heygen_ws_url
            
        # Add student info for the agent to know who to talk to
        metadata_dict["student_identity"] = request.participant_identity
        metadata_dict["student_name"] = request.participant_identity # Use identity as name for now
            
        new_metadata = json.dumps(metadata_dict)
        await lk_api.room.update_room_metadata(api.UpdateRoomMetadataRequest(
            room=request.room_name,
            metadata=new_metadata
        ))
        
        # Explicitly dispatch the agent
        # We need to import the request type. 
        # Since we might not have it imported at top level, check existing imports.
        # livekit.api imports everything usually.
        from livekit.protocol.agent_dispatch import CreateAgentDispatchRequest
        
        await lk_api.agent_dispatch.create_dispatch(CreateAgentDispatchRequest(
            room=request.room_name,
            agent_name="interview-agent",
            metadata=new_metadata # Optional, but good to pass to agent
        ))
        
        await lk_api.aclose()
        return {"status": "success", "workflow_id": workflow_id, "message": "Agent dispatched successfully"}

    except Exception as e:
        logger.error(f"Error dispatching agent: {e}")
        # maintain cleanup if possible, though 'aclose' might not run if error before
        # In production use context manager or proper dependency injection
        raise HTTPException(status_code=500, detail=str(e))

class RemoveRequest(BaseModel):
    room_name: str

@app.post("/remove_agent")
async def remove_agent(request: RemoveRequest):
    logger.info(f"Removing agent from room {request.room_name}")
    try:
        lk_api = api.LiveKitAPI(LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
        
        # 0. Delete explicit agent dispatches
        try:
            dispatches = await lk_api.agent_dispatch.list_dispatch(request.room_name)
            for d in dispatches:
                logger.info(f"Deleting dispatch {d.id} for agent {d.agent_name}")
                await lk_api.agent_dispatch.delete_dispatch(d.id, request.room_name)
        except Exception as dispatch_error:
            logger.warning(f"Error deleting dispatches: {dispatch_error}")

        # 1. Get current metadata to find HeyGen session
        rooms = await lk_api.room.list_rooms(api.ListRoomsRequest(names=[request.room_name]))
        if not rooms.rooms:
             # Room already gone, just return success
             await lk_api.aclose()
             return {"status": "success", "message": "Room already closed"}
        
        room = rooms.rooms[0]
        heygen_session_id = None
        if room.metadata:
            try:
                meta = json.loads(room.metadata)
                heygen_session_id = meta.get("heygen_session_id")
            except:
                pass
        
        # 2. Stop HeyGen Session
        if heygen_session_id:
            try:
                # Handle import paths for both module and script execution
                try:
                    from .heygen import stop_session
                except ImportError:
                    try:
                        from backend.heygen import stop_session
                    except ImportError:
                        import sys
                        sys.path.append(os.path.dirname(__file__))
                        from heygen import stop_session
                
                await stop_session(heygen_session_id)
            except Exception as stop_error:
                logger.error(f"Failed to stop Avatar session: {stop_error}")
            
        # 3. Clear Metadata
        await lk_api.room.update_room_metadata(api.UpdateRoomMetadataRequest(
            room=request.room_name,
            metadata="{}" 
        ))

        await lk_api.aclose()
        return {"status": "success", "message": "Agent and Avatar removed"}

    except Exception as e:
        logger.error(f"Error removing agent: {e}")
        raise HTTPException(status_code=500, detail=str(e))

class TokenRequest(BaseModel):
    roomName: str
    participantName: str

@app.post("/token")
async def create_token(request: TokenRequest):
    token = api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET) \
        .with_identity(request.participantName) \
        .with_name(request.participantName) \
        .with_grants(api.VideoGrants(
            room_join=True,
            room=request.roomName,
        ))
    return {"token": token.to_jwt(), "url": LIVEKIT_URL}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)

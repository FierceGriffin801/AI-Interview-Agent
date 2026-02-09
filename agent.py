import logging
import json
import os
import asyncio
from typing import Dict, List, Optional
from dotenv import load_dotenv

from livekit.agents import (
    AutoSubscribe,
    JobContext,
    JobRequest,
    WorkerOptions,
    cli,
    llm,
)
from livekit.agents.voice import Agent, AgentSession
from livekit.plugins import openai, deepgram, silero

# Try to import heygen service for avatar support
try:
    from backend.heygen import send_text
except ImportError:
    try:
        from ..backend.heygen import send_text
    except ImportError:
        # Fallback if running as script
        import sys
        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from backend.heygen import send_text

load_dotenv()

logger = logging.getLogger("interview-agent")
logger.setLevel(logging.INFO)

# Suppress noisy library logs (force them to WARNING)
logging.getLogger("livekit").setLevel(logging.WARNING)
logging.getLogger("livekit.plugins.silero").setLevel(logging.ERROR) # Silero is noisy
logging.getLogger("openai").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

# Helper to broadcast transcripts to frontend
async def broadcast_transcript(room, role: str, text: str):
    """Send transcript data to all participants via data message."""
    try:
        data = json.dumps({"type": "TRANSCRIPTION", "role": role, "text": text})
        await room.local_participant.publish_data(data.encode('utf-8'), reliable=True)
        # logger.debug(f"Broadcast [{role}]: {text[:50]}...")
    except Exception as e:
        logger.error(f"Failed to broadcast transcript: {e}")

class InterviewNode:
    def __init__(self, node_id: str, config: Dict, relative_path: str):
        self.node_id = node_id
        self.script_file = config.get("script_file")
        self.validation = config.get("validation", {})
        self.branching = config.get("branching")  # New: Load branching config
        self.next_node_id = config.get("next_node")
        self.script_content = ""
        
        if self.script_file:
            script_path = os.path.join(relative_path, self.script_file)
            try:
                with open(script_path, "r", encoding="utf-8") as f:
                    self.script_content = f.read().strip()
            except Exception as e:
                logger.error(f"Failed to load script {script_path}: {e}")
                self.script_content = "Error loading script."

class InterviewManager:
    def __init__(self, config_path: str):
        self.nodes: Dict[str, InterviewNode] = {}
        self.current_node_id = "welcome"
        self.config_dir = os.path.dirname(config_path)
        
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                for key, value in data.items():
                    self.nodes[key] = InterviewNode(key, value, self.config_dir)
        except Exception as e:
            logger.error(f"CRITICAL: Failed to load interview config: {e}")

    def get_current_node(self) -> Optional[InterviewNode]:
        return self.nodes.get(self.current_node_id)

    def move_next(self):
        current = self.get_current_node()
        if current and current.next_node_id:
            self.current_node_id = current.next_node_id
            return True
        return False

    def transition_to(self, target_node_id: str):
        """Force transition to a specific node (for branching)."""
        if target_node_id in self.nodes:
            logger.info(f"Branching: {self.current_node_id} -> {target_node_id}")
            self.current_node_id = target_node_id
            return True
        logger.error(f"Cannot branch to unknown node: {target_node_id}")
        return False

async def validate_answer(llm_plugin, user_transcript: str, criteria: List[str], branching_config: Optional[Dict] = None) -> Dict:
    if not criteria:
        return {"valid": True} 

    prompt = f"""You are a LENIENT Interview Validator for a university admissions interview.

CRITERIA TO CHECK:
{json.dumps(criteria)}

STUDENT'S ACCUMULATED ANSWER:
"{user_transcript}"

IMPORTANT RULES:
1. Be SEMANTIC, not literal. "My name is Aditya" satisfies "Full Name" even without a surname.
2. Accept informal/spoken date formats like "twenty sixth January" as valid dates.
3. Accept partial info - "Calcutta" satisfies "Current Location" even without country.
4. Single-word answers like "single" satisfy "Family Status".
5. Course abbreviations like "CSE" or "BTEC" are acceptable.
6. If the student mentioned a topic even briefly, COUNT IT AS SATISFIED.

BRANCHING:
{f"Branching logic is active. {branching_config['prompt']}" if branching_config else ""}

OUTPUT JSON ONLY:
{{"valid": true/false, "missing_info": "None or ONLY truly missing items", "follow_up_prompt": "If invalid, ask ONLY for the missing items. If valid, empty string."{', "classification": "CATEGORY_NAME"' if branching_config else ""}}}
"""
    
    try:
        # Create a fresh ChatContext and use OpenAI directly for validation
        import openai as openai_client
        
        client = openai_client.AsyncOpenAI()
        response = await client.chat.completions.create(
            model="gpt-4.1",
            messages=[{"role": "system", "content": prompt}],
            temperature=0,
            max_tokens=200
        )
        
        full_response = response.choices[0].message.content.strip()
        # logger.info(f"LLM Validation Response: {full_response[:100]}...")
        
        # Clean markdown
        full_response = full_response.replace("```json", "").replace("```", "").strip()
        data = json.loads(full_response)
        return data
    except Exception as e:
        logger.error(f"Validation Error: {e}")
        # On error, DON'T auto-advance - ask for clarification
        return {"valid": False, "follow_up_prompt": "Could you please repeat or clarify your answer?"}


class FSMInterviewAgent(Agent):
    def __init__(self, manager: InterviewManager, room=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.manager = manager
        self.llm_plugin_instance = kwargs.get("llm")
        self._active_session = None
        self._room = room
        self._accumulated_answers = {}
        self._broadcast_counts = {}  # node_id -> number of fragments already broadcast
        self._debounce_task = None
        self._debounce_seconds = 3.0
        self._followup_attempts = {}  # node_id -> count of follow-up attempts
        self._max_followups = 2  # Max 2 follow-up questions per node
        self.heygen_session_id = None # Set by entrypoint if avatar is active
        self.heygen_ws_url = None
        self._ws = None # Persistent WebSocket connection
        self._ws_task = None # Listener task
        self._ws = None # Persistent WebSocket connection
        self._ws_task = None # Listener task
        self._last_spoken_text = "" # For echo detection
        self._is_speaking = False # Still useful for state tracking, but not strict blocking

    async def connect_avatar_ws(self, force=False):
        """Establish persistent WebSocket connection to Avatar."""
        if not force and (self._ws or not self.heygen_ws_url):
            return

        # Close existing if forcing reconnect
        if force and self._ws:
            try:
                await self._ws.close()
            except: pass
            self._ws = None

        try:
            import websockets
            # logger.info(f"Connecting to Avatar WS: {self.heygen_ws_url}")
            # Add ping_interval and ping_timeout to keep connection alive
            self._ws = await websockets.connect(self.heygen_ws_url, ping_interval=20, ping_timeout=20)
            self._ws_task = asyncio.create_task(self._ws_listener())
            # logger.info("Avatar WS Connected!")
        except Exception as e:
            logger.error(f"Failed to connect to Avatar WS: {e}")
            self._ws = None

    async def _ws_listener(self):
        """Listen for messages from Avatar (debugging & events)."""
        try:
            async for msg in self._ws:
                # logger.info(f"Avatar WS Message: {msg}")
                pass
        except Exception as e:
            logger.warning(f"Avatar WS Listener ended: {e}")
            # Try to reconnect? For now just setting to None will trigger reconnect on next speak
        finally:
            self._ws = None

    def set_session(self, session):
        self._active_session = session
    
    def set_room(self, room):
        self._room = room
    
    async def on_enter_turn(self, turn_ctx):
        """Override to PREVENT default LLM response generation.
        We control speech via on_user_turn_completed only."""
        # Do nothing - we don't want the LLM to auto-respond
        pass
    
    def _get_cumulative_answer(self, node_id: str) -> str:
        """Get all accumulated utterances for this node as a single string."""
        answers = self._accumulated_answers.get(node_id, [])
        return " ".join(answers)
    
    def _clear_accumulated_answer(self, node_id: str):
        """Clear accumulated answers for a node when moving on."""
        if node_id in self._accumulated_answers:
            del self._accumulated_answers[node_id]

    async def _speak_and_broadcast(self, text: str):
        """Speak text and broadcast to frontend."""
        # logger.info(f"Speaking and broadcasting: {text[:50]}...")
        
        # Broadcast FIRST (instant) so transcript appears immediately
        if self._room:
            # logger.info(f"Broadcasting to room...")
            try:
                await broadcast_transcript(self._room, "INTERVIEWER", text)
                # logger.info(f"Broadcast complete")
            except Exception as e:
                logger.error(f"Broadcast failed: {e}")
        else:
            logger.warning("No room to broadcast!")
        
        # Then speak (may take a while for TTS) - protect from cancellation
        if self._active_session:
            try:
                self._is_speaking = True # Set flag BEFORE speaking
                self._last_spoken_text = text # Store for echo checking
                # logger.info(f"Starting TTS...")
                
                # AVATAR LOGIC
                if self.heygen_session_id and self.heygen_ws_url:
                     # logger.info(f"Using Avatar Session (WS): {self.heygen_session_id}")
                     await self.send_avatar_command(text)
                     # Standard wait for Avatar (plus text matching for robust echo handling)
                     await asyncio.sleep(len(text) * 0.05 + 1.0)
                elif self.heygen_session_id:
                     # Fallback to old REST method if no WS URL (shouldn't happen with new backend)
                     # logger.info(f"Using Avatar Session (REST): {self.heygen_session_id}")
                     await asyncio.shield(send_text(self.heygen_session_id, text))
                     await asyncio.sleep(len(text) * 0.05 + 1.0)
                else:
                    # STANDARD TTS
                    await asyncio.shield(self._active_session.say(text))
                    # Estimate speech duration to keep _is_speaking active
                    # Avg speaking rate: ~15 chars/sec
                    await asyncio.sleep(len(text) / 15.0 + 1.0) 
                
                # logger.info(f"TTS complete")
                
                # Wait a tiny bit for echo to clear
                await asyncio.sleep(0.5) 
                
            except asyncio.CancelledError:
                logger.warning("TTS was cancelled (but shielded)")
            except Exception as e:
                logger.error(f"TTS failed: {e}")
            finally:
                self._is_speaking = False # Reset flag AFTER speaking
        else:
            logger.warning("No active session to speak!")

    async def send_avatar_command(self, text: str):
        """Send speech audio via persistent WebSocket (BYO Audio)."""
        try:
            if not self._ws:
                await self.connect_avatar_ws()
            
            if not self._ws:
                logger.error("Cannot send command - WS not connected")
                return

            if not self.tts_plugin_instance:
                logger.error("No TTS plugin available for Avatar Audio")
                return

            import uuid
            import base64
            
            # logger.info(f"Synthesizing Audio for Avatar via OpenAI TTS: {text[:20]}...")
            
            # Stream TTS audio and send chunks
            async for chunk in self.tts_plugin_instance.synthesize(text):
                # chunk is SynthesizedAudio
                # chunk.frame is rtc.AudioFrame
                # chunk.frame.data is bytes (PCM 16bit etc)
                
                if not chunk.frame or not chunk.frame.data:
                    continue
                    
                # Convert to base64
                b64_audio = base64.b64encode(chunk.frame.data).decode('utf-8')
                
                req_id = str(uuid.uuid4())
                
                # Payload for Audio Chunk
                # Based on Search Result: "agent.speak" expects "audio" (base64)
                payload = {
                    "type": "agent.speak", 
                    "event_id": req_id,
                    "audio": b64_audio
                }
                
                await self._ws.send(json.dumps(payload))
                # logger.debug(f"Sent Audio Chunk ({len(b64_audio)} bytes)")

            # logger.info("Finished streaming audio to Avatar")
                
        except Exception as e:
            logger.error(f"WebSocket Command Failed: {e}")
            # RETRY LOGIC: specific for "ConnectionClosed" or silent drops
            logger.warning("Attempting Reconnect and Retry for Avatar...")
            self._ws = None
            try:
                await self.connect_avatar_ws(force=True)
                if self._ws:
                     # Re-send payload (re-synthesize if needed, but for now just retry command if possible)
                     # Since we stream chunks, we can't easily "retry" the whole stream unless we restart synthesis.
                     # But for now, let's just ensure connection is back for NEXT time.
                     # Ideally we should retry the specific text.
                     pass 
            except Exception as re:
                 logger.error(f"Reconnect failed: {re}")
    
    def _prepare_for_next_question(self):
        """Clear all state when transitioning to a new question."""
        # NOTE: Don't cancel debounce here - we might be running inside it!
        # Debounce is only cancelled from on_user_turn_completed when new speech arrives
        # Clear ALL accumulated answers (for all nodes)
        self._accumulated_answers.clear()
        self._broadcast_counts.clear()
        logger.debug("Cleared state for next question")

    async def on_user_turn_completed(self, turn_ctx, new_message):
        user_text = new_message.content
        if not user_text:
            return 
            
        # ECHO DETECTION (Combined Time + Text Check)
        # Normalize: Lowercase, remove punctuation
        import re
        def normalize(t): return re.sub(r'[^\w\s]', '', t.lower())
        
        u_norm = normalize(str(user_text))
        s_norm = normalize(self._last_spoken_text)
        
        # KEY FIX: If we are currently speaking AND the incoming text matches what we said
        # -> It's definitely an echo, regardless of length.
        # This catches short chunks like "Hello." or "My name is Sam." that slip through the length check.
        
        if self._is_speaking and len(u_norm) > 3 and u_norm in s_norm:
            logger.warning(f"Echo Detected (Speaking + Text Match): '{user_text[:50]}...' -> IGNORING")
            return
        
        # Also catch long echoes that arrive slightly AFTER speaking ends (network delay)
        if len(u_norm) > 40 and u_norm in s_norm:
            logger.warning(f"Echo Detected (Text Match): '{user_text[:50]}...' -> IGNORING")
            return 
        
        # Convert to string if it's a list
        if isinstance(user_text, list):
            user_text = " ".join(str(x) for x in user_text)
        else:
            user_text = str(user_text)
        
        # Skip very short fragments that are likely noise
        if len(user_text.strip()) < 3:
            # logger.debug(f"Skipping short fragment: {user_text}")
            return
        
        # logger.info(f"User Speech Fragment: {user_text}")
        
        # DON'T broadcast immediately - wait for debounce to get complete answer
        
        node = self.manager.get_current_node()
        if not node:
            await self._speak_and_broadcast("The interview is complete. Thank you.")
            return

        # Accumulate this utterance for the current node
        if node.node_id not in self._accumulated_answers:
            self._accumulated_answers[node.node_id] = []
        self._accumulated_answers[node.node_id].append(user_text)
        
        # Cancel any existing debounce timer
        if self._debounce_task and not self._debounce_task.done():
            self._debounce_task.cancel()
        
        # Start new debounce timer - validate after 3 seconds of silence
        self._debounce_task = asyncio.create_task(self._debounced_validate(node))
    
    async def _debounced_validate(self, node):
        """Wait for silence, then validate the accumulated answer."""
        try:
            await asyncio.sleep(self._debounce_seconds)
            
            # Get the CUMULATIVE answer for validation
            # Get ALL fragments
            fragments = self._accumulated_answers.get(node.node_id, [])
            cumulative_answer = " ".join(fragments).strip()
            
            if not cumulative_answer:
                logger.warning(f"No answer for node {node.node_id}")
                return
            
            logger.info(f"Debounced - Complete answer for {node.node_id}: {cumulative_answer[:100]}...")

            # BROADCAST ONLY NEW FRAGMENTS
            # Get count of already broadcast fragments
            broadcast_count = self._broadcast_counts.get(node.node_id, 0)
            
            # If we have new fragments
            if len(fragments) > broadcast_count:
                new_fragments = fragments[broadcast_count:]
                new_text = " ".join(new_fragments).strip()
                
                if new_text and self._room:
                    # logger.debug(f"Broadcasting NEW fragments only: {new_text}")
                    await broadcast_transcript(self._room, "STUDENT", new_text)
                
                # Update broadcast count
                self._broadcast_counts[node.node_id] = len(fragments)
            
            result = await validate_answer(self.llm_plugin_instance, cumulative_answer, node.validation.get("criteria", []), node.branching)
            
            # NOTE: We DO NOT clear accumulated answers here anymore.
            # This allows the answer to behave cumulatively across follow-up attempts if needed.
            # State is cleared only when moving to the NEXT question in _prepare_for_next_question.
            
            if result.get("valid"):
                logger.info("Answer Valid. Moving Next.")
                self._followup_attempts[node.node_id] = 0
                
                # BRANCHING LOGIC
                transition_success = False
                classification = result.get("classification")
                
                if node.branching and classification:
                     routes = node.branching.get("routes", {})
                     target_id = routes.get(classification)
                     
                     if target_id:
                         logger.info(f"Branching based on classification '{classification}' -> {target_id}")
                         transition_success = self.manager.transition_to(target_id)
                     else:
                         logger.warning(f"Unknown classification '{classification}'. Falling back to default next.")
                         transition_success = self.manager.move_next()
                else:
                    transition_success = self.manager.move_next()
                
                if transition_success:
                    next_node = self.manager.get_current_node()
                    if next_node:
                        self._prepare_for_next_question()  # Clear state before new question
                        await asyncio.sleep(0.5)  # Let audio buffers settle
                        await self._speak_and_broadcast(next_node.script_content)
                    else:
                        await self._speak_and_broadcast("Thank you, that concludes the interview.")
            else:
                # Check if we've already asked max follow-ups
                attempts = self._followup_attempts.get(node.node_id, 0)
                
                if attempts >= self._max_followups:
                    logger.info(f"Max follow-ups asked ({attempts}). Moving to next question.")
                    self._followup_attempts[node.node_id] = 0
                    
                    if self.manager.move_next():
                        next_node = self.manager.get_current_node()
                        if next_node:
                            self._prepare_for_next_question()  # Clear state before new question
                            await asyncio.sleep(0.5)  # Let audio buffers settle
                            await self._speak_and_broadcast("Let's move on. " + next_node.script_content)
                        else:
                            await self._speak_and_broadcast("Thank you, that concludes the interview.")
                else:
                    # Ask follow-up, THEN increment counter
                    logger.info(f"Answer Invalid. Asking follow-up {attempts + 1}/{self._max_followups}")
                    probe = result.get("follow_up_prompt", "Could you please elaborate?")
                    await self._speak_and_broadcast(probe)
                    self._followup_attempts[node.node_id] = attempts + 1
        except asyncio.CancelledError:
            # New speech arrived, cancel this validation
            logger.debug("Debounce cancelled - more speech incoming")
        except (ConnectionResetError, OSError) as e:
            # Connection closed - user disconnected
            logger.info(f"Session disconnected during validation: {e}")
        except Exception as e:
            # Catch-all for any other errors
            logger.error(f"Error in debounced_validate: {e}")




async def entrypoint(ctx: JobContext):
    logger.info(f"starting interview agent job {ctx.job.id}")
    await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)

    # Initialize Plugins
    llm_plugin = openai.LLM(model="gpt-4o")
    tts_plugin = openai.TTS(voice="nova") 
    stt_plugin = deepgram.STT(model="nova-2-general")
    # Configure VAD with shorter silence threshold for snappier response
    vad_plugin = silero.VAD.load(
        min_silence_duration=0.6,  # Very snappy response (0.6s silence ends turn)  # Reduced from 1.5s to 1.0s for snappier response
        min_speech_duration=0.1,   # Min 0.1s of speech to count as valid
        prefix_padding_duration=0.5       # Extra padding around speech
    )
    
    # Helper to get workflow ID from room metadata
    async def get_workflow_id_from_metadata():
        try:
            if ctx.room and ctx.room.metadata:
                meta = json.loads(ctx.room.metadata)
                return meta.get("workflow_id")
        except:
            pass
        return None
    
    # Check for workflow_id and wait if needed (Standby Mode from original)
    workflow_id = await get_workflow_id_from_metadata()
    
    if not workflow_id:
        logger.info("No workflow_id found. Entering Standby Mode. Waiting for dispatch...")
        
        # Poll for metadata for up to 60 seconds
        for i in range(60):
            wf = await get_workflow_id_from_metadata()
            if wf:
                workflow_id = wf
                logger.info(f"Dispatch received! Workflow: {workflow_id}")
                break
            await asyncio.sleep(1)
    
    if not workflow_id:
        logger.error("Timeout waiting for workflow_id. Disconnecting.")
        await ctx.room.disconnect()
        return
    
    logger.info(f"Starting agent for workflow: {workflow_id}")
    
    # Construct config path dynamically
    base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(base_path, "backend", "workflows", workflow_id, "interview_config.json")
    
    if not os.path.exists(config_path):
        logger.error(f"Config not found at {config_path}")
        await ctx.room.disconnect()
        return

    manager = InterviewManager(config_path)

    # Agent setup
    initial_ctx = llm.ChatContext()
    initial_ctx.add_message(
        role="system",
        content="You are a silent listener. Do NOT generate text unless explicitly asked."
    )

    agent = FSMInterviewAgent(
        manager=manager,
        room=ctx.room,
        vad=vad_plugin,
        stt=stt_plugin,
        # NO LLM HERE - prevents auto-response generation
        tts=tts_plugin,
        chat_ctx=initial_ctx,
        instructions="You are a silent listener. Do NOT generate any responses."
    )
    # Store LLM separately for validation (not for auto-responses)
    agent.llm_plugin_instance = llm_plugin
    # Store TTS for Avatar Audio Fallback
    agent.tts_plugin_instance = tts_plugin
    
    # Check if we have a HeyGen session from metadata (set by app.py)
    # The room metadata is already parsed into `workflow_id` above, but we need the full dict
    if ctx.room and ctx.room.metadata:
        try:
            meta = json.loads(ctx.room.metadata)
            heygen_id = meta.get("heygen_session_id")
            if heygen_id:
                logger.info(f"Activating Avatar Mode with Session: {heygen_id}")
                agent.heygen_session_id = heygen_id
            
            ws_url = meta.get("heygen_ws_url")
            if ws_url:
                # logger.info(f"Avatar WS URL found: {ws_url}")
                agent.heygen_ws_url = ws_url
        except Exception as e:
             logger.error(f"Failed to parse avatar session from metadata: {e}")
    
    # Start session and speak welcome
    session = AgentSession()
    
    # FIX: Wait for HUMAN participant (not avatar) to join before starting STT
    human_participant = None
    logger.info("Waiting for human participant to join...")
    for p in ctx.room.remote_participants.values():
        if not p.identity.startswith("avatar_") and not p.identity.startswith("interview-agent"):
            human_participant = p
            logger.info(f"Found existing human participant: {p.identity}")
            break
    
    if not human_participant:
        # Wait for participant to connect
        for _ in range(30):  # 30 second timeout
            await asyncio.sleep(1)
            for p in ctx.room.remote_participants.values():
                if not p.identity.startswith("avatar_") and not p.identity.startswith("interview-agent"):
                    human_participant = p
                    logger.info(f"Human participant joined: {p.identity}")
                    break
            if human_participant:
                break
    
    if not human_participant:
        logger.error("No human participant found. Exiting.")
        return
    
    try:
        # Start session with explicit participant identity (ONLY listen to human)
        from livekit.agents import RoomInputOptions
        await session.start(
            agent, 
            room=ctx.room,
            room_input_options=RoomInputOptions(participant_identity=human_participant.identity)
        )
        agent.set_session(session)
        agent.set_room(ctx.room)  # Ensure room is set
        
        node = manager.get_current_node()
        if node:
            logger.info(f"Speaking Welcome Node...")
            # Use the robust _speak_and_broadcast method (Shielded TTS + Instant Transcript)
            await agent._speak_and_broadcast(node.script_content)
            
        # Keep the job running
        await ctx.wait_for_participant()
        
    except (ConnectionResetError, asyncio.CancelledError, OSError) as e:
        logger.info(f"Job finished/disconnected: {e}")
    except Exception as e:
        logger.error(f"Job failed with error: {e}")
    finally:
        logger.info("Cleaning up job...")
        if agent._ws:
            await agent._ws.close()
        if agent._ws_task:
            agent._ws_task.cancel()
            try:
                await agent._ws_task
            except asyncio.CancelledError:
                pass


async def request_fnc(req: JobRequest):
    logger.info(f"Received job request: {req}")
    
    # Extract workflow_id from metadata if available
    workflow_id = None
    try:
        if req.room and req.room.metadata:
            meta = json.loads(req.room.metadata)
            workflow_id = meta.get("workflow_id")
            logger.info(f"Found workflow_id in metadata: {workflow_id}")
        else:
            logger.info("No metadata found in room (yet)")
    except Exception as e:
        logger.error(f"Error parsing metadata: {e}")
    
    # Original behavior: Reject if no workflow_id
    # But this causes race condition issues...
    # SOLUTION: Always accept, let entrypoint handle standby/timeout
    # The entrypoint will disconnect if no metadata arrives within 60 seconds
    
    await req.accept(name=workflow_id or "interview-agent", identity=workflow_id or "interview-agent")

if __name__ == "__main__":
    cli.run_app(WorkerOptions(
        entrypoint_fnc=entrypoint, 
        request_fnc=request_fnc, 
        agent_name="interview-agent"
    ))

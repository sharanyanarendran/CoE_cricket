"""Historical performance tracking and session comparison API routes."""

from __future__ import annotations

import logging
from typing import Any
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from backend.app.api.v1.analysis import require_api_key
from backend.app.core.config import Settings, get_settings
from backend.app.services.history_service import HistoryService

router = APIRouter(prefix="/history", tags=["History"])
logger = logging.getLogger(__name__)


class PlayerAssignmentRequest(BaseModel):
    player_id: str | None = Field(default=None, max_length=64, description="Player name or ID, or null to unassign")


class CoachNotesRequest(BaseModel):
    notes: str = Field(default="", max_length=2000, description="Coach notes and drills for this session")


class PlayerProfileRequest(BaseModel):
    player_id: str = Field(..., min_length=1, max_length=64, description="Player name or unique ID")
    handedness: str | None = Field(default="RIGHT", max_length=16)
    height_cm: float | None = Field(default=None, ge=80, le=250)
    weight_kg: float | None = Field(default=None, ge=20, le=250)
    role: str | None = Field(default="Batter", max_length=48)
    notes: str | None = Field(default=None, max_length=300)


def get_history_service(request: Request) -> HistoryService:
    service = getattr(request.app.state, "history_service", None)
    if service is None:
        settings: Settings = request.app.state.settings if hasattr(request.app.state, "settings") else get_settings()
        service = HistoryService(db_path=settings.history_db_path)
        request.app.state.history_service = service
    return service


@router.get("", dependencies=[Depends(require_api_key)])
async def list_sessions(
    player_id: str | None = Query(None, description="Filter by player ID or 'unassigned'"),
    shot_id: str | None = Query(None, description="Filter by shot type (e.g. cover_drive)"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    history_svc: HistoryService = Depends(get_history_service),
) -> dict[str, Any]:
    """Retrieve a paginated list of historically analyzed batting sessions."""
    return history_svc.get_sessions(player_id=player_id, shot_id=shot_id, limit=limit, offset=offset)


@router.get("/stats", dependencies=[Depends(require_api_key)])
async def get_history_stats(
    player_id: str | None = Query(None, description="Filter stats by player ID or 'unassigned'"),
    history_svc: HistoryService = Depends(get_history_service),
) -> dict[str, Any]:
    """Get aggregate metrics: total sessions, shot distribution, check counts, and pass rates."""
    return history_svc.get_stats(player_id=player_id)


@router.get("/trends", dependencies=[Depends(require_api_key)])
async def get_rule_trends(
    rule_id: str = Query(..., description="ID of technique rule (e.g. front_knee_flexion__STRIDE)"),
    player_id: str | None = Query(None, description="Filter by player ID for isolated individual trend"),
    limit: int = Query(30, ge=1, le=100),
    history_svc: HistoryService = Depends(get_history_service),
) -> dict[str, Any]:
    """Retrieve chronological values for a specific biomechanical measurement."""
    return history_svc.get_trends(rule_id=rule_id, player_id=player_id, limit=limit)


@router.get("/compare", dependencies=[Depends(require_api_key)])
async def compare_sessions(
    id_a: str = Query(..., description="First session ID"),
    id_b: str = Query(..., description="Second session ID"),
    history_svc: HistoryService = Depends(get_history_service),
) -> dict[str, Any]:
    """Perform side-by-side comparability check and measurement deltas across two sessions."""
    try:
        return history_svc.compare_sessions(id_a=id_a, id_b=id_b)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/reconcile", dependencies=[Depends(require_api_key)])
async def reconcile_history(
    settings: Settings = Depends(get_settings),
    history_svc: HistoryService = Depends(get_history_service),
) -> dict[str, Any]:
    """Scan stored results on disk and rebuild missing history entries idempotently."""
    return history_svc.reconcile_from_results(results_dir=settings.results_dir)


@router.get("/players", dependencies=[Depends(require_api_key)])
async def list_players(
    history_svc: HistoryService = Depends(get_history_service),
) -> list[str]:
    """Retrieve distinct active player IDs recorded across sessions and roster."""
    profiles = history_svc.list_player_profiles()
    return [p["player_id"] for p in profiles]


@router.get("/players/profiles", dependencies=[Depends(require_api_key)])
async def list_player_profiles(
    history_svc: HistoryService = Depends(get_history_service),
) -> list[dict[str, Any]]:
    """Retrieve all player roster profiles with live session counts, pass rates, and bio index."""
    return history_svc.list_player_profiles()


@router.post("/players", dependencies=[Depends(require_api_key)])
async def create_or_update_player(
    payload: PlayerProfileRequest,
    history_svc: HistoryService = Depends(get_history_service),
) -> dict[str, Any]:
    """Create or update a player profile in the SQLite roster."""
    try:
        return history_svc.upsert_player(
            player_id=payload.player_id,
            handedness=payload.handedness,
            height_cm=payload.height_cm,
            weight_kg=payload.weight_kg,
            role=payload.role,
            notes=payload.notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.get("/players/{player_id}/progress", dependencies=[Depends(require_api_key)])
async def get_player_progress(
    player_id: str,
    history_svc: HistoryService = Depends(get_history_service),
) -> dict[str, Any]:
    """Retrieve complete longitudinal history, trend points, and rule breakdown for one player."""
    return history_svc.get_player_progress(player_id)


@router.patch("/{session_id}/player", dependencies=[Depends(require_api_key)])
async def assign_session_player(
    session_id: str,
    payload: PlayerAssignmentRequest,
    history_svc: HistoryService = Depends(get_history_service),
) -> dict[str, Any]:
    """Assign, correct, or unassign a player for an existing historical session."""
    try:
        return history_svc.update_session_player(session_id, player_id=payload.player_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/{session_id}/notes", dependencies=[Depends(require_api_key)])
async def get_session_notes(
    session_id: str,
    history_svc: HistoryService = Depends(get_history_service),
) -> dict[str, Any]:
    """Retrieve persisted coach notes for a historical session."""
    return {"session_id": session_id, "coach_notes": history_svc.get_coach_notes(session_id)}


@router.patch("/{session_id}/notes", dependencies=[Depends(require_api_key)])
async def update_session_notes(
    session_id: str,
    payload: CoachNotesRequest,
    history_svc: HistoryService = Depends(get_history_service),
) -> dict[str, Any]:
    """Save or update coach notes for an analyzed session."""
    try:
        return history_svc.update_coach_notes(session_id, payload.notes)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/{session_id}", dependencies=[Depends(require_api_key)])
async def get_session(
    session_id: str,
    history_svc: HistoryService = Depends(get_history_service),
) -> dict[str, Any]:
    """Fetch complete detail for a specific historical session."""
    data = history_svc.get_session_detail(session_id)
    if not data:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found.")
    return data


@router.delete("/{session_id}", dependencies=[Depends(require_api_key)])
async def delete_session(
    session_id: str,
    delete_files: bool = Query(False, description="Permanently delete all analysis files from disk"),
    delete_video: bool = Query(False, description="Delete retained source video from disk"),
    history_svc: HistoryService = Depends(get_history_service),
) -> dict[str, Any]:
    """Explicitly delete a history record with safeguards against accidental data loss."""
    try:
        return history_svc.delete_session(session_id, delete_files=delete_files, delete_video=delete_video)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

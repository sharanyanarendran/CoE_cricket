"""
Shot manifest endpoint.
Exposes the dynamic shot taxonomy from configs/shot_manifest.json.
Allows clients to query available shots without hardcoded assumptions.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException

router = APIRouter()

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent


@router.get("/shots/manifest", tags=["Configuration"])
async def get_shot_manifest() -> dict:
    manifest_path = PROJECT_ROOT / "configs" / "shot_manifest.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=500, detail="Shot manifest configuration not found on server.")
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


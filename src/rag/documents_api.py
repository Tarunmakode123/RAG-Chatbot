"""Protected document-management API backed by private Supabase Storage."""

from __future__ import annotations

import hashlib
import hmac
import re
import time
import uuid
from typing import Any
from urllib.parse import quote

import httpx
from fastapi import APIRouter, Cookie, Depends, HTTPException, Response
from pydantic import BaseModel, Field

BUCKET = "rag-documents"
MAX_FILE_BYTES = 50 * 1024 * 1024
SESSION_COOKIE = "rag_documents_admin"
SESSION_TTL_SECONDS = 8 * 60 * 60
ALLOWED_TYPES = {
    "application/pdf",
    "application/msword",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.ms-excel",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "text/plain",
    "text/markdown",
    "text/csv",
}
FILENAME_RE = re.compile(r"^[^/\\\\\x00-\x1f]{1,255}$")


class AdminLogin(BaseModel):
    admin_key: str = Field(min_length=1, max_length=512)


class UploadIntent(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    mime_type: str = Field(min_length=1, max_length=128)
    size_bytes: int = Field(gt=0, le=MAX_FILE_BYTES)
    checksum_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


class CompleteUpload(BaseModel):
    original_filename: str = Field(min_length=1, max_length=255)
    storage_path: str = Field(min_length=1, max_length=512)
    mime_type: str = Field(min_length=1, max_length=128)
    size_bytes: int = Field(gt=0, le=MAX_FILE_BYTES)
    checksum_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


def _signature(expiry: str, secret: str) -> str:
    return hmac.new(secret.encode(), expiry.encode(), hashlib.sha256).hexdigest()


def _valid_session(cookie: str | None, secret: str) -> bool:
    if not cookie or "." not in cookie or not secret:
        return False
    expiry, signature = cookie.split(".", 1)
    if not expiry.isdigit() or int(expiry) < int(time.time()):
        return False
    return hmac.compare_digest(signature, _signature(expiry, secret))


def _storage_headers(settings: Any) -> dict[str, str]:
    key = settings.supabase_service_role_key.strip()
    if not settings.supabase_url.strip() or not key:
        raise HTTPException(status_code=503, detail="Document storage is not configured.")
    return {"apikey": key, "Authorization": f"Bearer {key}"}


def create_documents_router(settings: Any) -> APIRouter:
    router = APIRouter(prefix="/api/documents", tags=["documents"])

    def require_admin(cookie: str | None = Cookie(default=None, alias=SESSION_COOKIE)) -> None:
        secret = settings.documents_admin_key.strip()
        if not secret:
            raise HTTPException(status_code=503, detail="Document administration is not configured.")
        if not _valid_session(cookie, secret):
            raise HTTPException(status_code=401, detail="Admin session required.")

    @router.post("/session")
    def create_session(payload: AdminLogin, response: Response) -> dict[str, str]:
        configured_key = settings.documents_admin_key.strip()
        if not configured_key:
            raise HTTPException(status_code=503, detail="Document administration is not configured.")
        if not hmac.compare_digest(payload.admin_key, configured_key):
            raise HTTPException(status_code=401, detail="Invalid admin key.")
        expiry = str(int(time.time()) + SESSION_TTL_SECONDS)
        response.set_cookie(
            key=SESSION_COOKIE,
            value=f"{expiry}.{_signature(expiry, configured_key)}",
            max_age=SESSION_TTL_SECONDS,
            httponly=True,
            secure=settings.app_env == "prod",
            samesite="strict",
            path="/api/documents",
        )
        return {"status": "authenticated"}

    @router.delete("/session")
    def delete_session(response: Response) -> dict[str, str]:
        response.delete_cookie(
            SESSION_COOKIE, path="/api/documents", httponly=True,
            secure=settings.app_env == "prod", samesite="strict",
        )
        return {"status": "signed_out"}

    @router.get("")
    def list_documents(
        _: None = Depends(require_admin),
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        if not 1 <= limit <= 100 or offset < 0:
            raise HTTPException(status_code=422, detail="Invalid pagination.")
        headers = {**_storage_headers(settings), "Accept": "application/json"}
        try:
            with httpx.Client(timeout=10.0) as client:
                result = client.get(
                    f"{settings.supabase_url.rstrip('/')}/rest/v1/rag_documents",
                    params={
                        "select": "id,original_filename,mime_type,size_bytes,checksum_sha256,status,page_count,chunk_count,error_message,created_at,updated_at",
                        "order": "created_at.desc",
                        "limit": limit,
                        "offset": offset,
                    },
                    headers=headers,
                )
                result.raise_for_status()
                return {"documents": result.json(), "limit": limit, "offset": offset}
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail="Could not retrieve documents.") from exc

    @router.post("/upload-url")
    def create_upload_url(
        payload: UploadIntent,
        _: None = Depends(require_admin),
    ) -> dict[str, Any]:
        filename = payload.filename.strip()
        if not FILENAME_RE.fullmatch(filename):
            raise HTTPException(status_code=422, detail="Invalid filename.")
        if payload.mime_type not in ALLOWED_TYPES:
            raise HTTPException(status_code=415, detail="This document type is not supported.")
        headers = {**_storage_headers(settings), "Content-Type": "application/json"}
        object_path = f"{uuid.uuid4().hex}/{quote(filename, safe='')}"
        try:
            with httpx.Client(timeout=15.0) as client:
                result = client.post(
                    f"{settings.supabase_url.rstrip('/')}/storage/v1/object/upload/sign/{BUCKET}/{object_path}",
                    headers=headers,
                    json={"upsert": False},
                )
                result.raise_for_status()
                signed = result.json()
            signed_path = signed.get("url") or signed.get("signedURL") or signed.get("signedUrl")
            if not signed_path:
                raise HTTPException(status_code=502, detail="Storage did not return an upload URL.")
            upload_url = (
                signed_path if signed_path.startswith("http")
                else f"{settings.supabase_url.rstrip('/')}/storage/v1{signed_path if signed_path.startswith('/') else '/' + signed_path}"
            )
            token = signed.get("token")
            if token and "token=" not in upload_url:
                upload_url += ("&" if "?" in upload_url else "?") + f"token={quote(str(token), safe='')}"
            return {
                "upload_url": upload_url,
                "token": token,
                "storage_path": object_path,
                "expires_in": 7200,
                "required_headers": {"Content-Type": payload.mime_type, "x-upsert": "false"},
            }
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail="Could not create a secure upload URL.") from exc

    @router.post("")
    def register_document(
        payload: CompleteUpload,
        _: None = Depends(require_admin),
    ) -> dict[str, Any]:
        filename = payload.original_filename.strip()
        if not FILENAME_RE.fullmatch(filename) or payload.mime_type not in ALLOWED_TYPES:
            raise HTTPException(status_code=422, detail="Invalid document metadata.")
        # The object path must be server-generated by /upload-url, not a caller-chosen path.
        if not re.fullmatch(r"[a-f0-9]{32}/[^/]+", payload.storage_path):
            raise HTTPException(status_code=422, detail="Invalid storage path.")
        headers = {**_storage_headers(settings), "Content-Type": "application/json", "Prefer": "return=representation"}
        row = {
            "original_filename": filename,
            "storage_path": payload.storage_path,
            "mime_type": payload.mime_type,
            "size_bytes": payload.size_bytes,
            "checksum_sha256": payload.checksum_sha256,
            "status": "uploaded",
        }
        try:
            with httpx.Client(timeout=15.0) as client:
                info = client.get(
                    f"{settings.supabase_url.rstrip('/')}/storage/v1/object/info/{BUCKET}/{payload.storage_path}",
                    headers=_storage_headers(settings),
                )
                info.raise_for_status()
                info_body = info.json()
                stored_size = info_body.get("size") or (info_body.get("metadata") or {}).get("size")
                if stored_size is not None and int(stored_size) != payload.size_bytes:
                    raise HTTPException(status_code=422, detail="Uploaded file size does not match.")
                created = client.post(
                    f"{settings.supabase_url.rstrip('/')}/rest/v1/rag_documents",
                    headers=headers,
                    json=row,
                )
                if created.status_code == 409:
                    raise HTTPException(status_code=409, detail="This document already exists.")
                created.raise_for_status()
                rows = created.json()
                return {"document": rows[0] if rows else row}
        except HTTPException:
            raise
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail="Could not register the uploaded document.") from exc

    @router.delete("/{document_id}")
    def delete_document(
        document_id: uuid.UUID,
        _: None = Depends(require_admin),
    ) -> dict[str, str]:
        base = settings.supabase_url.rstrip("/")
        headers = _storage_headers(settings)
        try:
            with httpx.Client(timeout=15.0) as client:
                found = client.get(
                    f"{base}/rest/v1/rag_documents",
                    params={"id": f"eq.{document_id}", "select": "id,storage_path"},
                    headers=headers,
                )
                found.raise_for_status()
                rows = found.json()
                if not rows:
                    raise HTTPException(status_code=404, detail="Document not found.")
                removed = client.delete(
                    f"{base}/storage/v1/object/{BUCKET}",
                    headers={**headers, "Content-Type": "application/json"},
                    json={"prefixes": [rows[0]["storage_path"]]},
                )
                removed.raise_for_status()
                deleted = client.delete(
                    f"{base}/rest/v1/rag_documents",
                    params={"id": f"eq.{document_id}"},
                    headers={**headers, "Prefer": "return=minimal"},
                )
                deleted.raise_for_status()
                return {"status": "deleted"}
        except HTTPException:
            raise
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail="Could not delete the document.") from exc

    return router

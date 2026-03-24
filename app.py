#!/usr/bin/env python3
"""
FishPole — Web UI backend
Run:  python3 app.py
Then open http://localhost:5000
"""

import os
import sys

from flask import Flask, jsonify, request, send_from_directory
from dotenv import load_dotenv

load_dotenv()

# Reuse all logic from agent.py
from agent import (
    ExploriumRestClient,
    MCPClient,
    _make_anthropic_client,
    identify_business_from_coords,
    mcp_match_business,
    mcp_enrich_business,
    mcp_fetch_prospects,
    mcp_enrich_contacts,
)

app = Flask(__name__, static_folder=".")


# ---------------------------------------------------------------------------
# Client helpers
# ---------------------------------------------------------------------------

def _get_explorium():
    """Return (rest, mcp) — exactly one will be non-None."""
    key = os.environ.get("EXPLORIUM_API_KEY", "").strip()
    if key:
        return ExploriumRestClient(key), None
    try:
        return None, MCPClient()
    except RuntimeError as exc:
        raise RuntimeError(str(exc))


def _err(msg: str, code: int = 400):
    return jsonify({"error": msg}), code


# ---------------------------------------------------------------------------
# Static files
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return send_from_directory(".", "ui.html")


@app.route("/logo.png")
def logo():
    return send_from_directory(".", "logo.png")


# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------

@app.route("/api/geocode", methods=["POST"])
def geocode():
    """
    Body: {lat, lng}
    Returns: {name, domain}
    """
    body = request.get_json(silent=True) or {}
    try:
        lat = float(body["lat"])
        lng = float(body["lng"])
    except (KeyError, ValueError, TypeError):
        return _err("lat and lng are required numbers.")

    try:
        ai = _make_anthropic_client()
        name, domain = identify_business_from_coords(lat, lng, ai)
    except Exception as exc:
        return _err(f"Geocoding failed: {exc}", 500)

    return jsonify({"name": name, "domain": domain})


@app.route("/api/match", methods=["POST"])
def match():
    """
    Body: {name, domain, lat?, lng?}
    Returns: {business_id, name, website, linkedin, industry, size,
              city, country, session_id?, biz_table?}
    """
    body = request.get_json(silent=True) or {}
    name   = (body.get("name")   or "").strip()
    domain = (body.get("domain") or "").strip()
    if not name and not domain:
        return _err("Provide at least a business name or domain.")

    try:
        rest, mcp = _get_explorium()
    except RuntimeError as exc:
        return _err(str(exc), 503)

    try:
        if rest:
            business_id = rest.match_business(name, domain)
            info = rest.enrich_business(business_id)
            info["business_id"] = business_id
        else:
            coords_hint = f"{body.get('lat', '')},{body.get('lng', '')}"
            session_id, biz_table, business_id = mcp_match_business(
                mcp, name, domain, coords_hint
            )
            info = mcp_enrich_business(mcp, session_id, biz_table)
            info["business_id"] = business_id
            info["session_id"]  = info.get("session_id", session_id)
            info["biz_table"]   = info.get("table_name", biz_table)
    except RuntimeError as exc:
        return _err(str(exc))
    except Exception as exc:
        return _err(f"Match failed: {exc}", 500)

    return jsonify(info)


@app.route("/api/prospects", methods=["POST"])
def prospects():
    """
    Body: {business_id, session_id?}
    Returns: {prospects: [...], session_id?, prospects_table?}
    """
    body = request.get_json(silent=True) or {}
    business_id = (body.get("business_id") or "").strip()
    if not business_id:
        return _err("business_id is required.")

    try:
        rest, mcp = _get_explorium()
    except RuntimeError as exc:
        return _err(str(exc), 503)

    try:
        if rest:
            rows = rest.fetch_prospects(business_id)
            return jsonify({"prospects": rows})
        else:
            session_id = body.get("session_id", "")
            new_session, prospects_table, rows = mcp_fetch_prospects(
                mcp, session_id, business_id
            )
            return jsonify({
                "prospects": rows,
                "session_id": new_session,
                "prospects_table": prospects_table,
            })
    except Exception as exc:
        return _err(f"Failed to fetch prospects: {exc}", 500)


@app.route("/api/contacts", methods=["POST"])
def contacts():
    """
    REST mode  body: {prospect_ids: [...]}
    MCP  mode  body: {session_id, prospects_table}
    Returns: [{prospect_id, full_name, email, phone}]
    """
    body = request.get_json(silent=True) or {}

    try:
        rest, mcp = _get_explorium()
    except RuntimeError as exc:
        return _err(str(exc), 503)

    try:
        if rest:
            ids = body.get("prospect_ids") or []
            if not ids:
                return _err("prospect_ids is required.")
            rows = rest.enrich_contacts(ids)
        else:
            session_id      = body.get("session_id", "")
            prospects_table = body.get("prospects_table", "")
            rows = mcp_enrich_contacts(mcp, session_id, prospects_table)
    except Exception as exc:
        return _err(f"Contact enrichment failed: {exc}", 500)

    return jsonify(rows)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n  FishPole Web UI  →  http://localhost:{port}\n")
    app.run(host="0.0.0.0", port=port, debug=False)

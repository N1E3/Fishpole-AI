#!/usr/bin/env python3
"""
FishPole Location Business Agent
---------------------------------
Enter GPS coordinates → identifies the business → lists employees →
prompts for selection → returns email + mobile for chosen employees.

Requirements: run inside a Claude Code session (MCP token auto-discovered).
Install deps:  pip install -r requirements.txt
Run:           python3 agent.py
"""

import glob
import json
import os
import re
import sys
import time

import anthropic
import requests


# ---------------------------------------------------------------------------
# MCP client — talks to Explorium tools via the Anthropic CCR proxy (SSE)
# ---------------------------------------------------------------------------

class MCPClient:
    """HTTP client for the Explorium MCP server (SSE transport)."""

    def __init__(self):
        # Discover the session MCP config written by Claude Code at startup
        config_files = glob.glob("/tmp/mcp-config-*.json")
        if not config_files:
            raise RuntimeError(
                "No MCP config found in /tmp. "
                "This agent must be run inside a Claude Code session."
            )
        with open(config_files[0]) as f:
            mcp_config = json.load(f)

        server_id = "484d0a25-f407-4c26-9933-6f9f41e85c0d"
        if server_id not in mcp_config.get("mcpServers", {}):
            raise RuntimeError("Explorium MCP server not found in session config.")

        server = mcp_config["mcpServers"][server_id]
        self.url = server["url"]
        self.extra_headers = server.get("headers", {})

        # Read session token provided by Claude Code
        token_file = os.environ.get("CLAUDE_SESSION_INGRESS_TOKEN_FILE", "")
        if not token_file or not os.path.exists(token_file):
            raise RuntimeError(
                "CLAUDE_SESSION_INGRESS_TOKEN_FILE not set. "
                "Run this agent inside a Claude Code session."
            )
        with open(token_file) as f:
            self.token = f.read().strip()

        self.req_id = 0

    def _headers(self):
        return {
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
            "Authorization": f"Bearer {self.token}",
            **self.extra_headers,
        }

    def _parse_sse(self, text: str) -> dict:
        """Extract the JSON payload from an SSE response."""
        for line in text.splitlines():
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload:
                    return json.loads(payload)
        raise ValueError(f"No data line found in SSE response: {text[:200]}")

    def call(self, tool_name: str, arguments: dict, retries: int = 3) -> dict:
        """Call a named MCP tool and return the parsed result."""
        self.req_id += 1
        payload = {
            "jsonrpc": "2.0",
            "method": "tools/call",
            "id": self.req_id,
            "params": {"name": tool_name, "arguments": arguments},
        }
        for attempt in range(retries):
            try:
                resp = requests.post(
                    self.url,
                    json=payload,
                    headers=self._headers(),
                    timeout=60,
                )
                if resp.status_code != 200:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                data = self._parse_sse(resp.text)
                if "error" in data:
                    raise RuntimeError(f"MCP error: {data['error']}")
                return data.get("result", {})
            except Exception as exc:
                if attempt < retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                raise RuntimeError(f"MCP call '{tool_name}' failed: {exc}") from exc

    def call_parsed(self, tool_name: str, arguments: dict) -> dict:
        """Call a tool and parse the text content block as JSON."""
        result = self.call(tool_name, arguments)
        text = _extract_content_text(result)
        return json.loads(text)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_content_text(result: dict) -> str:
    """Pull text from an MCP tool result's content blocks."""
    parts = []
    for block in result.get("content", []):
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(block["text"])
        elif isinstance(block, str):
            parts.append(block)
    return "\n".join(parts)


def _clean(value) -> str:
    """Return a printable string, or '—' for empty/null values."""
    if value is None:
        return "—"
    s = str(value).strip()
    return s if s and s not in ("None", "null", "N/A", "-") else "—"


def _first_email(contact_emails) -> str:
    """Extract primary professional email from contact_emails list."""
    if not contact_emails:
        return "—"
    if isinstance(contact_emails, str):
        try:
            contact_emails = json.loads(contact_emails)
        except json.JSONDecodeError:
            return _clean(contact_emails)
    # Prefer current_professional, then any entry
    for entry in contact_emails:
        if isinstance(entry, dict) and entry.get("type") == "current_professional":
            return _clean(entry.get("address", ""))
    if isinstance(contact_emails[0], dict):
        return _clean(contact_emails[0].get("address", ""))
    return _clean(contact_emails[0])


def _first_phone(contact_phone_numbers) -> str:
    """Extract first phone number from contact_phone_numbers list."""
    if not contact_phone_numbers:
        return "—"
    if isinstance(contact_phone_numbers, str):
        try:
            contact_phone_numbers = json.loads(contact_phone_numbers)
        except json.JSONDecodeError:
            return _clean(contact_phone_numbers)
    if isinstance(contact_phone_numbers[0], dict):
        return _clean(contact_phone_numbers[0].get("phone_number", ""))
    return _clean(contact_phone_numbers[0])


# ---------------------------------------------------------------------------
# Business identification from coordinates
# ---------------------------------------------------------------------------

def identify_business_from_coords(
    lat: float, lng: float, ai: anthropic.Anthropic
) -> tuple[str, str]:
    """
    Ask Claude to identify the business at (lat, lng).
    Returns (business_name, domain) — domain may be empty string.
    Nominatim is not available in this environment, so Claude's geographic
    knowledge is used as the geocoding layer.
    """
    prompt = (
        f"GPS coordinates: latitude={lat}, longitude={lng}. "
        "Using your geographic knowledge, what specific business, organisation, "
        "or venue is most likely situated at (or very close to) these coordinates? "
        "Respond with ONLY valid JSON — no prose, no markdown — with keys: "
        "'name' (business name string) and 'domain' (website domain string or empty). "
        "If you cannot identify a specific business, set name to empty string."
    )
    msg = ai.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = msg.content[0].text.strip()
    raw = re.sub(r"^```[a-z]*\n?", "", raw)
    raw = re.sub(r"\n?```$", "", raw)
    try:
        data = json.loads(raw)
        return data.get("name", "").strip(), data.get("domain", "").strip()
    except json.JSONDecodeError:
        return "", ""


# ---------------------------------------------------------------------------
# Explorium workflow steps
# ---------------------------------------------------------------------------

def step_match_business(
    mcp: MCPClient, name: str, domain: str, coords_hint: str
) -> tuple[str, str, str]:
    """
    Match a business by name/domain.
    Returns (session_id, table_name, business_id).
    """
    entry: dict = {}
    if name:
        entry["name"] = name
    if domain:
        entry["domain"] = domain
    if not entry:
        raise ValueError("Need at least a business name or domain.")

    data = mcp.call_parsed("match-business", {
        "businesses_to_match": [entry],
        "tool_reasoning": f"Find business at coordinates {coords_hint}",
    })

    session_id = data.get("session_id", "")
    table_name = data.get("table_name", "")

    # business_id lives inside sample_data[0] or matched_businesses[0]
    business_id = ""
    for key in ("sample_data", "matched_businesses", "businesses"):
        rows = data.get(key, [])
        if rows and isinstance(rows, list):
            business_id = rows[0].get("business_id", "")
            if business_id:
                break

    if not session_id or not business_id:
        raise RuntimeError(
            f"No match found for '{name or domain}'. "
            "Try a different name or domain."
        )

    return session_id, table_name, business_id


def step_enrich_business(
    mcp: MCPClient, session_id: str, table_name: str
) -> dict:
    """Enrich business with firmographics. Returns a flat info dict."""
    data = mcp.call_parsed("enrich-business", {
        "session_id": session_id,
        "table_name": table_name,
        "enrichments": ["enrich-business-firmographics"],
        "estimate_cost": True,
        "sample_size": 1,
    })
    sample = (data.get("sample_data") or [{}])[0]
    return {
        "name": sample.get("firmo_name", ""),
        "website": sample.get("firmo_website", ""),
        "linkedin": sample.get("firmo_linkedin_profile", ""),
        "industry": sample.get("firmo_linkedin_industry_category", ""),
        "size": sample.get("firmo_number_of_employees_range", ""),
        "city": sample.get("firmo_city_name", ""),
        "country": sample.get("firmo_country_name", ""),
        # Updated session/table for chaining
        "session_id": data.get("session_id", session_id),
        "table_name": data.get("table_name", table_name),
    }


def step_fetch_prospects(
    mcp: MCPClient, session_id: str, business_id: str
) -> tuple[str, str, list]:
    """
    Fetch employees (prospects) for the business.
    Returns (session_id, table_name, prospects_list).
    Each prospect has normalised keys: full_name, job_title, prospect_id.
    """
    data = mcp.call_parsed("fetch-entities", {
        "entity_type": "prospects",
        "filters": {"business_id": {"values": [business_id]}},
        "number_of_results": 50,
        "session_id": session_id,
        "tool_reasoning": "List employees at business",
        "estimate_cost": True,
    })

    new_session = data.get("session_id", session_id)
    table_name = data.get("table_name", "")

    # Rows are inside preview.preview_data
    rows = (data.get("preview") or {}).get("preview_data", [])
    if not rows:
        rows = data.get("sample_data", [])

    prospects = []
    for row in rows:
        prospects.append({
            "prospect_id": row.get("prospect_id", ""),
            "full_name": row.get("prospect_full_name")
                or f"{row.get('prospect_first_name','')} {row.get('prospect_last_name','')}".strip(),
            "job_title": row.get("prospect_job_title", ""),
            "linkedin": row.get("prospect_linkedin", ""),
        })

    return new_session, table_name, prospects


def step_enrich_contacts(
    mcp: MCPClient, session_id: str, table_name: str
) -> list:
    """
    Enrich the prospects table with email + phone.
    Returns list of contact dicts keyed by prospect_id.
    """
    data = mcp.call_parsed("enrich-prospects", {
        "session_id": session_id,
        "table_name": table_name,
        "enrichments": ["enrich-prospects-contacts"],
        "parameters": {"contact_types": ["email", "phone"]},
        "estimate_cost": True,
        "sample_size": 10,
    })

    contacts = []
    for row in data.get("sample_data", []):
        email = (
            _clean(row.get("contact_professions_email"))
            or _first_email(row.get("contact_emails"))
        )
        phone = (
            _clean(row.get("contact_mobile_phone"))
            or _first_phone(row.get("contact_phone_numbers"))
        )
        contacts.append({
            "prospect_id": row.get("prospect_id", ""),
            "full_name": row.get("prospect_full_name", ""),
            "email": email,
            "phone": phone,
        })
    return contacts


# ---------------------------------------------------------------------------
# Interactive CLI
# ---------------------------------------------------------------------------

def prompt_coords() -> tuple[float, float]:
    print()
    print("=" * 62)
    print("  FishPole — Location Business Agent")
    print("=" * 62)
    print()
    while True:
        raw = input("  Enter coordinates (lat, lng)  e.g. 37.7749, -122.4194 : ").strip()
        parts = raw.replace(",", " ").split()
        try:
            lat, lng = float(parts[0]), float(parts[1])
            if -90 <= lat <= 90 and -180 <= lng <= 180:
                return lat, lng
            print("  Out of range — latitude must be -90…90, longitude -180…180")
        except (ValueError, IndexError):
            print("  Invalid format — please enter two numbers separated by a comma.")


def prompt_business_name(reason: str = "") -> tuple[str, str]:
    if reason:
        print(f"\n  {reason}")
    name = input("  Business name: ").strip()
    domain = input("  Website domain (optional, press Enter to skip): ").strip()
    return name, domain


def display_business(info: dict) -> None:
    print()
    print(f"  Business : {_clean(info.get('name'))}")
    print(f"  Website  : {_clean(info.get('website'))}")
    print(f"  LinkedIn : {_clean(info.get('linkedin'))}")
    print(f"  Industry : {_clean(info.get('industry'))}")
    print(f"  Size     : {_clean(info.get('size'))} employees")
    city = _clean(info.get("city"))
    country = _clean(info.get("country"))
    if city != "—" or country != "—":
        loc = ", ".join(p for p in [city, country] if p != "—")
        print(f"  Location : {loc}")


def prompt_select_employees(prospects: list) -> list:
    """Display numbered list; return selected prospect dicts."""
    print()
    print(f"  Found {len(prospects)} employee(s):")
    print()
    for i, p in enumerate(prospects, 1):
        name = _clean(p.get("full_name")) or f"Employee {i}"
        title = _clean(p.get("job_title"))
        label = f"{name}  —  {title}" if title != "—" else name
        print(f"  {i:>3}.  {label}")
    print()
    while True:
        raw = input("  Select employees (comma-separated numbers, or 'all'): ").strip().lower()
        if raw == "all":
            return prospects
        try:
            indices = [int(x.strip()) for x in raw.split(",")]
            out, valid = [], True
            for idx in indices:
                if 1 <= idx <= len(prospects):
                    out.append(prospects[idx - 1])
                else:
                    print(f"  {idx} is out of range (1–{len(prospects)}).")
                    valid = False
                    break
            if valid and out:
                return out
        except ValueError:
            print("  Please enter numbers separated by commas, or 'all'.")


def display_contacts(selected: list, contacts: list) -> None:
    """Print email + phone for selected employees."""
    # Build contact lookup by prospect_id
    by_id = {c["prospect_id"]: c for c in contacts if c.get("prospect_id")}

    print()
    print("=" * 62)
    print("  Contact Details")
    print("=" * 62)
    for p in selected:
        name = _clean(p.get("full_name")) or "Unknown"
        title = _clean(p.get("job_title"))
        pid = p.get("prospect_id", "")
        c = by_id.get(pid, {})
        email = c.get("email", "—") if c else "—"
        phone = c.get("phone", "—") if c else "—"
        print()
        heading = f"  {name}"
        if title != "—":
            heading += f"  ({title})"
        print(heading)
        print(f"    Email  :  {email}")
        print(f"    Mobile :  {phone}")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # Initialise clients
    try:
        mcp = MCPClient()
    except RuntimeError as exc:
        print(f"\nSetup error: {exc}\n")
        sys.exit(1)

    token_file = os.environ.get("CLAUDE_SESSION_INGRESS_TOKEN_FILE", "")
    api_key = None
    if token_file and os.path.exists(token_file):
        with open(token_file) as f:
            api_key = f.read().strip()
    base_url = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
    ai = anthropic.Anthropic(api_key=api_key, base_url=base_url)

    # ── Step 1: Coordinates ──────────────────────────────────────────────────
    lat, lng = prompt_coords()
    coords_hint = f"{lat}, {lng}"
    print(f"\n  Identifying business at ({coords_hint})…")

    # ── Step 2: Business identification ─────────────────────────────────────
    biz_name, biz_domain = identify_business_from_coords(lat, lng, ai)

    if not biz_name:
        biz_name, biz_domain = prompt_business_name(
            "Could not auto-identify a business at those coordinates."
        )
    else:
        print(f"\n  Identified: {biz_name}" + (f"  ({biz_domain})" if biz_domain else ""))
        confirm = input("  Is this correct? [Y/n]: ").strip().lower()
        if confirm in ("n", "no"):
            biz_name, biz_domain = prompt_business_name()

    if not biz_name:
        print("  No business name provided. Exiting.")
        sys.exit(0)

    # ── Step 3: Match in Explorium ───────────────────────────────────────────
    print("\n  Matching business in Explorium database…")
    try:
        session_id, biz_table, business_id = step_match_business(
            mcp, biz_name, biz_domain, coords_hint
        )
    except RuntimeError as exc:
        print(f"\n  {exc}")
        sys.exit(1)

    # ── Step 4: Enrich business info ─────────────────────────────────────────
    print("  Fetching website and LinkedIn details…")
    biz_info = step_enrich_business(mcp, session_id, biz_table)
    display_business(biz_info)
    session_id = biz_info.get("session_id", session_id)

    # ── Step 5: Fetch employees ──────────────────────────────────────────────
    print("\n  Fetching employee list…")
    try:
        session_id, prospects_table, prospects = step_fetch_prospects(
            mcp, session_id, business_id
        )
    except (RuntimeError, Exception) as exc:
        print(f"\n  Could not fetch employees: {exc}")
        sys.exit(1)

    if not prospects:
        print("  No employee records found for this business.")
        sys.exit(0)

    # ── Step 6: Employee selection ───────────────────────────────────────────
    selected = prompt_select_employees(prospects)

    # ── Step 7: Enrich contacts ──────────────────────────────────────────────
    print("\n  Fetching contact details…")
    try:
        contacts = step_enrich_contacts(mcp, session_id, prospects_table)
    except Exception as exc:
        print(f"\n  Contact enrichment failed: {exc}")
        contacts = []

    # ── Step 8: Display results ──────────────────────────────────────────────
    display_contacts(selected, contacts)


if __name__ == "__main__":
    main()

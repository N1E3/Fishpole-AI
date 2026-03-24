#!/usr/bin/env python3
"""
FishPole Location Business Agent
---------------------------------
Enter GPS coordinates → identifies the business → lists employees →
prompts for selection → returns email + mobile for chosen employees.

Standalone usage (outside Claude Code):
  1. Copy .env.example to .env and fill in EXPLORIUM_API_KEY + ANTHROPIC_API_KEY
  2. pip install -r requirements.txt
  3. python3 agent.py

Inside Claude Code (no .env needed — credentials auto-discovered from session):
  python3 agent.py
"""

import glob
import json
import os
import re
import sys
import time

import anthropic
import requests
from dotenv import load_dotenv

load_dotenv()


# ---------------------------------------------------------------------------
# Explorium REST client  (standalone — requires EXPLORIUM_API_KEY in .env)
# ---------------------------------------------------------------------------

class ExploriumRestClient:
    """
    Direct Explorium REST API client.
    Stateless — no sessions or table names required.
    Set EXPLORIUM_API_KEY in .env to use.
    """

    BASE = "https://api.explorium.ai/v1"

    def __init__(self, api_key: str):
        self._headers = {"api_key": api_key, "Content-Type": "application/json"}

    def _post(self, path: str, body: dict, retries: int = 3) -> dict:
        url = f"{self.BASE}{path}"
        last_exc = None
        for attempt in range(retries):
            try:
                resp = requests.post(url, json=body, headers=self._headers, timeout=60)
                if resp.status_code != 200:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                return resp.json()
            except Exception as exc:
                last_exc = exc
                if attempt < retries - 1:
                    time.sleep(2 ** attempt)
        raise RuntimeError(f"POST {path} failed: {last_exc}") from last_exc

    def match_business(self, name: str, domain: str) -> str:
        """Returns business_id."""
        entry: dict = {}
        if name:
            entry["name"] = name
        if domain:
            entry["domain"] = domain
        if not entry:
            raise ValueError("Need at least a business name or domain.")
        data = self._post("/businesses/match", {"businesses": [entry]})
        rows = data.get("matched_businesses") or data.get("businesses") or []
        if not rows:
            raise RuntimeError(
                f"No match found for '{name or domain}'. Try a different name or domain."
            )
        return rows[0].get("business_id", "")

    def enrich_business(self, business_id: str) -> dict:
        data = self._post(
            "/businesses/firmographics/enrich", {"business_id": business_id}
        )
        row = (data.get("data") or [{}])[0]
        inner = row.get("data", row)
        return {
            "name":     inner.get("name", ""),
            "website":  inner.get("website", ""),
            "linkedin": inner.get("linkedin_url", ""),
            "industry": inner.get("industry", ""),
            "size":     inner.get("employee_count_range", ""),
            "city":     inner.get("city", ""),
            "country":  inner.get("country", ""),
        }

    def fetch_prospects(self, business_id: str) -> list:
        data = self._post("/prospects", {
            "filters": {"business_id": {"values": [business_id]}},
            "size": 100,
        })
        prospects = []
        for row in data.get("data", []):
            prospects.append({
                "prospect_id": row.get("prospect_id", ""),
                "full_name":   row.get("full_name", ""),
                "job_title":   row.get("job_title", ""),
                "linkedin":    row.get("linkedin_url", ""),
            })
        return prospects

    def enrich_contacts(self, prospect_ids: list) -> list:
        data = self._post(
            "/prospects/contacts_information/bulk_enrich",
            {"prospect_ids": prospect_ids},
        )
        contacts = []
        for row in data.get("data", []):
            email = (
                _clean(row.get("professional_email"))
                or _first_email(row.get("emails"))
            )
            phone = (
                _clean(row.get("mobile_phone"))
                or _first_phone(row.get("phone_numbers"))
            )
            contacts.append({
                "prospect_id": row.get("prospect_id", ""),
                "full_name":   row.get("full_name", ""),
                "email":  email,
                "phone":  phone,
            })
        return contacts


# ---------------------------------------------------------------------------
# MCP client  (session mode — auto-discovers Claude Code session credentials)
# ---------------------------------------------------------------------------

class MCPClient:
    """
    HTTP client for the Explorium MCP server (SSE transport).
    Used automatically inside a Claude Code session when EXPLORIUM_API_KEY
    is not set.
    """

    def __init__(self):
        config_files = glob.glob("/tmp/mcp-config-*.json")
        if not config_files:
            raise RuntimeError(
                "No EXPLORIUM_API_KEY found and no Claude Code session detected.\n"
                "Create a .env file with EXPLORIUM_API_KEY=<your key>.\n"
                "Get your key at: https://admin.explorium.ai/api-key"
            )
        with open(config_files[0]) as f:
            mcp_config = json.load(f)

        server_id = "484d0a25-f407-4c26-9933-6f9f41e85c0d"
        if server_id not in mcp_config.get("mcpServers", {}):
            raise RuntimeError("Explorium MCP server not found in session config.")

        server = mcp_config["mcpServers"][server_id]
        self.url = server["url"]
        extra = server.get("headers", {})

        token_file = os.environ.get("CLAUDE_SESSION_INGRESS_TOKEN_FILE", "")
        if not token_file or not os.path.exists(token_file):
            raise RuntimeError(
                "No EXPLORIUM_API_KEY in env and "
                "CLAUDE_SESSION_INGRESS_TOKEN_FILE not found.\n"
                "Set EXPLORIUM_API_KEY in a .env file to run standalone."
            )
        with open(token_file) as f:
            session_token = f.read().strip()

        self._auth_headers = {
            "anthropic-version": "2023-06-01",
            "Authorization": f"Bearer {session_token}",
            **extra,
        }
        self.req_id = 0

    def _headers(self) -> dict:
        return {"Content-Type": "application/json", **self._auth_headers}

    def _parse_sse(self, text: str) -> dict:
        """Extract JSON payload from an SSE response."""
        for line in text.splitlines():
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload:
                    return json.loads(payload)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            raise ValueError(f"Unparseable MCP response: {text[:200]}")

    def call(self, tool_name: str, arguments: dict, retries: int = 3) -> dict:
        """Call a named MCP tool and return the raw result dict."""
        self.req_id += 1
        payload = {
            "jsonrpc": "2.0",
            "method": "tools/call",
            "id": self.req_id,
            "params": {"name": tool_name, "arguments": arguments},
        }
        last_exc = None
        for attempt in range(retries):
            try:
                resp = requests.post(
                    self.url, json=payload, headers=self._headers(), timeout=60
                )
                if resp.status_code != 200:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                data = self._parse_sse(resp.text)
                if "error" in data:
                    raise RuntimeError(f"MCP error: {data['error']}")
                return data.get("result", {})
            except Exception as exc:
                last_exc = exc
                if attempt < retries - 1:
                    time.sleep(2 ** attempt)
        raise RuntimeError(f"MCP call '{tool_name}' failed: {last_exc}") from last_exc

    def call_parsed(self, tool_name: str, arguments: dict) -> dict:
        """Call a tool and parse the text content block as JSON."""
        result = self.call(tool_name, arguments)
        text = _extract_content_text(result)
        return json.loads(text)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_content_text(result: dict) -> str:
    parts = []
    for block in result.get("content", []):
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(block["text"])
        elif isinstance(block, str):
            parts.append(block)
    return "\n".join(parts)


def _clean(value) -> str:
    if value is None:
        return "—"
    s = str(value).strip()
    return s if s and s not in ("None", "null", "N/A", "-") else "—"


def _first_email(contact_emails) -> str:
    if not contact_emails:
        return "—"
    if isinstance(contact_emails, str):
        try:
            contact_emails = json.loads(contact_emails)
        except json.JSONDecodeError:
            return _clean(contact_emails)
    for entry in contact_emails:
        if isinstance(entry, dict) and entry.get("type") == "current_professional":
            return _clean(entry.get("address", ""))
    if isinstance(contact_emails[0], dict):
        return _clean(contact_emails[0].get("address", ""))
    return _clean(contact_emails[0])


def _first_phone(contact_phone_numbers) -> str:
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
# Geocoding — coordinates → business name/domain
# Primary:  Nominatim (free, no key, works outside Claude Code)
# Fallback: Claude's geographic knowledge
# ---------------------------------------------------------------------------

def _nominatim_reverse(lat: float, lng: float) -> tuple[str, str]:
    """
    Reverse geocode via Nominatim OSM.
    Returns (name, domain) — domain may be empty string.
    """
    try:
        resp = requests.get(
            "https://nominatim.openstreetmap.org/reverse",
            params={"lat": lat, "lon": lng, "format": "json", "zoom": 18},
            headers={"User-Agent": "FishPole-Agent/1.0 (nerkenterprise@gmail.com)"},
            timeout=8,
        )
        if resp.status_code != 200:
            return "", ""
        data = resp.json()
        name = data.get("name") or data.get("display_name", "").split(",")[0].strip()
        tags = data.get("extratags") or data.get("tags") or {}
        domain = (
            tags.get("website", "").replace("https://", "").replace("http://", "").rstrip("/")
        )
        return name, domain
    except Exception:
        return "", ""


def identify_business_from_coords(
    lat: float, lng: float, ai: anthropic.Anthropic
) -> tuple[str, str]:
    """
    Returns (business_name, domain).
    Tries Nominatim first; falls back to Claude's geographic knowledge.
    """
    name, domain = _nominatim_reverse(lat, lng)
    if name and len(name) > 2:
        return name, domain

    # Fallback: ask Claude
    prompt = (
        f"GPS coordinates: latitude={lat}, longitude={lng}. "
        "Using your geographic knowledge, what specific business, organisation, "
        "or venue is most likely at (or very close to) these coordinates? "
        "Reply with ONLY valid JSON, no prose: "
        '{"name": "<business name>", "domain": "<website domain or empty string>"}. '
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
        result = json.loads(raw)
        return result.get("name", "").strip(), result.get("domain", "").strip()
    except json.JSONDecodeError:
        return "", ""


# ---------------------------------------------------------------------------
# Explorium workflow steps — MCP session mode
# ---------------------------------------------------------------------------

def mcp_match_business(
    mcp: MCPClient, name: str, domain: str, coords_hint: str
) -> tuple[str, str, str]:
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
    business_id = ""
    for key in ("sample_data", "matched_businesses", "businesses"):
        rows = data.get(key, [])
        if rows and isinstance(rows, list):
            business_id = rows[0].get("business_id", "")
            if business_id:
                break

    if not session_id or not business_id:
        raise RuntimeError(
            f"No match found for '{name or domain}'. Try a different name or domain."
        )
    return session_id, table_name, business_id


def mcp_enrich_business(mcp: MCPClient, session_id: str, table_name: str) -> dict:
    data = mcp.call_parsed("enrich-business", {
        "session_id": session_id,
        "table_name": table_name,
        "enrichments": ["enrich-business-firmographics"],
        "estimate_cost": True,
        "sample_size": 1,
    })
    sample = (data.get("sample_data") or [{}])[0]
    return {
        "name":     sample.get("firmo_name", ""),
        "website":  sample.get("firmo_website", ""),
        "linkedin": sample.get("firmo_linkedin_profile", ""),
        "industry": sample.get("firmo_linkedin_industry_category", ""),
        "size":     sample.get("firmo_number_of_employees_range", ""),
        "city":     sample.get("firmo_city_name", ""),
        "country":  sample.get("firmo_country_name", ""),
        "session_id": data.get("session_id", session_id),
        "table_name": data.get("table_name", table_name),
    }


def mcp_fetch_prospects(
    mcp: MCPClient, session_id: str, business_id: str
) -> tuple[str, str, list]:
    data = mcp.call_parsed("fetch-entities", {
        "entity_type": "prospects",
        "filters": {"business_id": {"values": [business_id]}},
        "number_of_results": 50,
        "session_id": session_id,
        "tool_reasoning": "List employees at business",
        "estimate_cost": True,
    })
    new_session = data.get("session_id", session_id)
    table_name  = data.get("table_name", "")
    rows = (data.get("preview") or {}).get("preview_data", []) or data.get("sample_data", [])
    prospects = []
    for row in rows:
        prospects.append({
            "prospect_id": row.get("prospect_id", ""),
            "full_name":   row.get("prospect_full_name")
                           or f"{row.get('prospect_first_name','')} {row.get('prospect_last_name','')}".strip(),
            "job_title":   row.get("prospect_job_title", ""),
            "linkedin":    row.get("prospect_linkedin", ""),
        })
    return new_session, table_name, prospects


def mcp_enrich_contacts(mcp: MCPClient, session_id: str, table_name: str) -> list:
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
            "full_name":   row.get("prospect_full_name", ""),
            "email": email,
            "phone": phone,
        })
    return contacts


# ---------------------------------------------------------------------------
# Anthropic client factory
# ---------------------------------------------------------------------------

def _make_anthropic_client() -> anthropic.Anthropic:
    """
    Build an Anthropic client.
    Standalone: uses ANTHROPIC_API_KEY from .env
    Session:    reads key from CLAUDE_SESSION_INGRESS_TOKEN_FILE
    """
    api_key  = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    base_url = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com")

    if not api_key:
        token_file = os.environ.get("CLAUDE_SESSION_INGRESS_TOKEN_FILE", "")
        if token_file and os.path.exists(token_file):
            with open(token_file) as f:
                api_key = f.read().strip()

    if not api_key:
        raise RuntimeError(
            "No Anthropic API key found.\n"
            "Set ANTHROPIC_API_KEY in your .env file.\n"
            "Get a key at: https://console.anthropic.com/settings/keys"
        )
    return anthropic.Anthropic(api_key=api_key, base_url=base_url)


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
            print("  Out of range — latitude -90…90, longitude -180…180")
        except (ValueError, IndexError):
            print("  Invalid format — enter two numbers separated by a comma.")


def prompt_business_name(reason: str = "") -> tuple[str, str]:
    if reason:
        print(f"\n  {reason}")
    name   = input("  Business name: ").strip()
    domain = input("  Website domain (optional, press Enter to skip): ").strip()
    return name, domain


def display_business(info: dict) -> None:
    print()
    print(f"  Business : {_clean(info.get('name'))}")
    print(f"  Website  : {_clean(info.get('website'))}")
    print(f"  LinkedIn : {_clean(info.get('linkedin'))}")
    print(f"  Industry : {_clean(info.get('industry'))}")
    print(f"  Size     : {_clean(info.get('size'))} employees")
    city, country = _clean(info.get("city")), _clean(info.get("country"))
    if city != "—" or country != "—":
        print(f"  Location : {', '.join(p for p in [city, country] if p != '—')}")


def prompt_select_employees(prospects: list) -> list:
    print()
    print(f"  Found {len(prospects)} employee(s):")
    print()
    for i, p in enumerate(prospects, 1):
        name  = _clean(p.get("full_name")) or f"Employee {i}"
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
            print("  Enter numbers separated by commas, or 'all'.")


def display_contacts(selected: list, contacts: list) -> None:
    by_id = {c["prospect_id"]: c for c in contacts if c.get("prospect_id")}
    print()
    print("=" * 62)
    print("  Contact Details")
    print("=" * 62)
    for p in selected:
        name  = _clean(p.get("full_name")) or "Unknown"
        title = _clean(p.get("job_title"))
        pid   = p.get("prospect_id", "")
        c     = by_id.get(pid, {})
        print()
        heading = f"  {name}"
        if title != "—":
            heading += f"  ({title})"
        print(heading)
        print(f"    Email  :  {c.get('email', '—') if c else '—'}")
        print(f"    Mobile :  {c.get('phone', '—') if c else '—'}")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # ── Client selection ─────────────────────────────────────────────────────
    explorium_key = os.environ.get("EXPLORIUM_API_KEY", "").strip()
    rest: ExploriumRestClient | None = None
    mcp:  MCPClient | None          = None

    if explorium_key:
        rest = ExploriumRestClient(explorium_key)
    else:
        try:
            mcp = MCPClient()
        except RuntimeError as exc:
            print(f"\nSetup error: {exc}\n")
            sys.exit(1)

    try:
        ai = _make_anthropic_client()
    except RuntimeError as exc:
        print(f"\nSetup error: {exc}\n")
        sys.exit(1)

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
        if rest:
            business_id = rest.match_business(biz_name, biz_domain)
            session_id = biz_table = ""
        else:
            session_id, biz_table, business_id = mcp_match_business(
                mcp, biz_name, biz_domain, coords_hint
            )
    except RuntimeError as exc:
        print(f"\n  {exc}")
        sys.exit(1)

    # ── Step 4: Enrich business info ─────────────────────────────────────────
    print("  Fetching website and LinkedIn details…")
    if rest:
        biz_info = rest.enrich_business(business_id)
    else:
        biz_info = mcp_enrich_business(mcp, session_id, biz_table)
        session_id = biz_info.get("session_id", session_id)
    display_business(biz_info)

    # ── Step 5: Fetch employees ──────────────────────────────────────────────
    print("\n  Fetching employee list…")
    try:
        if rest:
            prospects = rest.fetch_prospects(business_id)
            prospects_table = ""
        else:
            session_id, prospects_table, prospects = mcp_fetch_prospects(
                mcp, session_id, business_id
            )
    except Exception as exc:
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
        if rest:
            selected_ids = [p["prospect_id"] for p in selected if p.get("prospect_id")]
            contacts = rest.enrich_contacts(selected_ids)
        else:
            contacts = mcp_enrich_contacts(mcp, session_id, prospects_table)
    except Exception as exc:
        print(f"\n  Contact enrichment failed: {exc}")
        contacts = []

    # ── Step 8: Display results ──────────────────────────────────────────────
    display_contacts(selected, contacts)


if __name__ == "__main__":
    main()

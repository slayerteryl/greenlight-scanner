
import streamlit as st
import requests
from datetime import datetime, timezone

st.set_page_config(
    page_title="Greenlight Trading Scanner",
    page_icon="🟢",
    layout="wide"
)

st.title("🟢 GREENLIGHT")
st.subheader("All-Market Trading Scanner")
st.caption("Read-only market data · Alerts and simulations only · No automatic trades")

st.info("Connecting Greenlight to the OTCharts market-data service.")

BASE_URL = "https://otcharts.com"

def api_get(path):
    key = st.secrets["OTCHARTS_API_KEY"]
    response = requests.get(
        BASE_URL + path,
        headers={
            "Authorization": f"Bearer {key}",
            "Accept": "application/json",
            "User-Agent": "Greenlight-Alert-Only-Scanner/1.0",
        },
        timeout=20,
    )

    if not response.ok:
        try:
            detail = response.json().get("error") or response.json().get("message")
        except Exception:
            detail = response.text[:300]
        raise RuntimeError(f"OTCharts HTTP {response.status_code}: {detail}")

    return response.json()

st.subheader("OTCharts connection")

if st.button("Test OTCharts connection", type="primary"):
    try:
        with st.spinner("Checking your API key..."):
            usage = api_get("/v1/usage")
            venues_data = api_get("/v1/venues")

        venues = {
            item.get("id"): item
            for item in venues_data.get("venues", [])
            if item.get("id")
        }

        st.session_state["gl_usage"] = usage
        st.session_state["gl_venues"] = venues

        st.success("OTCharts accepted the API key.")

    except KeyError:
        st.error("The OTCHARTS_API_KEY secret is missing. Check Streamlit Settings → Secrets.")
    except Exception as error:
        st.error(f"Connection test failed: {error}")

usage = st.session_state.get("gl_usage")
venues = st.session_state.get("gl_venues")

if usage is not None and venues is not None:
    st.subheader("Account and data access")

    streams = usage.get("streams") or {}
    requests_info = usage.get("requests") or {}

    c1, c2, c3 = st.columns(3)
    c1.metric("Data plan", usage.get("planName") or usage.get("plan") or "Not reported")
    c2.metric(
        "Live stream limit",
        str(streams.get("limit", "Not reported"))
    )
    c3.metric(
        "Instruments per stream",
        str(streams.get("instrumentsPerStream", "Not reported"))
    )

    remaining = requests_info.get("remaining")
    if remaining is not None:
        st.write(f"API requests remaining: {remaining}")

    st.write("Available market books:")
    for book_id, book in venues.items():
        accessible = book.get("open", True)
        st.write(
            f"- **{book_id}** — "
            + ("Available" if accessible else "Unavailable")
        )

    if "otc" in venues and venues["otc"].get("open", True):
        st.success("Pocket Option OTC book is available to this key.")
    else:
        st.warning("Pocket Option OTC access has not been confirmed for this key.")

    if "po_live" in venues and venues["po_live"].get("open", True):
        st.success("Pocket Option live FX book is available to this key.")

st.divider()
st.caption(
    "Greenlight does not log in to Pocket Option or place trades. "
    "Third-party data must be checked against the platform before any decision."
)
st.caption(
    "Last page update: "
    + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
)

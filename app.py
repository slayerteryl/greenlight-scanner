
import streamlit as st
import requests
from datetime import datetime, timezone

st.set_page_config(
    page_title="Greenlight Trading Scanner",
    page_icon="🟢",
    layout="wide"
)

st.title("🟢 GREENLIGHT")
st.subheader("Free Market Data Connection Test")
st.caption("Read-only data · No automatic trades")

st.info("Testing the Twelve Data connection.")

if st.button("Test Twelve Data connection", type="primary"):
    try:
        key = st.secrets["TWELVE_DATA_API_KEY"]

        response = requests.get(
            "https://api.twelvedata.com/price",
            params={
                "symbol": "EUR/USD",
                "apikey": key
            },
            timeout=20
        )

        data = response.json()

        if response.ok and "price" in data:
            st.success("Twelve Data connection successful!")
            st.metric("EUR/USD price", data["price"])
            st.write("Data source: Twelve Data")
        else:
            st.error(
                "Connection problem: "
                + str(data.get("message", data))
            )

    except KeyError:
        st.error("Missing TWELVE_DATA_API_KEY in Streamlit Secrets.")
    except Exception as error:
        st.error(f"Connection failed: {error}")

st.divider()
st.caption(
    "Greenlight is a research and alert tool. "
    "Market data does not guarantee profitable trades."
)

st.caption(
    "Updated: "
    + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
)

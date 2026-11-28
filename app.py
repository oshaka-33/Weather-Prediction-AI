import html
from datetime import date, timedelta

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Weather Prediction", page_icon="🌤️", layout="wide")

# ==========================================
# STYLE
# ==========================================
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&display=swap');
:root{--f:'Nunito',system-ui,sans-serif}

/* ---------- sky ---------- */
.stApp{isolation:isolate;background:
  radial-gradient(circle at 96% -2%,rgba(255,220,130,.55),transparent 24%),
  radial-gradient(ellipse at 8% 6%,rgba(255,255,255,.22),transparent 30%),
  linear-gradient(165deg,#04275a 0%,#0a5cb0 52%,#4aa8e3 100%);
  background-attachment:fixed}
.stApp::before{content:"";position:fixed;inset:0;z-index:-1;pointer-events:none;opacity:.32;filter:blur(28px);
  background:
   radial-gradient(ellipse 280px 70px at 18% 20%,#fff,transparent),
   radial-gradient(ellipse 360px 90px at 72% 14%,#fff,transparent),
   radial-gradient(ellipse 320px 80px at 40% 90%,#fff,transparent),
   radial-gradient(ellipse 400px 100px at 92% 78%,#fff,transparent);
  animation:drift 70s ease-in-out infinite alternate}
@keyframes drift{from{transform:translateX(-3%)}to{transform:translateX(3%)}}
@keyframes rise{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}
@keyframes bob{50%{transform:translateY(-8px)}}
@media (prefers-reduced-motion:reduce){*{animation:none !important}}

header[data-testid="stHeader"]{background:transparent}
.block-container{max-width:1250px;padding-top:1.5rem}

/* ---------- text ---------- */
.stApp p,.stApp label,.stApp input,.stApp button,.stApp h1,.stApp h2,.stApp h3,
.hero,.panel-title,.result,.stats,.cards,.tbl,.note,.footer{font-family:var(--f)}
.stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label p,.stApp summary p{color:#fff}
[data-testid="stWidgetLabel"] p{font-weight:700;font-size:14px}

.hero{text-align:center;padding:8px 0 20px}
.hero h1{font-size:clamp(2.1rem,4.2vw,3.2rem);font-weight:800;margin:0;letter-spacing:-.5px;
  color:#fff;text-shadow:0 4px 18px rgba(0,30,65,.4)}
.hero p{font-size:18px;color:#e4f4ff;margin:8px 0 14px}
.pill{display:inline-block;padding:5px 16px;border-radius:999px;font-size:13px;font-weight:700;color:#fff;
  background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.35);backdrop-filter:blur(6px)}
.panel-title{font-size:21px;font-weight:800;color:#fff;margin:6px 0 12px}

/* ---------- inputs ---------- */
[data-testid="stForm"],[data-testid="stExpander"]{background:rgba(255,255,255,.12);
  border:1px solid rgba(255,255,255,.3);border-radius:20px;padding:20px;
  backdrop-filter:blur(14px);box-shadow:0 14px 34px rgba(0,30,80,.22)}
[data-testid="stExpander"]{padding:4px 10px;box-shadow:none}
div[data-baseweb="input"],div[data-baseweb="input"] input,div[data-baseweb="base-input"]{
  background:#f4f9ff !important;color:#123b63 !important;border-radius:10px;font-weight:600}
div[data-baseweb="input"]:focus-within{box-shadow:0 0 0 3px rgba(120,205,255,.6)}
[data-testid="stNumberInput"] button{background:#e4f2ff !important;color:#123b63 !important}
[data-testid="stFormSubmitButton"] button{width:100%;padding:12px;border-radius:14px;
  border:1px solid rgba(255,255,255,.45);font-weight:800;font-size:16px;color:#fff;
  background:linear-gradient(90deg,#1fb5f2,#0a6fc4);box-shadow:0 8px 20px rgba(0,40,100,.3);
  transition:transform .15s,box-shadow .15s}
[data-testid="stFormSubmitButton"] button:hover{transform:translateY(-2px);color:#fff;
  box-shadow:0 12px 26px rgba(0,40,100,.4);background:linear-gradient(90deg,#14a2e0,#085fae)}

/* ---------- prediction card ---------- */
.result{position:relative;overflow:hidden;min-height:330px;border-radius:22px;padding:22px 28px;
  background:radial-gradient(circle at 85% 10%,rgba(255,255,255,.35),transparent 40%),
             linear-gradient(140deg,#2a9cf5,#0a5fc4);
  border:1px solid rgba(255,255,255,.55);box-shadow:0 18px 40px rgba(0,40,110,.4);animation:rise .6s ease both}
.result .title{font-size:21px;font-weight:800;color:#fff}
.result .when{font-size:14px;color:#d4ecff;margin-top:2px}
.result .body{display:flex;flex-wrap:wrap;align-items:center;justify-content:center;gap:30px;margin-top:34px}
.result .icon{font-size:100px;line-height:1;animation:bob 6s ease-in-out infinite;
  filter:drop-shadow(0 10px 14px rgba(0,30,80,.3))}
.result .temp{font-size:70px;font-weight:800;color:#fff;line-height:1;letter-spacing:-2px}
.result .label{font-size:16px;font-weight:600;color:#e4f4ff;margin-top:10px}
.result .cond{display:inline-block;margin-top:10px;padding:4px 14px;border-radius:999px;
  font-size:14px;font-weight:700;color:#fff;background:rgba(255,255,255,.2)}

/* ---------- stat chips + day cards ---------- */
.stats{display:flex;gap:12px;flex-wrap:wrap;margin:4px 0 16px;animation:rise .6s .1s ease both}
.chip{flex:1;min-width:160px;padding:13px 18px;border-radius:16px;color:#fff;
  background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.3);backdrop-filter:blur(8px)}
.chip span{display:block;font-size:13px;font-weight:600;color:#d7ecff}
.chip b{font-size:26px;font-weight:800}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:12px;
  margin-bottom:8px;animation:rise .6s .15s ease both}
.dcard{padding:16px 8px;border-radius:18px;text-align:center;border:1px solid rgba(255,255,255,.8);
  background:linear-gradient(160deg,#fbfdff,#d3eafd);box-shadow:0 10px 24px rgba(0,35,82,.2);
  transition:transform .2s}
.dcard:hover{transform:translateY(-4px)}
.dcard .d{font-size:16px;font-weight:800;color:#0f3a66}
.dcard .dt{font-size:12px;color:#5a7a98}
.dcard .ic{font-size:38px;margin:8px 0}
.dcard .tp{font-size:25px;font-weight:800;color:#082f5d}
.dcard .cn{font-size:12.5px;font-weight:600;color:#3a5f84;margin-top:4px}
.dcard.first{background:linear-gradient(160deg,#39aaf7,#0b68cf);border-color:#9bd6ff}
.dcard.first .d,.dcard.first .dt,.dcard.first .tp,.dcard.first .cn{color:#fff}

/* ---------- table ---------- */
.tbl-wrap{border-radius:18px;overflow:hidden;box-shadow:0 12px 28px rgba(0,35,80,.28);
  border:1px solid rgba(255,255,255,.6);animation:rise .6s .2s ease both}
.tbl{width:100%;border-collapse:collapse;background:#f2f8ff;color:#0f2e52;font-size:16px}
.tbl th{background:#0b3f78;color:#fff;text-align:left;padding:16px 20px;font-weight:800}
.tbl td{padding:12px 20px;border-bottom:1px solid #d9e7f2;color:#0f2e52}
.tbl tr:nth-child(even) td{background:#e6f1fb}
.tbl tbody tr:hover td{background:#cfe5fa}
.tbl tr:last-child td{border-bottom:none}
.tbl .t{font-weight:800}
.badge{display:inline-flex;align-items:center;justify-content:center;width:30px;height:30px;
  border-radius:50%;margin-right:12px;background:#c9e3ff;color:#0b3f78;font-weight:800}

.note{margin-top:18px;padding:16px 22px;border-radius:16px;color:#fff;line-height:1.6;
  background:rgba(6,60,125,.6);border:1px solid rgba(255,255,255,.3);
  border-left:5px solid #ffd166;backdrop-filter:blur(8px);animation:rise .6s .25s ease both}
.footer{text-align:center;color:#e1f2ff;padding:28px 0 6px;font-size:14px;line-height:1.9}
</style>""", unsafe_allow_html=True)


# ==========================================
# HELPERS
# ==========================================
@st.cache_resource
def load_models():
    reg = joblib.load("model_reg.pkl")["main"]
    clf = joblib.load("model_clf.pkl")["main"]
    names = joblib.load("features.pkl")["feature_names"]
    return reg, clf, names


def icon(condition):
    c = str(condition).lower()
    for key, emoji in [("thunder", "⛈️"), ("rain", "🌧️"), ("drizzle", "🌧️"), ("snow", "❄️"),
                       ("fog", "🌫️"), ("partly", "⛅"), ("cloud", "☁️"), ("overcast", "☁️"),
                       ("clear", "☀️"), ("wind", "💨"), ("breez", "💨")]:
        if key in c:
            return emoji
    return "🌤️"


def day_card(r):
    label = "Tomorrow" if r.Day == 1 else r.Date.strftime("%a")
    cls = "dcard first" if r.Day == 1 else "dcard"
    return (f"<div class='{cls}'><div class='d'>{label}</div>"
            f"<div class='dt'>{r.Date.strftime('%d %b')}</div>"
            f"<div class='ic'>{icon(r.Condition)}</div>"
            f"<div class='tp'>{r.Temp:.1f}°</div>"
            f"<div class='cn'>{html.escape(r.Condition)}</div></div>")


def forecast(reg, clf, names, start, temp, app_temp, hum, wind, bearing, vis, cloud, pres, past):
    """Recursive 7-day forecast. Only temperature is updated; other inputs stay fixed."""
    history = list(past) + [temp]           # last 7 days + today
    gap = app_temp - temp
    current, day, rows = temp, start, []

    for n in range(1, 8):
        day += timedelta(days=1)
        x = pd.DataFrame([{
            "Temperature (C)": current,
            "Apparent Temperature (C)": current + gap,
            "Humidity": hum,
            "Wind Speed (km/h)": wind,
            "Wind Bearing (degrees)": bearing,
            "Visibility (km)": vis,
            "Loud Cover": cloud,
            "Pressure (millibars)": pres,
            "year": day.year, "month": day.month, "day": day.day, "day_of_week": day.weekday(),
            "temp_lag1": history[-2], "temp_lag2": history[-3], "temp_lag7": history[-8],
            "temp_rolling_mean_3": np.mean(history[-3:]),
            "temp_rolling_mean_7": np.mean(history[-7:]),
        }]).reindex(columns=names)

        current = float(reg.predict(x)[0])
        condition = str(clf.predict(x)[0])
        rows.append({"Day": n, "Date": day, "Temp": current, "Condition": condition})
        history.append(current)

    return pd.DataFrame(rows)


# ==========================================
# HEADER
# ==========================================
st.markdown("<div class='hero'><h1>🌤️ Weather Prediction</h1>"
            "<p>Enter today's weather details to predict the next 7 days</p>"
            "<span class='pill'>⚡ Powered by Machine Learning</span></div>",
            unsafe_allow_html=True)

# ==========================================
# INPUTS
# ==========================================
with st.form("weather_form"):
    st.markdown("<div class='panel-title'>🌡️ Today's Weather</div>", unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    temperature = c1.number_input("Temperature (°C)", value=18.5, step=0.1)
    humidity = c2.number_input("Humidity (%)", 0.0, 100.0, 72.0, 1.0)
    wind_speed = c3.number_input("Wind Speed (km/h)", 0.0, value=14.2, step=0.1)
    cloud_cover = c4.number_input("Cloud Cover (%)", 0.0, 100.0, 60.0, 1.0)
    pressure = c5.number_input("Pressure (hPa)", 0.0, value=1012.0, step=0.1)

    with st.expander("More options"):
        o1, o2, o3, o4 = st.columns(4)
        today = o1.date_input("Today's date", value=date.today())
        apparent = o2.number_input("Apparent Temperature (°C)", value=18.5, step=0.1)
        bearing = o3.number_input("Wind Bearing (°)", 0.0, 360.0, 180.0, 1.0)
        visibility = o4.number_input("Visibility (km)", 0.0, value=10.0, step=0.1)

    st.markdown("<div class='panel-title'>📅 Previous 7 Days' Temperatures (°C)</div>",
                unsafe_allow_html=True)
    defaults = [20.0, 19.0, 18.0, 17.0, 18.0, 19.0, 18.0]
    labels = [f"{d} days ago" for d in range(7, 1, -1)] + ["Yesterday"]
    past = [col.number_input(lbl, value=val, step=0.1, format="%.1f", key=f"past_{i}")
            for i, (col, lbl, val) in enumerate(zip(st.columns(7), labels, defaults))]

    submitted = st.form_submit_button("✨ Predict")

# ==========================================
# RESULTS
# ==========================================
if submitted:
    try:
        reg, clf, names = load_models()
        # Cloud cover is passed to the model's "Loud Cover" feature (as a 0-1 fraction)
        df = forecast(reg, clf, names, today, temperature, apparent, humidity / 100,
                      wind_speed, bearing, visibility, cloud_cover / 100, pressure, past)
    except FileNotFoundError as e:
        st.error(f"Model file not found: {e}. Run train.py first.")
        st.stop()
    except Exception as e:
        st.error(f"Could not generate the forecast: {e}")
        st.stop()

    st.write("")
    left, right = st.columns([3, 2], gap="large")

    # ---- temperature chart (past + forecast) ----
    with left:
        st.markdown("<div class='panel-title'>📈 Temperature Trend</div>", unsafe_allow_html=True)
        past_df = pd.DataFrame({
            "Date": [pd.Timestamp(today - timedelta(days=d)) for d in range(7, -1, -1)],
            "Temp": past + [temperature], "Type": "Past"})
        future_df = pd.DataFrame({
            "Date": [pd.Timestamp(today)] + [pd.Timestamp(d) for d in df["Date"]],
            "Temp": [temperature] + df["Temp"].tolist(), "Type": "Forecast"})
        chart_df = pd.concat([past_df, future_df])

        base = alt.Chart(chart_df).encode(
            x=alt.X("Date:T", title=None, axis=alt.Axis(format="%d %b", labelAngle=0, grid=False)),
            y=alt.Y("Temp:Q", title="Temperature (°C)", scale=alt.Scale(zero=False)),
            color=alt.Color("Type:N", title=None,
                            scale=alt.Scale(domain=["Past", "Forecast"],
                                            range=["#8ee7ff", "#ffd166"])),
        )
        area = base.mark_area(opacity=0.14, line=False)
        line = base.mark_line(point=alt.OverlayMarkDef(filled=True, size=70), strokeWidth=3).encode(
            tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"),
                     alt.Tooltip("Temp:Q", title="Temp (°C)", format=".1f"), "Type:N"])

        chart = (
            alt.layer(area, line)
            .properties(height=300, width="container", background="transparent")
            .configure_axis(labelColor="#fff", titleColor="#fff", gridColor="#fff",
                            gridOpacity=0.18, domainColor="#fff", tickColor="#fff",
                            labelFont="Nunito", titleFont="Nunito")
            .configure_legend(labelColor="#fff", orient="top", labelFont="Nunito")
            .configure_view(stroke=None)
        )
        st.altair_chart(chart, theme=None)

    # ---- tomorrow's prediction ----
    with right:
        first = df.iloc[0]
        st.markdown(
            "<div class='result'><div class='title'>✨ Prediction Result</div>"
            f"<div class='when'>{first['Date'].strftime('%A, %d %b %Y')}</div>"
            "<div class='body'>"
            f"<div class='icon'>{icon(first['Condition'])}</div>"
            "<div>"
            f"<div class='temp'>{first['Temp']:.1f}°C</div>"
            "<div class='label'>Tomorrow's Predicted Temperature</div>"
            f"<div class='cond'>{html.escape(first['Condition'])}</div>"
            "</div></div></div>",
            unsafe_allow_html=True)

    # ---- week at a glance ----
    hi, lo = df.loc[df["Temp"].idxmax()], df.loc[df["Temp"].idxmin()]
    st.markdown("<div class='panel-title'>🗓️ Week at a Glance</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='stats'>"
        f"<div class='chip'><span>🌡️ Average</span><b>{df['Temp'].mean():.1f}°C</b></div>"
        f"<div class='chip'><span>🔺 Highest · {hi['Date'].strftime('%a')}</span><b>{hi['Temp']:.1f}°C</b></div>"
        f"<div class='chip'><span>🔻 Lowest · {lo['Date'].strftime('%a')}</span><b>{lo['Temp']:.1f}°C</b></div>"
        "</div>"
        f"<div class='cards'>{''.join(day_card(r) for r in df.itertuples())}</div>",
        unsafe_allow_html=True)

    # ---- detailed forecast table ----
    st.markdown("<div class='panel-title'>📋 Detailed Forecast</div>", unsafe_allow_html=True)
    rows = "".join(
        f"<tr><td><span class='badge'>{r.Day}</span>Day {r.Day} · {r.Date.strftime('%a, %d %b')}</td>"
        f"<td class='t'>{r.Temp:.2f} °C</td>"
        f"<td>{icon(r.Condition)} &nbsp;{html.escape(r.Condition)}</td></tr>"
        for r in df.itertuples()
    )
    st.markdown(
        "<div class='tbl-wrap'><table class='tbl'><thead><tr>"
        "<th>📅 Day</th><th>🌡️ Temperature (°C)</th><th>⛅ Weather Condition</th>"
        f"</tr></thead><tbody>{rows}</tbody></table></div>",
        unsafe_allow_html=True)

    st.markdown(
        "<div class='note'>💡 <b>Forecasting assumption:</b> temperature predictions are updated "
        "day by day. Other weather measurements are kept at their entered values throughout the "
        "seven-day forecast because future measurements are not available.</div>",
        unsafe_allow_html=True)

st.markdown("<div class='footer'>🌤️ Weather Prediction AI<br>"
            "Made by <b>Muskan Akasha &amp; Sumair Ahmed</b> · Powered by Machine Learning</div>",
            unsafe_allow_html=True)

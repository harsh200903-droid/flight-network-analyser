from pathlib import Path
import json

import lightgbm as lgb
import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Global Flight Network and Delay Analyser", layout="wide")
DATA = Path(__file__).parent / "data"

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
CARRIERS = {"AA": "American", "AS": "Alaska", "B6": "JetBlue", "DL": "Delta", "F9": "Frontier",
            "G4": "Allegiant", "HA": "Hawaiian", "NK": "Spirit", "UA": "United",
            "WN": "Southwest", "9E": "Endeavor Air", "MQ": "Envoy Air", "OH": "PSA Airlines",
            "OO": "SkyWest", "YX": "Republic Airways", "YV": "Mesa", "QX": "Horizon Air",
            "ZW": "Air Wisconsin", "G7": "GoJet", "C5": "CommuteAir"}
MEASURES = {
    "betweenness": "How much of the network's shortest-path traffic passes through the airport (bridges).",
    "degree": "Number of direct connections, inbound plus outbound.",
    "pagerank": "Connections, weighted by how important the connected airports are.",
    "closeness": "How few hops it takes to reach every other airport (connected core only).",
}


@st.cache_data
def load_tables():
    air = pd.read_csv(DATA / "airports.csv").set_index("iata")
    lookup = pd.read_csv(DATA / "route_lookup.csv")
    res = pd.read_csv(DATA / "resilience_results.csv")
    mod = pd.read_csv(DATA / "model_results.csv")
    return air, lookup, res, mod


@st.cache_resource
def load_model():
    meta = json.loads((DATA / "model_meta.json").read_text())
    return lgb.Booster(model_file=str(DATA / "lgbm_with_network.txt")), meta


@st.cache_resource
def load_graphs():
    edges = pd.read_csv(DATA / "edges.csv")
    iata = pd.read_csv(DATA / "airports.csv")["iata"]
    G = nx.from_pandas_edgelist(edges, "src", "dst", create_using=nx.DiGraph)
    Gu = G.to_undirected()
    Gu.add_nodes_from(iata)
    return G, Gu


air, lookup, res, mod = load_tables()


def label(code):
    return f"{code} · {air.loc[code, 'name']}" if code in air.index else code


def predict(rows):
    booster, meta = load_model()
    X = pd.DataFrame(rows)
    for c in ["Reporting_Airline", "Origin", "Dest"]:
        X[c] = pd.Categorical(X[c], categories=meta["categories"][c])
    for side, col in [("o", "Origin"), ("d", "Dest")]:
        for m in ["degree", "pagerank", "betweenness"]:
            X[f"{side}_{m}"] = X[col].astype(str).map(air[f"pct_{m}"]).astype("float32")
    return booster.predict(X[meta["features"]])


def page_network():
    st.title("Global airline network")
    st.caption(f"{len(air):,} airports sized by number of routes. Source: OpenFlights.")
    colour_by = st.radio("Colour by", ["Community", "Betweenness"], horizontal=True)
    d = air.reset_index()
    d["size"] = d["degree"]
    hover = {"iata": True, "country": True, "degree": True,
             "size": False, "lat": False, "lon": False}
    if colour_by == "Community":
        d["community"] = d["community"].astype(str)
        fig = px.scatter_geo(d, lat="lat", lon="lon", color="community", size="size",
                             hover_name="name", hover_data=hover,
                             projection="natural earth", size_max=16, opacity=0.7)
    else:
        fig = px.scatter_geo(d, lat="lat", lon="lon", color="betweenness", size="size",
                             hover_name="name", hover_data=hover,
                             projection="natural earth", size_max=16, opacity=0.7,
                             color_continuous_scale="Viridis")
    G, _ = load_graphs()
    options = ["—"] + air.sort_values("degree", ascending=False).index.tolist()
    origin = st.selectbox("Show direct routes from an airport", options,
                          format_func=lambda c: "None" if c == "—" else label(c))
    if origin != "—":
        dests = [x for x in G.successors(origin) if x in air.index]
        lons, lats = [], []
        for x in dests:
            lons += [air.at[origin, "lon"], air.at[x, "lon"], None]
            lats += [air.at[origin, "lat"], air.at[x, "lat"], None]
        fig.add_trace(go.Scattergeo(lon=lons, lat=lats, mode="lines",
                                    line=dict(width=0.7, color="rgba(214,39,40,0.5)"),
                                    hoverinfo="skip", showlegend=False))
        st.caption(f"{origin} has direct routes to {len(dests)} airports.")
    fig.update_layout(height=650, margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig)


def page_hubs():
    st.title("Hub explorer")
    measure = st.selectbox("Importance measure", list(MEASURES))
    st.caption(MEASURES[measure])
    country = st.selectbox("Country", ["All"] + sorted(air["country"].dropna().unique()))
    n = st.slider("Airports to show", 5, 50, 15)
    d = air if country == "All" else air[air["country"] == country]
    top = d.sort_values(measure, ascending=False).head(n).reset_index()
    fig = px.bar(top.iloc[::-1], x=measure, y="iata", orientation="h",
                 hover_data=["name", "country"])
    fig.update_layout(height=max(350, 24 * n), yaxis_title=None)
    st.plotly_chart(fig)
    st.dataframe(top[["iata", "name", "country", "degree", "betweenness", "pagerank", "closeness"]]
                 .round(4), hide_index=True)


def page_resilience():
    st.title("Resilience simulator")
    st.write("Remove the most important airports (ranked by betweenness) and see how much "
             "of the network stays connected, compared with removing airports at random.")
    _, Gu = load_graphs()
    N0 = Gu.number_of_nodes()
    n = st.slider("Top hubs removed", 0, 500, 50, step=10)
    order = air.sort_values("betweenness", ascending=False).index.tolist()
    H = Gu.copy()
    H.remove_nodes_from(order[:n])
    lcc = max((len(c) for c in nx.connected_components(H)), default=0) / N0 * 100
    rnd = float(np.interp(n, res["removed"], res["random_mean"]))
    c1, c2, c3 = st.columns(3)
    c1.metric("Still connected: targeted removal", f"{lcc:.1f}%")
    c2.metric("Still connected: random removal", f"{rnd:.1f}%")
    c3.metric("Extra damage from targeting", f"{rnd - lcc:.1f} pts")

    fig = go.Figure()
    fig.add_scatter(x=res["removed"], y=res["random_mean"], name="Random (mean of 100 runs)")
    fig.add_scatter(x=res["removed"], y=res["targeted_degree"], name="Targeted: top degree")
    fig.add_scatter(x=res["removed"], y=res["targeted_betweenness"], name="Targeted: top betweenness")
    fig.add_vline(x=n, line_dash="dash", line_color="grey")
    fig.update_layout(xaxis_title="Airports removed",
                      yaxis_title="Largest connected component (% of airports)", height=420)
    st.plotly_chart(fig)

    m = air.reset_index()
    m["status"] = np.where(m["iata"].isin(order[:n]), "Removed", "Remaining")
    fig2 = px.scatter_geo(m, lat="lat", lon="lon", color="status", hover_name="name",
                          color_discrete_map={"Removed": "#d62728", "Remaining": "#9aa5b1"},
                          projection="natural earth")
    fig2.update_layout(height=450, margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig2)
    st.caption("This measures connectivity only. It ignores rerouting, airport capacity and recovery time.")


def page_risk():
    st.title("Delay-risk calculator")
    st.write("Estimates the chance that a US domestic flight arrives 15 or more minutes late, "
             "using only information known before departure.")
    origins = sorted(lookup["Origin"].unique())
    c1, c2, c3 = st.columns(3)
    o = c1.selectbox("Origin", origins,
                     index=origins.index("ATL") if "ATL" in origins else 0, format_func=label)
    dests = sorted(lookup.loc[lookup["Origin"] == o, "Dest"].unique())
    d = c2.selectbox("Destination", dests, format_func=label)
    route = lookup[(lookup["Origin"] == o) & (lookup["Dest"] == d)].sort_values("flights", ascending=False)
    carrier = c3.selectbox("Airline", route["Reporting_Airline"].tolist(),
                           format_func=lambda c: f"{CARRIERS.get(c, c)} ({c})")
    c4, c5, c6 = st.columns(3)
    month = c4.selectbox("Month", list(range(1, 13)), format_func=lambda m: MONTHS[m - 1])
    dow = c5.selectbox("Day of week", list(range(1, 8)), format_func=lambda i: DAYS[i - 1])
    hour = c6.slider("Scheduled departure hour (local, 24h)", 0, 23, 9)

    r = route[route["Reporting_Airline"] == carrier].iloc[0]
    base = dict(Reporting_Airline=carrier, Origin=o, Dest=d, Month=month, DayOfWeek=dow,
                dep_hour=hour, Distance=float(r["distance"]), CRSElapsedTime=float(r["sched_minutes"]))
    p = float(predict([base])[0])
    test_rate = float(mod.loc[mod["model"] == "Naive baseline", "PR_AUC"].iloc[0])

    m1, m2, m3 = st.columns(3)
    m1.metric("Estimated chance of a 15+ min late arrival", f"{p * 100:.0f}%")
    m2.metric("This route and airline, 2023-24 history", f"{r['late_rate'] * 100:.0f}%")
    m3.metric("Average US flight, test period", f"{test_rate * 100:.0f}%")
    st.caption(f"Route history is based on {int(r['flights']):,} flights. Distance "
               f"({r['distance']:.0f} mi) and scheduled time ({r['sched_minutes']:.0f} min) are typical values for this route.")

    ph = predict([dict(base, dep_hour=h) for h in range(24)])
    fig = px.line(x=list(range(24)), y=ph * 100, markers=True,
                  labels={"x": "Scheduled departure hour", "y": "Estimated late chance (%)"},
                  title="Same flight at different departure times")
    fig.update_layout(height=380)
    st.plotly_chart(fig)
    st.info("This is a planning-time estimate from schedule information only. It does not use "
            "live weather, air-traffic control or the aircraft's earlier flights, so it cannot "
            "predict a specific flight's delay.")


def page_about():
    st.title("About this project")
    st.write("Two analyses on open data: a global airline network graph (OpenFlights) and a "
             "delay-risk model trained on US domestic flights (BTS On-Time Performance, 2023-24).")
    st.subheader("Delay model results (held-out Oct-Dec 2024)")
    st.dataframe(mod.round(4), hide_index=True)
    for title, fname in [("Delay patterns", "delay_patterns.png"), ("Model curves", "model_curves.png"),
                         ("Feature importance", "feature_importance.png"),
                         ("Network resilience", "resilience_curves.png")]:
        path = DATA / "figures" / fname
        if path.exists():
            st.subheader(title)
            st.image(str(path))
    st.subheader("Limitations")
    st.markdown(
        "- The network is global, but delay data covers US domestic flights only.\n"
        "- OpenFlights route data is older than the flight data and has no frequency or capacity.\n"
        "- The model uses schedule information only, so predictive power is modest.\n"
        "- Resilience results are topological and ignore rerouting and airport capacity.")


PAGES = {"Network map": page_network, "Hub explorer": page_hubs,
         "Resilience simulator": page_resilience, "Delay-risk calculator": page_risk,
         "About the project": page_about}
choice = st.sidebar.radio("Page", list(PAGES))
st.sidebar.caption("Global Flight Network and Delay Analyser")
PAGES[choice]()
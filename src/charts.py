"""Pembuat grafik Plotly: gaya sederhana, hover berformat jelas (tanpa angka pecahan aneh)."""
import plotly.express as px
import plotly.graph_objects as go

from . import geo as G

from . import palette as P
from . import views as V

FONT = "Inter, system-ui, -apple-system, 'Segoe UI', Roboto, Arial, sans-serif"
CFG_FMT_INT = "%{y:,.0f}"
AXIS, GRIDLINE = "#94A3B8", "#E2E8F0"      # garis sumbu & garis kisi


def base(fig, height=300, legend=True):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=34 if legend else 10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12, color=P.MUTED), hovermode="closest", hoverdistance=40,
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=P.LINE, font=dict(family=FONT, size=12, color=P.INK)),
        showlegend=legend, legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=12)))
    # sumbu horizontal & vertikal: garis, tick, dan label cukup gelap; automargin mencegah label terpotong
    fig.update_xaxes(showgrid=False, zeroline=False, showline=True, linecolor=AXIS, linewidth=1.2, ticks="outside",
                     tickcolor=AXIS, ticklen=4, tickfont=dict(size=12, color=P.MUTED), automargin=True)
    fig.update_yaxes(gridcolor=GRIDLINE, zeroline=False, showline=True, linecolor=AXIS, linewidth=1.2, ticks="outside",
                     tickcolor=AXIS, ticklen=4, tickfont=dict(size=12, color=P.MUTED), automargin=True)
    return fig


def _rgba(hex_color, a):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def trend_chart(df, monthly, height=300):
    """df: kolom waktu, 'Fire Alert', 'High Confidence'."""
    x = list(df["waktu"])
    labels = [V.fmt_month(t, full=False) if monthly else V.fmt_date(t) for t in x]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=df["Fire Alert"], mode="lines", name="Fire alert", customdata=labels,
                             line=dict(color=P.FIRE, width=2.2), fill="tozeroy", fillcolor=P.FIRE_SOFT,
                             hovertemplate="<b>%{customdata}</b><br>Fire alert: " + CFG_FMT_INT + "<extra></extra>"))
    fig.add_trace(go.Scatter(x=x, y=df["High Confidence"], mode="lines", name="High confidence", customdata=labels,
                             line=dict(color=P.HIGH, width=2.2),
                             hovertemplate="<b>%{customdata}</b><br>High confidence: " + CFG_FMT_INT + "<extra></extra>"))
    tv, tt = V.month_ticks(x) if monthly else V.day_ticks(x)
    base(fig, height)
    fig.update_xaxes(tickmode="array", tickvals=tv, ticktext=tt)
    fig.update_yaxes(tickformat=",.0f", rangemode="tozero")
    return fig


def top_bars(df, height=300):
    """df: kolom 'Kab/Kota', 'Fire Alert', 'High Confidence' (3 baris)."""
    fig = go.Figure()
    for col, name, color in [("Fire Alert", "Fire alert", P.FIRE), ("High Confidence", "High confidence", P.HIGH)]:
        fig.add_trace(go.Bar(x=df["Kab/Kota"], y=df[col], name=name, marker_color=color, text=df[col],
                             texttemplate="%{y:,.0f}", textposition="outside", cliponaxis=False,
                             hovertemplate="<b>%{x}</b><br>" + name + ": " + CFG_FMT_INT + "<extra></extra>"))
    base(fig, height)
    fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08)
    fig.update_yaxes(tickformat=".2s", rangemode="tozero")
    return fig


def tcl_histogram(ys, height=300):
    """ys: kolom tahun, 'Total TCL', 'TCL akibat wildfire' (hektar). Tinggi batang = total TCL; segmen merah = akibat wildfire."""
    x = list(ys["tahun"])
    other = (ys["Total TCL"] - ys["TCL akibat wildfire"]).clip(lower=0)
    cd = list(zip(ys["Total TCL"], ys["TCL akibat wildfire"]))
    tpl = "<b>%{x:d}</b><br>Total TCL: %{customdata[0]:,.0f} ha<br>Akibat wildfire: %{customdata[1]:,.0f} ha<extra></extra>"
    fig = go.Figure()
    fig.add_trace(go.Bar(x=x, y=other, name="Penyebab lain", marker_color=P.TCL, customdata=cd, hovertemplate=tpl))
    fig.add_trace(go.Bar(x=x, y=ys["TCL akibat wildfire"], name="Akibat wildfire", marker_color=P.TCL_FIRE, customdata=cd, hovertemplate=tpl))
    base(fig, height)
    fig.update_layout(barmode="stack", bargap=0.2)
    fig.update_xaxes(tick0=2001, dtick=4, tickformat="d")
    fig.update_yaxes(tickformat=".2s", rangemode="tozero")
    return fig


def wildfire_bars(df, height=300):
    """df: kolom 'Kab/Kota', 'tree_cover_loss' (ha)."""
    fig = go.Figure(go.Bar(x=df["Kab/Kota"], y=df["tree_cover_loss"], marker_color=P.TCL_FIRE,
                           text=[V.fmt_ha(v) for v in df["tree_cover_loss"]], textposition="outside", cliponaxis=False,
                           hovertemplate="<b>%{x}</b><br>TCL wildfire: %{y:,.0f} ha<extra></extra>"))
    base(fig, height, legend=False)
    fig.update_layout(bargap=0.45)
    fig.update_yaxes(tickformat=",.0f", rangemode="tozero")
    return fig


def donut(dr, height=240):
    """dr: kolom driver, tree_cover_loss. Persen hanya pada irisan >= 8%; selebihnya muncul saat kursor diarahkan."""
    total = float(dr["tree_cover_loss"].sum())
    pct = [v / total * 100 for v in dr["tree_cover_loss"]]
    colors = [P.driver_color(n, i) for i, n in enumerate(dr["driver"])]
    fig = go.Figure(go.Pie(labels=list(dr["driver"]), values=list(dr["tree_cover_loss"]), hole=0.62, sort=False,
                           direction="clockwise", marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
                           text=[f"{p:.0f}%" if p >= 8 else "" for p in pct], textinfo="text", textposition="inside",
                           insidetextorientation="horizontal", textfont=dict(size=12, color="#FFFFFF"),
                           hovertemplate="<b>%{label}</b><br>%{value:,.0f} ha (%{percent})<extra></extra>", showlegend=False))
    base(fig, height, legend=False)
    fig.update_layout(margin=dict(l=4, r=4, t=4, b=4))
    fig.add_annotation(text=f"<b>{V.fmt_ha(total)}</b>", x=0.5, y=0.53, showarrow=False, font=dict(size=20, color=P.INK, family=FONT))
    fig.add_annotation(text="total", x=0.5, y=0.43, showarrow=False, font=dict(size=11, color=P.MUTED, family=FONT))
    return fig, colors


def hist_forecast(hist, fc, specs, height=300, legend=True):
    """Histori (garis tegas) + prakiraan (garis putus-putus bertanda) + latar tipis pada periode prakiraan.
    hist/fc: DataFrame berkolom 'bulan' dan kolom data. specs: [(kolom, nama, warna, template_nilai), ...]
    template_nilai contoh: '%{y:,.0f}' atau '%{y:.1f} °C'."""
    fig = go.Figure()
    hx, fx = list(hist["bulan"]), list(fc["bulan"])
    hl = [V.fmt_month(t, full=False) for t in hx]
    fl = [V.fmt_month(t, full=False) for t in fx]
    for col, name, color, tpl in specs:
        fig.add_trace(go.Scatter(x=hx, y=hist[col], mode="lines", name=f"{name} (aktual)", customdata=hl,
                                 line=dict(color=color, width=2.2),
                                 hovertemplate="<b>%{customdata}</b> · aktual<br>" + name + ": " + tpl + "<extra></extra>"))
        if len(hx) and len(fx):
            fig.add_trace(go.Scatter(x=[hx[-1], fx[0]], y=[hist[col].iloc[-1], fc[col].iloc[0]], mode="lines",
                                     line=dict(color=color, width=1.6, dash="dot"), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=fx, y=fc[col], mode="lines+markers", name=f"{name} (prakiraan)", customdata=fl,
                                 line=dict(color=color, width=2.4, dash="dash"),
                                 marker=dict(size=8, color="#FFFFFF", line=dict(color=color, width=2)),
                                 hovertemplate="<b>%{customdata}</b> · prakiraan<br>" + name + ": " + tpl + "<extra></extra>"))
    if len(fx):
        fig.add_vrect(x0=hx[-1] if len(hx) else fx[0], x1=fx[-1], fillcolor="#94A3B8", opacity=0.12, line_width=0, layer="below")
    base(fig, height, legend=legend)
    tv, tt = V.month_ticks(hx + fx, max_ticks=7)
    fig.update_xaxes(tickmode="array", tickvals=tv, ticktext=tt)
    return fig


def rank_bars(names, scores, height=300):
    """Batang horizontal peringkat (teratas di atas); peringkat 1 diberi warna lebih pekat."""
    colors = [P.RANK_TOP] + [P.RANK_REST] * (len(names) - 1)
    fig = go.Figure(go.Bar(x=scores, y=names, orientation="h", marker_color=colors, text=[f"{s:.3f}" for s in scores],
                           textposition="outside", cliponaxis=False,
                           hovertemplate="<b>%{y}</b><br>Skor SAW: %{x:.3f}<extra></extra>"))
    base(fig, height, legend=False)
    fig.update_layout(bargap=0.35, margin=dict(l=4, r=40, t=6, b=4))
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)", tickfont=dict(size=12, color=P.INK))
    fig.update_xaxes(range=[0, max(scores) * 1.18] if len(scores) else None, showgrid=False, showticklabels=False)
    return fig


def stacked_top(df, height=300):
    """df: 'Kab/Kota', 'Fire Alert' (total), 'High Confidence'. Tinggi batang = total fire alert; segmen gelap = high confidence."""
    other = (df["Fire Alert"] - df["High Confidence"]).clip(lower=0)
    cd = list(zip(df["Fire Alert"], df["High Confidence"]))
    tpl = "<b>%{x}</b><br>Fire alert: %{customdata[0]:,.0f}<br>High confidence: %{customdata[1]:,.0f}<extra></extra>"
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df["Kab/Kota"], y=other, name="Low & nominal", marker_color=P.FIRE, customdata=cd, hovertemplate=tpl))
    fig.add_trace(go.Bar(x=df["Kab/Kota"], y=df["High Confidence"], name="High confidence", marker_color=P.HIGH, customdata=cd, hovertemplate=tpl))
    fig.add_trace(go.Scatter(x=df["Kab/Kota"], y=df["Fire Alert"], mode="text", text=[V.fmt_int(v) for v in df["Fire Alert"]],
                             textposition="top center", showlegend=False, hoverinfo="skip"))
    base(fig, height)
    fig.update_layout(barmode="stack", bargap=0.45)
    fig.update_yaxes(tickformat=".2s", rangemode="tozero")
    return fig


def heatmap(pv, height=300):
    """pv: matriks tahun x bulan(1..12) fire alert (NaN = belum ada data)."""
    fig = go.Figure(go.Heatmap(
        z=pv.values, x=V.BULAN_SHORT, y=[str(int(t)) for t in pv.index], xgap=2, ygap=2, hoverongaps=False,
        colorscale=[[0, "#FFF4E0"], [0.2, "#FDD49E"], [0.45, "#FC8D59"], [0.7, "#D7301F"], [1, "#7F0000"]],
        colorbar=dict(thickness=10, len=0.85, outlinewidth=0, tickformat=".2s", tickfont=dict(size=10, color=P.FAINT)),
        hovertemplate="<b>%{x} %{y}</b><br>Fire alert: %{z:,.0f}<extra></extra>"))
    base(fig, height, legend=False)
    fig.update_yaxes(autorange="reversed", type="category", gridcolor="rgba(0,0,0,0)")
    return fig


def backtest_chart(bt, name, color, tpl, height=300):
    """bt: kolom bulan, aktual, prediksi (6 bulan uji). tpl: format nilai, mis. '%{y:,.0f}' atau '%{y:.1f} °C'."""
    x = list(bt["bulan"])
    lab = [V.fmt_month(t, full=False) for t in x]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=bt["aktual"], mode="lines+markers", name="Aktual", customdata=lab,
                             line=dict(color=P.INK, width=2.4), marker=dict(size=7),
                             hovertemplate="<b>%{customdata}</b><br>Aktual: " + tpl + "<extra></extra>"))
    fig.add_trace(go.Scatter(x=x, y=bt["prediksi"], mode="lines+markers", name="Prediksi", customdata=lab,
                             line=dict(color=color, width=2.4, dash="dash"),
                             marker=dict(size=8, color="#FFFFFF", line=dict(color=color, width=2)),
                             hovertemplate="<b>%{customdata}</b><br>Prediksi: " + tpl + "<extra></extra>"))
    base(fig, height)
    fig.update_xaxes(tickmode="array", tickvals=x, ticktext=[V.fmt_month(t, full=False)[:3] + " '" + str(t.year)[2:] for t in x])
    return fig


def choropleth(df, geojson, height=520):
    """df: id_wilayah, kota, fire, high, temperature, rainfall, humidity. Peta warna per kab/kota menurut prakiraan fire alert."""
    b = G.bounds(geojson)
    span = max(b[2] - b[0], b[3] - b[1])
    fig = px.choropleth_map(
        df, geojson=geojson, locations="id_wilayah", featureidkey="properties.id_wilayah", color="fire",
        color_continuous_scale=["#FFF4E0", "#FDD49E", "#FC8D59", "#D7301F", "#7F0000"], hover_name="kota",
        hover_data={"id_wilayah": False, "fire": ":,.0f", "high": ":,.0f", "temperature": ":.1f", "rainfall": ":.1f", "humidity": ":.1f"},
        labels={"fire": "Fire alert", "high": "High confidence", "temperature": "Suhu (°C)",
                "rainfall": "Hujan (mm/hari)", "humidity": "Kelembaban (%)"},
        center={"lat": (b[1] + b[3]) / 2, "lon": (b[0] + b[2]) / 2}, zoom=V.zoom_for(span), map_style="carto-positron",
        opacity=0.82, height=height)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0),
                      coloraxis_colorbar=dict(title="Fire alert", thickness=12, len=0.6, tickformat=".2s"))
    return fig

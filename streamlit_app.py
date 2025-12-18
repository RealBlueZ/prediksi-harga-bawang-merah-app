import streamlit as st
import pandas as pd
import numpy as np
from datetime import timedelta, date

from prediction import build_model_from_csv, predict_specific_date, create_time_series_features
from prediction import predict_on_historical, yearly_metrics

st.set_page_config(page_title="Bawang Merah Dashboard", layout="wide")

# Center the title
st.markdown(
    "<h1 style='text-align: center;font-size:40px'> PREDIKSI HARGA BAWANG MERAH</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<p style='text-align:center; font-size:24px;'>" \
    "Pilih tanggal yang di ingin di prediksikan. Kemudian klik tombol 'Prediksi' untuk melihat prediksi harga.</p>",
    unsafe_allow_html=True
)


@st.cache_resource
def load_model(csv_path: str = "bawang_merah_bappebti.csv"):
    model, feature_columns, df_ts = build_model_from_csv(csv_path)
    return model, feature_columns, df_ts


try:
    model, feature_columns, df_ts = load_model()
except FileNotFoundError:
    st.error("File 'bawang_merah_bappebti.csv' tidak ditemukan di folder kerja. Pastikan file ada.")
    st.stop()
except Exception as e:
    st.error(f"Gagal memuat/melatih model: {e}")
    st.stop()


min_date = df_ts.index.min().date()
max_date = df_ts.index.max().date()

# Calendar date picker for user (calendar widget)
# allow selection at least through 2026; if dataset goes beyond 2026 use that
max_allowed = max(max_date, date(2026, 12, 31))

# Styled label above the date picker so we can control appearance
st.markdown(
    "<div style='font-size:18px;'>Pilih tanggal:</div>",
    unsafe_allow_html=True,
)
# (Model metrics are computed and shown when the user requests a prediction)
# Use an empty label for the widget itself (we render the styled label above)
selected_date = st.date_input("", value=max_date, min_value=min_date, max_value=max_allowed)

if selected_date > max_date:
    st.info(
        "Anda memilih tanggal di luar data historis; nilai untuk tanggal tersebut akan diprediksi oleh model."
    )   

if st.button("Prediksi"):
    # `selected_date` is a python `date` object; convert to pandas Timestamp
    try:
        target_date = pd.to_datetime(selected_date)
    except Exception:
        st.error("Tanggal tidak valid. Pilih dari kalender.")
        target_date = None

    if target_date is not None:
        # call prediction function from prediction.py
        try:
            pred_price, is_actual = predict_specific_date(model, df_ts, feature_columns, target_date)
        except Exception as e:
            st.error(f"Gagal membuat prediksi: {e}")
            pred_price = None
            is_actual = False

        if pred_price is None:
            st.warning("Tidak dapat menentukan harga untuk tanggal tersebut (mungkin tanggal sudah lewat data terakhir).")
        else:
            label = "Harga aktual" if is_actual else "Harga prediksi"
            st.metric(label, f"Rp {pred_price:,.0f}")

            # compute predictions (or actuals) for the 7 days prior to the target date
            end_date = (target_date - pd.Timedelta(days=1)).date()
            start_date = (target_date - pd.Timedelta(days=7)).date()

            rows = []
            cur_date = pd.to_datetime(start_date)
            while cur_date.date() <= end_date:
                try:
                    val, is_act = predict_specific_date(model, df_ts, feature_columns, cur_date)
                except Exception:
                    val, is_act = None, False

                rows.append({
                    "date": cur_date,
                    "price": float(val) if (val is not None) else np.nan,
                    "is_actual": bool(is_act),
                })
                cur_date = cur_date + pd.Timedelta(days=1)

            df_plot = pd.DataFrame(rows)
            if df_plot['price'].isna().all():
                st.warning("Tidak ada data/prediksi untuk 7 hari sebelumnya.")
            else:
                df_plot = df_plot.set_index('date')
                # line chart of prices
                st.line_chart(df_plot['price'], use_container_width=True)

                # show table with indication which points were actual vs predicted
                with st.expander("Tabel 7 hari sebelumnya (actual vs predicted)"):
                    df_show = df_plot.reset_index()
                    df_show['Tanggal'] = df_show['date'].dt.strftime('%Y-%m-%d')
                    df_show['Harga'] = df_show['price'].apply(lambda x: f"Rp {x:,.0f}" if not pd.isna(x) else "-")
                    df_show['Status'] = df_show['is_actual'].apply(lambda x: 'actual' if x else 'predicted')
                    st.dataframe(df_show[['Tanggal','Harga','Status']])

                avg = df_plot['price'].mean()
                st.write(f"Rata-rata 7 hari sebelumnya (actual+predicted): Rp {avg:,.0f}")

st.markdown("---")

# Display error
st.subheader("RMSE : Rp7676.32242 (Kemungkinan Error pada Prediksi Harga)")

st.markdown("---")
st.sidebar.markdown(f"Data tersedia dari **{min_date}** sampai **{max_date}**")

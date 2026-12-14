# surabaya_housing_valuation

Aplikasi web interaktif berbasis Streamlit untuk valuasi dan analisis harga pasar rumah residensial di Kota Surabaya.

## Berkas Deployment

- `app.py` - Aplikasi web multi-halaman Streamlit (Tentang Aplikasi, Wawasan Pasar Surabaya, Simulasi What-If, dan Prediksi Harga Rumah).
- `artifacts/surabaya_house_price_model.joblib` - Pipeline model terlatih untuk estimasi harga rumah Surabaya.
- `artifacts/model_metadata.json` - Metadata fitur, opsi kategori terurut, statistik kecamatan, dan ringkasan performa model.
- `requirements.txt` - Daftar dependensi paket Python untuk Streamlit Community Cloud.
- `.streamlit/config.toml` - Konfigurasi dasar Streamlit.

## Menjalankan Secara Lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter
from scipy.interpolate import griddata, NearestNDInterpolator
import io
import base64

# Konfigurasi Halaman
st.set_page_config(page_title="Analisis Data Magnetik 2D", layout="wide")

# --- JUDUL & INTRO ---
st.title("Pengolahan Data Magnetik 2D")
st.markdown("""
Aplikasi ini melakukan pemisahan anomali **Regional** dan **Residual** dari data magnetik.
Mendukung proses **Gridding** dari data acak (scatter) menjadi data grid teratur.
""")

# --- FUNGSI GENERATOR DATA (Untuk Dummy) ---
def get_dummy_dataframe(grid_size=50):
    """Membuat data dummy untuk demonstrasi jika tidak ada data yang diupload."""
    x = np.linspace(0, 1000, grid_size)
    y = np.linspace(0, 1000, grid_size)
    X, Y = np.meshgrid(x, y)

    # Buat anomali
    regional = 0.05 * X + 0.02 * Y + 45000
    r = np.sqrt((X - 500)**2 + (Y - 500)**2 + 50**2)
    residual = 5000 * (50 / r)**3
    noise = np.random.normal(0, 1, (grid_size, grid_size))
    total = regional + residual + noise

    # Flatten & Random Sampling untuk simulasi data lapangan acak
    df = pd.DataFrame({
        'x': X.flatten(),
        'y': Y.flatten(),
        't_obs': total.flatten()
    })
    # Ambil sampel acak (80% data) agar terlihat seperti data scatter
    return df.sample(frac=0.8).reset_index(drop=True)

# --- FUNGSI TREND SURFACE ---
def polyfit2d(x, y, z, order=1):
    """Fungsi untuk menghitung anomali regional menggunakan metode Trend Surface."""
    x = x.flatten()
    y = y.flatten()
    z = z.flatten()
    
    # Filter NaN sebelum fitting
    mask = ~np.isnan(z)
    x, y, z = x[mask], y[mask], z[mask]
    
    if order == 1:
        A = np.c_[np.ones(x.shape), x, y]
    elif order == 2:
        A = np.c_[np.ones(x.shape), x, y, x**2, x*y, y**2]
    else:
        st.error("Orde polinomial hanya support 1 atau 2")
        return lambda xi, yi: xi * 0
    
    try:
        C, _, _, _ = np.linalg.lstsq(A, z, rcond=None)
    except Exception as e:
        st.error(f"Error dalam fitting: {e}")
        return lambda xi, yi: xi * 0
    
    # Return fungsi lambda untuk menghitung nilai prediksi
    if order == 1:
        return lambda xi, yi: C[0] + C[1]*xi + C[2]*yi
    elif order == 2:
        return lambda xi, yi: C[0] + C[1]*xi + C[2]*yi + C[3]*xi**2 + C[4]*xi*yi + C[5]*yi**2

# --- FUNGSI UNTUK MENYIMPAN PLOT ---
def get_image_download_link(fig, filename="plot.png", text="Download Plot"):
    """Generate download link for matplotlib figure."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches='tight')
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode()
    href = f'<a href="data:image/png;base64,{b64}" download="{filename}">{text}</a>'
    return href

# --- SIDEBAR: UPLOAD DATA ---
st.sidebar.header("Input Data")

upload_option = st.sidebar.radio(
    "Sumber Data:",
    ["Gunakan Data Dummy", "Upload File Excel"]
)

df_input = None

if upload_option == "Gunakan Data Dummy":
    if st.sidebar.button("Generate Data Dummy"):
        df_input = get_dummy_dataframe(grid_size=50)
        st.session_state.df_input = df_input
    elif 'df_input' in st.session_state:
        df_input = st.session_state.df_input
else:
    uploaded_file = st.sidebar.file_uploader(
        "Upload file Excel", 
        type=['xlsx', 'xls'],
        help="File harus memiliki kolom: x, y, t_obs"
    )
    
    if uploaded_file is not None:
        try:
            df_input = pd.read_excel(uploaded_file)
            # Validasi kolom
            required_cols = ['x', 'y', 't_obs']
            if all(col in df_input.columns for col in required_cols):
                st.sidebar.success("File berhasil dibaca!")
                st.session_state.df_input = df_input
            else:
                st.sidebar.error(f"File harus memiliki kolom: {required_cols}")
                df_input = None
        except Exception as e:
            st.sidebar.error(f"Error membaca file: {e}")
    elif 'df_input' in st.session_state:
        df_input = st.session_state.df_input

# --- SIDEBAR: PARAMETER GRIMMING ---
st.sidebar.markdown("---")
st.sidebar.subheader("Parameter Gridding")

if df_input is not None:
    # 1. Tentukan Batas Area
    x_min, x_max = df_input['x'].min(), df_input['x'].max()
    y_min, y_max = df_input['y'].min(), df_input['y'].max()
    
    st.sidebar.text(f"Range X: {x_min:.1f} - {x_max:.1f} m")
    st.sidebar.text(f"Range Y: {y_min:.1f} - {y_max:.1f} m")
    
    # 2. Input Ukuran Sel (cell size)
    default_cell = (x_max - x_min) / 50  # Default 50 grid points
    cell_size = st.sidebar.number_input(
        "Ukuran Sel (meter)",
        min_value=1.0,
        max_value=(x_max - x_min) / 5,
        value=float(default_cell),
        step=1.0,
        help="Semakin kecil nilai, resolusi peta semakin tinggi tapi komputasi lebih berat."
    )
    
    # 3. Metode Interpolasi
    interp_method = st.sidebar.selectbox(
        "Metode Interpolasi",
        ['linear', 'cubic', 'nearest'],
        index=0,
        help="'linear': standar, 'cubic': lebih halus, 'nearest': kotak-kotak."
    )
    
    # 4. Pengaturan Visualisasi (CHALLENGE)
    st.sidebar.markdown("---")
    st.sidebar.subheader("Pengaturan Visualisasi")
    
    # Pilihan colormap
    cmap_options = ['jet', 'viridis', 'plasma', 'inferno', 'magma', 'coolwarm', 'seismic', 'rainbow']
    selected_cmap = st.sidebar.selectbox("Pilih Colormap", cmap_options, index=0)
    
    # Mode scaling
    scale_mode = st.sidebar.radio("Mode Scaling", ["Auto", "Manual"])
    
    vmin = None
    vmax = None
    
    if scale_mode == "Manual":
        # Dapatkan range data untuk referensi
        data_min = df_input['t_obs'].min()
        data_max = df_input['t_obs'].max()
        data_range = data_max - data_min
        
        vmin = st.sidebar.number_input("vmin", value=float(data_min), step=float(data_range/100))
        vmax = st.sidebar.number_input("vmax", value=float(data_max), step=float(data_range/100))
    
    # Opsi tambahan
    st.sidebar.markdown("---")
    st.sidebar.subheader("Opsi Tambahan")
    
    reverse_y = st.sidebar.checkbox("Balik Sumbu Y", value=False)
    show_grid = st.sidebar.checkbox("Tampilkan Grid", value=True)
    
    # --- PROSES GRIMMING (INTERPOLASI) ---
    with st.spinner("Melakukan interpolasi data..."):
        # Buang data dengan NaN
        df_clean = df_input.dropna(subset=['x', 'y', 't_obs'])
        
        # Buat grid berdasarkan cell_size
        xi = np.arange(x_min, x_max + cell_size, cell_size)
        yi = np.arange(y_min, y_max + cell_size, cell_size)
        X, Y = np.meshgrid(xi, yi)
        
        # Interpolasi data scatter ke grid
        try:
            T_obs = griddata(
                (df_clean['x'].values, df_clean['y'].values),
                df_clean['t_obs'].values,
                (X, Y),
                method=interp_method
            )
        except Exception as e:
            st.error(f"Error dalam interpolasi: {e}")
            T_obs = None
    
    if T_obs is not None:
        # --- VISUALISASI HASIL GRIMMING ---
        st.subheader("1. Visualisasi Data")
        tab1, tab2 = st.tabs(['Peta Kontur (Gridded)', "Sebaran Titik Data (Scatter)"])
        
        with tab1:
            col_a, col_b = st.columns([3, 1])
            with col_a:
                fig1, ax1 = plt.subplots(figsize=(10, 6))
                
                # Plot kontur
                if scale_mode == "Manual" and vmin is not None and vmax is not None:
                    c1 = ax1.contourf(X, Y, T_obs, levels=25, cmap=selected_cmap, 
                                     vmin=vmin, vmax=vmax)
                else:
                    c1 = ax1.contourf(X, Y, T_obs, levels=25, cmap=selected_cmap)
                
                # Plot titik data asli
                c2 = ax1.scatter(df_input['x'], df_input['y'], c='k', s=5, alpha=0.3, 
                               label='Titik Observasi')
                
                ax1.set_title(f"Total Magnetic Intensity (Grid Spacing: {cell_size:.1f} m)")
                ax1.set_xlabel('Easting (x) [m]')
                ax1.set_ylabel('Northing (y) [m]')
                ax1.legend(loc='upper right')
                ax1.set_aspect('equal')
                if show_grid:
                    ax1.grid(True, alpha=0.3)
                if reverse_y:
                    ax1.invert_yaxis()
                
                fig1.colorbar(c1, ax=ax1, label='nT')
                st.pyplot(fig1)
                
                # Download link untuk plot
                st.markdown(get_image_download_link(fig1, "data_observasi.png", "Download Plot Observasi"), 
                          unsafe_allow_html=True)
            
            with col_b:
                st.info("""
                **Informasi:**
                - Peta ini menunjukkan hasil interpolasi data titik menjadi grid.
                - Area putih (jika ada) menunjukkan tidak ada data di sekitar titik tersebut.
                - Gridding membantu visualisasi dan analisis data spasial.
                """)
        
        with tab2:
            fig_scatter, ax_scatter = plt.subplots(figsize=(8, 6))
            
            # Scatter plot data asli
            scatter = ax_scatter.scatter(df_input['x'], df_input['y'], 
                                       c=df_input['t_obs'], cmap=selected_cmap, s=20)
            
            ax_scatter.set_title("Posisi Titik Pengukuran Asli")
            ax_scatter.set_xlabel('Easting (x) [m]')
            ax_scatter.set_ylabel('Northing (y) [m]')
            ax_scatter.set_aspect('equal')
            if show_grid:
                ax_scatter.grid(True, alpha=0.3)
            if reverse_y:
                ax_scatter.invert_yaxis()
            
            fig_scatter.colorbar(scatter, ax=ax_scatter, label='nT')
            st.pyplot(fig_scatter)
            
            # Download link untuk plot
            st.markdown(get_image_download_link(fig_scatter, "data_scatter.png", "Download Plot Scatter"), 
                      unsafe_allow_html=True)
        
        st.divider()
        
        # --- PENGOLAHAN (REGIONAL - RESIDUAL) ---
        st.subheader("2. Pemisahan Regional-Residual")
        
        # Isi NaN dengan nearest value agar filter tidak rusak
        mask_nan = np.isnan(T_obs)
        if np.any(mask_nan):
            # Interpolasi ulang hanya bagian NaN dengan nearest untuk proses filter
            mask_valid = ~mask_nan
            xx_valid, yy_valid = X[mask_valid], Y[mask_valid]
            zz_valid = T_obs[mask_valid]
            interp_nn = NearestNDInterpolator(list(zip(xx_valid.flatten(), yy_valid.flatten())), 
                                            zz_valid.flatten())
            T_filled = interp_nn(X, Y)
        else:
            T_filled = T_obs
        
        # Pilih metode
        method = st.selectbox(
            "Metode Pemisahan:",
            ["2D Moving Average", "Trend Surface Analysis"],
            index=0
        )
        
        Calculated_Regional = np.zeros_like(T_obs)
        
        if method == "2D Moving Average":
            window_pts = st.slider("Ukuran Window (Grid Points)", 3, 51, 9, step=2)
            st.caption(f"Ukuran fisik window = {window_pts * cell_size:.1f} meter")
            Calculated_Regional = uniform_filter(T_filled, size=window_pts, mode='nearest')
        
        elif method == "Trend Surface Analysis":
            poly_order = st.radio("Orde Polinomial:", [1, 2], horizontal=True)
            poly_func = polyfit2d(X, Y, T_obs, order=poly_order)
            Calculated_Regional = poly_func(X, Y)
        
        Calculated_Residual = T_obs - Calculated_Regional
        
        # --- TAMPILAN HASIL ---
        st.subheader("3. Hasil Pemisahan")
        
        col_reg, col_res = st.columns(2)
        
        with col_reg:
            st.markdown("### Anomali Regional (Trend)")
            fig2, ax2 = plt.subplots(figsize=(6, 5))
            
            if scale_mode == "Manual" and vmin is not None and vmax is not None:
                c3 = ax2.contourf(X, Y, Calculated_Regional, levels=20, 
                                cmap=selected_cmap, vmin=vmin, vmax=vmax)
            else:
                c3 = ax2.contourf(X, Y, Calculated_Regional, levels=20, 
                                cmap=selected_cmap)
            
            ax2.set_title("Regional Anomaly")
            ax2.set_xlabel('Easting (x) [m]')
            ax2.set_ylabel('Northing (y) [m]')
            ax2.set_aspect('equal')
            if show_grid:
                ax2.grid(True, alpha=0.3)
            if reverse_y:
                ax2.invert_yaxis()
            
            fig2.colorbar(c3, ax=ax2, label='nT')
            st.pyplot(fig2)
            
            # Download link
            st.markdown(get_image_download_link(fig2, "anomali_regional.png", "Download Plot Regional"), 
                      unsafe_allow_html=True)
        
        with col_res:
            st.markdown("### Anomali Residual (Target)")
            fig3, ax3 = plt.subplots(figsize=(6, 5))
            
            # Hitung limit untuk residual (abaikan NaN)
            valid_res = Calculated_Residual[~np.isnan(Calculated_Residual)]
            if len(valid_res) > 0:
                limit = np.percentile(np.abs(valid_res), 98)
            else:
                limit = 100
            
            # Gunakan colormap seismic untuk residual (baik untuk nilai negatif dan positif)
            c4 = ax3.contourf(X, Y, Calculated_Residual, levels=20, 
                            cmap='seismic', vmin=-limit, vmax=limit)
            
            ax3.set_title("Residual Anomaly")
            ax3.set_xlabel('Easting (x) [m]')
            ax3.set_ylabel('Northing (y) [m]')
            ax3.set_aspect('equal')
            if show_grid:
                ax3.grid(True, alpha=0.3)
            if reverse_y:
                ax3.invert_yaxis()
            
            fig3.colorbar(c4, ax=ax3, label='nT')
            st.pyplot(fig3)
            
            # Download link
            st.markdown(get_image_download_link(fig3, "anomali_residual.png", "Download Plot Residual"), 
                      unsafe_allow_html=True)
        
        # --- INFO STATISTIK ---
        st.divider()
        st.subheader("4. Statistik Data")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Jumlah Data Titik", len(df_input))
            st.metric("Range X", f"{x_max - x_min:.1f} m")
        
        with col2:
            if 't_obs' in df_input.columns:
                st.metric("Nilai Min (T_obs)", f"{df_input['t_obs'].min():.2f} nT")
                st.metric("Nilai Max (T_obs)", f"{df_input['t_obs'].max():.2f} nT")
        
        with col3:
            if 't_obs' in df_input.columns:
                st.metric("Rata-rata (T_obs)", f"{df_input['t_obs'].mean():.2f} nT")
                st.metric("Std Dev (T_obs)", f"{df_input['t_obs'].std():.2f} nT")
        
        # Tabel data sampel
        with st.expander("Lihat Data (Sampel)"):
            st.dataframe(df_input.head(10))
            
            # Opsi download data
            csv = df_input.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Download Data sebagai CSV",
                data=csv,
                file_name="data_magnetik.csv",
                mime="text/csv"
            )
    
    else:
        st.warning("Tidak dapat melakukan interpolasi. Periksa data Anda.")
else:
    st.info("Silakan pilih sumber data di sidebar dan generate data dummy atau upload file Excel.")

# --- FOOTER ---
st.divider()
st.markdown("""
---
**Aplikasi Analisis Data Magnetik 2D**  
Dikembangkan untuk Studi Kasus Week 14 - Implementasi Library Streamlit  
*Disusun oleh: Asido Saputra Sigalingging, Nugroho Prasetyo, Putu Pradnya Andika*
""")
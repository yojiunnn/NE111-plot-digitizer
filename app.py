import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw
from streamlit_image_coordinates import streamlit_image_coordinates

st.set_page_config(page_title="NE111 Plot Digitizer", layout="wide")
st.title("📊 NE111 Plot Digitizer Web App")

DATASET_COLORS = [
    "#FF0000", "#0066FF", "#00AA00", "#FF8800", 
    "#9900CC", "#00AAAA", "#FF00AA", "#884400"
]

if "datasets" not in st.session_state:
    st.session_state.datasets = {"Dataset 1": []}

if "calibration" not in st.session_state:
    st.session_state.calibration = {
        "origin": None,
        "x_max": None,
        "y_max": None,
    }

if "temp_point" not in st.session_state:
    st.session_state.temp_point = None

if "last_click" not in st.session_state:
    st.session_state.last_click = None


def snap_to_nearest_line(image_rgb, click_x, click_y, search_radius=12):
    img_array = np.array(image_rgb)
    h, w, _ = img_array.shape
    x_min = max(0, int(click_x - search_radius))
    x_max = min(w, int(click_x + search_radius + 1))
    y_min = max(0, int(click_y - search_radius))
    y_max = min(h, int(click_y + search_radius + 1))

    roi = img_array[y_min:y_max, x_min:x_max]
    if roi.size == 0:
        return int(click_x), int(click_y)

    gray_roi = np.mean(roi, axis=2)
    if (np.max(gray_roi) - np.min(gray_roi)) > 30:
        min_idx = np.argmin(gray_roi)
        local_y, local_x = np.unravel_index(min_idx, gray_roi.shape)
        return int(x_min + local_x), int(y_min + local_y)

    return int(click_x), int(click_y)


# --- Sidebar Setup ---
st.sidebar.header("1. Upload & Display Settings")
uploaded_file = st.sidebar.file_uploader(
    "Upload Chart Image", type=["png", "jpg", "jpeg", "gif", "tiff"]
)

if uploaded_file is not None:
    raw_image = Image.open(uploaded_file).convert("RGB")
    orig_w, orig_h = raw_image.size

    zoom_percent = st.sidebar.slider("🔍 Image Zoom (%)", 50, 250, 100, 10)
    scale_factor = zoom_percent / 100.0
    display_w = int(orig_w * scale_factor)

    enable_snap = st.sidebar.checkbox("🧲 Enable Snap-to-Line", value=True)
    snap_radius = st.sidebar.slider("Snap Search Radius (px)", 5, 30, 12)

    st.sidebar.markdown("---")
    st.sidebar.header("2. Axis & Scale Setup")
    
    # Fully flexible general numeric inputs for any X and Y axes
    x_label = st.sidebar.text_input("X-axis Label", value="x-label")
    x_min_val = st.sidebar.number_input("Origin X Value (e.g., 2011 or 0)", value=0.0, format="%.4f")
    x_max_val = st.sidebar.number_input("X-axis Reference Value (e.g., 2014 or 10)", value=10.0, format="%.4f")

    y_label = st.sidebar.text_input("Y-axis Label", value="y-label")
    y_min_val = st.sidebar.number_input("Origin Y Value (Bottom baseline)", value=0.0, format="%.4f")
    y_max_val = st.sidebar.number_input("Y-axis Reference Value (Top tick)", value=100.0, format="%.4f")

    axis_type = st.sidebar.selectbox(
        "Axis Scale Type", 
        [
            "Linear", 
            "Logarithmic (Log-Log)", 
            "Semi-log Y (Linear X, Log Y)",
            "Semi-log X (Log X, Linear Y)"
        ]
    )

    st.sidebar.markdown("---")
    st.sidebar.header("3. Calibration Mode")
    cal_mode = st.sidebar.radio(
        "Current Action:",
        [
            "1. Set Origin (Bottom-Left / Min X & Min Y)",
            "2. Set X Reference (Bottom-Right / Max X)",
            "3. Set Y Reference (Top-Left / Max Y)",
            "4. Capture Data Points",
        ],
    )

    c_orig = st.session_state.calibration["origin"]
    c_x = st.session_state.calibration["x_max"]
    c_y = st.session_state.calibration["y_max"]

    if st.sidebar.button("Reset Calibration"):
        st.session_state.calibration = {"origin": None, "x_max": None, "y_max": None}
        st.session_state.temp_point = None
        st.session_state.last_click = None
        st.rerun()

    # --- Coordinate Conversion Logic ---
    def pixel_to_value(px, py):
        orig = c_orig
        x_pt = c_x
        y_pt = c_y
        if not orig or not x_pt or not y_pt:
            return px, py

        O = np.array(orig, dtype=float)
        X = np.array(x_pt, dtype=float)
        Y = np.array(y_pt, dtype=float)
        P = np.array([px, py], dtype=float)

        v_x = X - O
        v_y = Y - O
        v_p = P - O

        A = np.column_stack((v_x, v_y))
        if np.linalg.det(A) == 0:
            return px, py

        ratio_x, ratio_y = np.linalg.solve(A, v_p)

        # X Value Conversion (Linear or Logarithmic)
        if axis_type in ["Logarithmic (Log-Log)", "Semi-log X (Log X, Linear Y)"]:
            log_xmin = np.log10(max(x_min_val, 1e-12))
            log_xmax = np.log10(max(x_max_val, 1e-12))
            val_x = 10 ** (log_xmin + ratio_x * (log_xmax - log_xmin))
        else:
            val_x = x_min_val + ratio_x * (x_max_val - x_min_val)

        # Y Value Conversion (Linear or Logarithmic)
        if axis_type in ["Logarithmic (Log-Log)", "Semi-log Y (Linear X, Log Y)"]:
            log_ymin = np.log10(max(y_min_val, 1e-12))
            log_ymax = np.log10(max(y_max_val, 1e-12))
            val_y = 10 ** (log_ymin + ratio_y * (log_ymax - log_ymin))
        else:
            val_y = y_min_val + ratio_y * (y_max_val - y_min_val)

        return round(float(val_x), 4), round(float(val_y), 4)

    def value_to_pixel(vx, vy):
        orig = c_orig
        x_pt = c_x
        y_pt = c_y
        if not orig or not x_pt or not y_pt:
            return int(vx), int(vy)

        O = np.array(orig, dtype=float)
        X = np.array(x_pt, dtype=float)
        Y = np.array(y_pt, dtype=float)

        if axis_type in ["Logarithmic (Log-Log)", "Semi-log X (Log X, Linear Y)"]:
            log_xmin = np.log10(max(x_min_val, 1e-12))
            log_xmax = np.log10(max(x_max_val, 1e-12))
            denom_x = log_xmax - log_xmin
            ratio_x = (np.log10(max(vx, 1e-12)) - log_xmin) / denom_x if denom_x != 0 else 0.0
        else:
            denom_x = x_max_val - x_min_val
            ratio_x = (vx - x_min_val) / denom_x if denom_x != 0 else 0.0

        if axis_type in ["Logarithmic (Log-Log)", "Semi-log Y (Linear X, Log Y)"]:
            log_ymin = np.log10(max(y_min_val, 1e-12))
            log_ymax = np.log10(max(y_max_val, 1e-12))
            denom_y = log_ymax - log_ymin
            ratio_y = (np.log10(max(vy, 1e-12)) - log_ymin) / denom_y if denom_y != 0 else 0.0
        else:
            denom_y = y_max_val - y_min_val
            ratio_y = (vy - y_min_val) / denom_y if denom_y != 0 else 0.0

        P = O + ratio_x * (X - O) + ratio_y * (Y - O)
        return int(round(P[0])), int(round(P[1]))

    # --- Draw Markers ---
    annotated_img = raw_image.copy()
    draw = ImageDraw.Draw(annotated_img)
    marker_r = max(4, int(5 / scale_factor))

    if c_orig:
        draw.ellipse([c_orig[0]-marker_r, c_orig[1]-marker_r, c_orig[0]+marker_r, c_orig[1]+marker_r], fill="black", outline="yellow", width=2)
    if c_x:
        draw.ellipse([c_x[0]-marker_r, c_x[1]-marker_r, c_x[0]+marker_r, c_x[1]+marker_r], fill="black", outline="cyan", width=2)
    if c_y:
        draw.ellipse([c_y[0]-marker_r, c_y[1]-marker_r, c_y[0]+marker_r, c_y[1]+marker_r], fill="black", outline="lime", width=2)

    for idx, (ds_name, pts) in enumerate(st.session_state.datasets.items()):
        color = DATASET_COLORS[idx % len(DATASET_COLORS)]
        for px, py in pts:
            draw.ellipse([px-marker_r, py-marker_r, px+marker_r, py+marker_r], fill=color, outline="white", width=1)

    if st.session_state.temp_point is not None:
        tpx, tpy = st.session_state.temp_point
        draw.ellipse([tpx-marker_r-3, tpy-marker_r-3, tpx+marker_r+3, tpy+marker_r+3], outline="#FF00FF", width=2)

    # --- Layout ---
    col_img, col_ctrl = st.columns([3, 2])

    with col_img:
        st.subheader("Interactive Chart")
        st.caption(f"Active Mode: **{cal_mode}**")
        clicked = streamlit_image_coordinates(annotated_img, width=display_w, key="plot_canvas")

        if clicked is not None and clicked != st.session_state.last_click:
            st.session_state.last_click = clicked
            raw_px = int(round(clicked["x"] / scale_factor))
            raw_py = int(round(clicked["y"] / scale_factor))

            if cal_mode == "1. Set Origin (Bottom-Left / Min X & Min Y)":
                st.session_state.calibration["origin"] = (raw_px, raw_py)
                st.rerun()
            elif cal_mode == "2. Set X Reference (Bottom-Right / Max X)":
                st.session_state.calibration["x_max"] = (raw_px, raw_py)
                st.rerun()
            elif cal_mode == "3. Set Y Reference (Top-Left / Max Y)":
                st.session_state.calibration["y_max"] = (raw_px, raw_py)
                st.rerun()
            else:
                if not (c_orig and c_x and c_y):
                    st.warning("⚠️ Please complete the 3-step calibration in the sidebar first!")
                else:
                    if enable_snap:
                        snapped_px, snapped_py = snap_to_nearest_line(raw_image, raw_px, raw_py, snap_radius)
                    else:
                        snapped_px, snapped_py = raw_px, raw_py
                    st.session_state.temp_point = (snapped_px, snapped_py)
                    st.rerun()

    with col_ctrl:
        st.subheader("Dataset & Controls")
        ds_names = list(st.session_state.datasets.keys())
        active_ds = st.selectbox("Active Dataset", ds_names)

        c1, c2 = st.columns(2)
        with c1:
            if st.button("➕ Add New Dataset", use_container_width=True):
                new_name = f"Dataset {len(st.session_state.datasets) + 1}"
                st.session_state.datasets[new_name] = []
                st.rerun()
        with c2:
            if st.button("🗑️ Delete Dataset", use_container_width=True) and len(st.session_state.datasets) > 1:
                del st.session_state.datasets[active_ds]
                st.rerun()

        if st.session_state.temp_point is not None:
            tpx, tpy = st.session_state.temp_point
            vx, vy = pixel_to_value(tpx, tpy)
            st.success(f"🎯 Selected Point -> Value: X = **{vx}**, Y = **{vy}**")
            b_save, b_disc = st.columns(2)
            with b_save:
                if st.button("💾 Save Point", use_container_width=True):
                    st.session_state.datasets[active_ds].append((tpx, tpy))
                    st.session_state.temp_point = None
                    st.rerun()
            with b_disc:
                if st.button("❌ Discard", use_container_width=True):
                    st.session_state.temp_point = None
                    st.rerun()

        if st.button("↩️ Undo Last Point"):
            if st.session_state.datasets[active_ds]:
                st.session_state.datasets[active_ds].pop()
                st.rerun()

        st.markdown("---")
        st.subheader("📋 Data Table")
        active_pixels = st.session_state.datasets[active_ds]
        table_rows = [{x_label: pixel_to_value(px, py)[0], y_label: pixel_to_value(px, py)[1]} for px, py in active_pixels]
        
        df_active = pd.DataFrame(table_rows, columns=[x_label, y_label])
        edited_df = st.data_editor(df_active, num_rows="dynamic", use_container_width=True, key=f"editor_{active_ds}")

        # CSV Export
        def build_project_csv():
            ds_list = list(st.session_state.datasets.keys())
            converted_datasets, max_rows = {}, 0
            for name in ds_list:
                pts_val = [pixel_to_value(px, py) for px, py in st.session_state.datasets[name]]
                converted_datasets[name] = pts_val
                max_rows = max(max_rows, len(pts_val))

            lines = []
            row1 = []
            for name in ds_list:
                row1.extend([name, ""])
            lines.append(",".join(row1))

            row2 = []
            for _ in ds_list:
                row2.extend([x_label, y_label])
            lines.append(",".join(row2))

            for r in range(max_rows):
                row_vals = []
                for name in ds_list:
                    pts = converted_datasets[name]
                    if r < len(pts):
                        row_vals.extend([str(pts[r][0]), str(pts[r][1])])
                    else:
                        row_vals.extend(["", ""])
                lines.append(",".join(row_vals))
            return "\n".join(lines)

        st.download_button("📥 Download CSV File", data=build_project_csv(), file_name="digitized_plot_data.csv", mime="text/csv", use_container_width=True)

else:
    st.info("👈 Please upload a chart image in the left sidebar to begin.")
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import io
from PIL import Image

st.set_page_config(
    page_title="QM Phú Thọ - Chấm Thi Trắc Nghiệm",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #f0f2f6;
        padding: 6px;
        border-radius: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 45px;
        border-radius: 8px;
        font-weight: 600;
        flex: 1;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1976D2 !important;
        color: white !important;
    }
    .qm-card {
        background: white;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #1976D2;
        box-shadow: 0 2px 5px rgba(0,0,0,0.08);
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

if "answer_keys" not in st.session_state:
    st.session_state.answer_keys = {
        "0101": {
            "P1": {i: ["A", "B", "C", "D"][i % 4] for i in range(1, 41)},
            "P2": {i: "ĐSĐS" for i in range(1, 9)},
            "P3": {1: "-1,5", 2: "12,5", 3: "0,75", 4: "2026", 5: "-12", 6: "100"}
        }
    }
if "graded_results" not in st.session_state:
    st.session_state.graded_results = []
if "scoring_cfg" not in st.session_state:
    st.session_state.scoring_cfg = {
        "p1_point": 0.1,
        "p2_1": 0.1,
        "p2_2": 0.25,
        "p2_3": 0.5,
        "p2_4": 1.0,
        "p3_point": 0.5
    }

def preprocess_camscanner(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    dilated = cv2.dilate(gray, np.ones((7, 7), np.uint8))
    bg = cv2.medianBlur(dilated, 21)
    diff = 255 - cv2.absdiff(gray, bg)
    norm = cv2.normalize(diff, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    return norm

def detect_and_warp_sheet(image_bgr):
    h, w = image_bgr.shape[:2]
    target_w = 1200
    scale = target_w / float(w)
    img_resized = cv2.resize(image_bgr, (target_w, int(h * scale)))
    
    clean_gray = preprocess_camscanner(img_resized)
    _, thresh = cv2.threshold(clean_gray, 160, 255, cv2.THRESH_BINARY_INV)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    markers = []
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 150 < area < 3500:
            x, y, cw, ch = cv2.boundingRect(cnt)
            aspect_ratio = cw / float(ch)
            if 0.75 <= aspect_ratio <= 1.25:
                hull_area = cv2.contourArea(cv2.convexHull(cnt))
                solidity = area / float(hull_area) if hull_area > 0 else 0
                if solidity > 0.85:
                    markers.append((x + cw // 2, y + ch // 2, x, y, cw, ch))
                    
    if len(markers) < 4:
        return None, False, f"Chỉ tìm thấy {len(markers)} ô vuông định vị (Cần đủ 4 góc phiếu)."

    pts = np.array([[m[0], m[1]] for m in markers], dtype="float32")
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    
    src_pts = np.array([tl, tr, br, bl], dtype="float32")
    W_WARP, H_WARP = 1000, 1400
    dst_pts = np.array([
        [40, 40],
        [W_WARP - 40, 40],
        [W_WARP - 40, H_WARP - 40],
        [40, H_WARP - 40]
    ], dtype="float32")
    
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(img_resized, M, (W_WARP, H_WARP))
    return warped, True, "Căn chỉnh khung phiếu thành công!"

def read_bubble_grid(thresh_roi, rows, cols, threshold_ratio=0.42):
    rh, rw = thresh_roi.shape
    cell_h = rh / float(rows)
    cell_w = rw / float(cols)
    filled_matrix = np.zeros((rows, cols), dtype=int)
    
    for r in range(rows):
        for c in range(cols):
            y1 = int(r * cell_h + cell_h * 0.2)
            y2 = int((r + 1) * cell_h - cell_h * 0.2)
            x1 = int(c * cell_w + cell_w * 0.2)
            x2 = int((c + 1) * cell_w - cell_w * 0.2)
            cell = thresh_roi[y1:y2, x1:x2]
            if cell.size > 0:
                fill_ratio = cv2.countNonZero(cell) / float(cell.size)
                if fill_ratio >= threshold_ratio:
                    filled_matrix[r, c] = 1
    return filled_matrix

def grade_phu_tho_sheet(warped_img, answer_keys, cfg):
    annotated = warped_img.copy()
    clean_gray = preprocess_camscanner(warped_img)
    _, thresh = cv2.threshold(clean_gray, 145, 255, cv2.THRESH_BINARY_INV)
    
    sbd_roi = thresh[125:345, 605:795]
    sbd_mat = read_bubble_grid(sbd_roi, rows=10, cols=8)
    sbd_str = ""
    for c in range(8):
        ones = np.where(sbd_mat[:, c] == 1)[0]
        sbd_str += str(ones[0]) if len(ones) == 1 else "?"
        
    made_roi = thresh[125:345, 825:925]
    made_mat = read_bubble_grid(made_roi, rows=10, cols=4)
    made_str = ""
    for c in range(4):
        ones = np.where(made_mat[:, c] == 1)[0]
        made_str += str(ones[0]) if len(ones) == 1 else "?"
        
    key = answer_keys.get(made_str, list(answer_keys.values())[0])
    made_warning = "" if made_str in answer_keys else f"(Không tìm thấy mã đề {made_str}, đang chấm tạm theo mã {list(answer_keys.keys())[0]})"

    p1_score = 0.0
    p1_correct = 0
    p1_details = {}
    opts = ["A", "B", "C", "D"]
    
    p1_blocks_x = [(105, 245), (325, 465), (545, 685), (765, 905)]
    y_p1_top, y_p1_bot = 425, 680
    
    for b_idx, (bx1, bx2) in enumerate(p1_blocks_x):
        block_roi = thresh[y_p1_top:y_p1_bot, bx1:bx2]
        mat = read_bubble_grid(block_roi, rows=10, cols=4)
        cell_h = (y_p1_bot - y_p1_top) / 10.0
        cell_w = (bx2 - bx1) / 4.0
        
        for r in range(10):
            q_num = b_idx * 10 + r + 1
            correct_opt = key["P1"].get(q_num, "A")
            correct_idx = opts.index(correct_opt)
            chosen_indices = np.where(mat[r, :] == 1)[0]
            
            cy = int(y_p1_top + (r + 0.5) * cell_h)
            cx_correct = int(bx1 + (correct_idx + 0.5) * cell_w)
            
            if len(chosen_indices) == 1:
                chosen_idx = chosen_indices[0]
                chosen_opt = opts[chosen_idx]
                cx_chosen = int(bx1 + (chosen_idx + 0.5) * cell_w)
                if chosen_opt == correct_opt:
                    p1_correct += 1
                    p1_score += cfg["p1_point"]
                    cv2.circle(annotated, (cx_chosen, cy), 10, (0, 200, 0), 3)
                else:
                    cv2.circle(annotated, (cx_chosen, cy), 10, (0, 0, 255), 3)
                    cv2.circle(annotated, (cx_correct, cy), 10, (0, 215, 255), 2)
                p1_details[q_num] = (chosen_opt, correct_opt, chosen_opt == correct_opt)
            else:
                cv2.circle(annotated, (cx_correct, cy), 10, (0, 215, 255), 2)
                p1_details[q_num] = ("Trống/Lỗi", correct_opt, False)

    p2_score = 0.0
    p2_details = {}
    p2_cols_x = [
        (105, 165), (210, 270), (315, 375), (420, 480),
        (525, 585), (630, 690), (735, 795), (840, 900)
    ]
    y_p2_top, y_p2_bot = 765, 875
    
    for q_idx, (qx1, qx2) in enumerate(p2_cols_x):
        q_num = q_idx + 1
        q_roi = thresh[y_p2_top:y_p2_bot, qx1:qx2]
        mat = read_bubble_grid(q_roi, rows=4, cols=2)
        cell_h = (y_p2_bot - y_p2_top) / 4.0
        cell_w = (qx2 - qx1) / 2.0
        
        correct_str = key["P2"].get(q_num, "ĐSĐS")
        sub_correct_cnt = 0
        sub_ans_list = []
        
        for r in range(4):
            c_ans = correct_str[r]
            c_idx = 0 if c_ans == "Đ" else 1
            chosen = np.where(mat[r, :] == 1)[0]
            cy = int(y_p2_top + (r + 0.5) * cell_h)
            cx_correct = int(qx1 + (c_idx + 0.5) * cell_w)
            
            if len(chosen) == 1:
                u_idx = chosen[0]
                u_ans = "Đ" if u_idx == 0 else "S"
                cx_u = int(qx1 + (u_idx + 0.5) * cell_w)
                if u_ans == c_ans:
                    sub_correct_cnt += 1
                    cv2.circle(annotated, (cx_u, cy), 9, (0, 200, 0), 2)
                else:
                    cv2.circle(annotated, (cx_u, cy), 9, (0, 0, 255), 2)
                    cv2.circle(annotated, (cx_correct, cy), 9, (0, 215, 255), 2)
                sub_ans_list.append(u_ans)
            else:
                cv2.circle(annotated, (cx_correct, cy), 9, (0, 215, 255), 2)
                sub_ans_list.append("-")
                
        if sub_correct_cnt == 1: p2_score += cfg["p2_1"]
        elif sub_correct_cnt == 2: p2_score += cfg["p2_2"]
        elif sub_correct_cnt == 3: p2_score += cfg["p2_3"]
        elif sub_correct_cnt == 4: p2_score += cfg["p2_4"]
        p2_details[q_num] = ("".join(sub_ans_list), correct_str, sub_correct_cnt)

    p3_score = 0.0
    p3_details = {}
    p3_cols_x = [
        (90, 200), (235, 345), (380, 490),
        (525, 635), (670, 780), (815, 925)
    ]
    y_p3_top, y_p3_bot = 955, 1320
    row_chars = ["-", ",", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
    
    for q_idx, (qx1, qx2) in enumerate(p3_cols_x):
        q_num = q_idx + 1
        q_roi = thresh[y_p3_top:y_p3_bot, qx1:qx2]
        mat = read_bubble_grid(q_roi, rows=12, cols=4)
        cell_h = (y_p3_bot - y_p3_top) / 12.0
        cell_w = (qx2 - qx1) / 4.0
        
        ans_chars = []
        valid_seq = True
        for c in range(4):
            ones = np.where(mat[:, c] == 1)[0]
            if len(ones) == 1:
                if not valid_seq:
                    break
                ch = row_chars[ones[0]]
                ans_chars.append(ch)
                cy = int(y_p3_top + (ones[0] + 0.5) * cell_h)
                cx = int(qx1 + (c + 0.5) * cell_w)
                cv2.circle(annotated, (cx, cy), 9, (255, 140, 0), 2)
            elif len(ones) == 0:
                valid_seq = False
            else:
                ans_chars.append("?")
                
        user_val = "".join(ans_chars)
        correct_val = str(key["P3"].get(q_num, "")).strip()
        is_right = (user_val == correct_val and user_val != "")
        if is_right:
            p3_score += cfg["p3_point"]
            cv2.rectangle(annotated, (qx1, y_p3_top - 10), (qx2, y_p3_bot + 10), (0, 200, 0), 3)
        else:
            cv2.rectangle(annotated, (qx1, y_p3_top - 10), (qx2, y_p3_bot + 10), (0, 0, 255), 2)
        p3_details[q_num] = (user_val, correct_val, is_right)

    total_score = round(p1_score + p2_score + p3_score, 2)
    
    cv2.rectangle(annotated, (40, 20), (580, 105), (255, 255, 255), -1)
    cv2.rectangle(annotated, (40, 20), (580, 105), (25, 118, 210), 3)
    cv2.putText(annotated, f"SBD: {sbd_str} | Ma de: {made_str}", (55, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2)
    cv2.putText(annotated, f"TONG DIEM: {total_score} (P1:{p1_score:.2f} P2:{p2_score:.2f} P3:{p3_score:.2f})",
                (55, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 220), 2)

    return {
        "SBD": sbd_str,
        "MaDe": made_str,
        "CanhBao": made_warning,
        "DiemP1": round(p1_score, 2),
        "SoCauDungP1": p1_correct,
        "DiemP2": round(p2_score, 2),
        "DiemP3": round(p3_score, 2),
        "TongDiem": total_score,
        "AnnotatedImg": annotated,
        "P1_Detail": p1_details,
        "P2_Detail": p2_details,
        "P3_Detail": p3_details
    }

st.title("📱 QM Phú Thọ - Chấm Thi Trắc Nghiệm")
st.caption("Chuẩn mẫu phiếu Sở GDĐT Phú Thọ (40 câu Phần I • 8 câu Đúng/Sai • 6 câu Trả lời ngắn)")

tab1, tab2, tab3, tab4 = st.tabs([
    "1️⃣ Đáp án & Thang điểm",
    "2️⃣ Quét phiếu (Camera)",
    "3️⃣ Bài đã chấm",
    "4️⃣ Thống kê & Excel"
])

with tab1:
    st.subheader("⚙️ Cấu hình thang điểm")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.session_state.scoring_cfg["p1_point"] = st.number_input(
            "Điểm mỗi câu Phần I (40 câu)", value=st.session_state.scoring_cfg["p1_point"], step=0.05
        )
    with c2:
        st.session_state.scoring_cfg["p2_4"] = st.number_input(
            "Điểm tối đa mỗi câu Phần II (4 ý đúng)", value=st.session_state.scoring_cfg["p2_4"], step=0.25
        )
    with c3:
        st.session_state.scoring_cfg["p3_point"] = st.number_input(
            "Điểm mỗi câu Phần III (6 câu)", value=st.session_state.scoring_cfg["p3_point"], step=0.25
        )

    st.divider()
    st.subheader("🔑 Quản lý Đáp án theo Mã đề")
    
    col_md1, col_md2 = st.columns([1, 2])
    with col_md1:
        selected_md = st.selectbox("Chọn Mã đề (4 chữ số)", list(st.session_state.answer_keys.keys()))
    with col_md2:
        new_md = st.text_input("Thêm mã đề mới (VD: 0102)", max_chars=4)
        if st.button("➕ Tạo mã đề") and len(new_md) == 4 and new_md.isdigit():
            st.session_state.answer_keys[new_md] = {
                "P1": {i: "A" for i in range(1, 41)},
                "P2": {i: "ĐĐĐĐ" for i in range(1, 9)},
                "P3": {i: "0" for i in range(1, 7)}
            }
            st.rerun()

    with st.expander("⚡ Nhập nhanh đáp án bằng chuỗi (Copy/Paste)", expanded=True):
        cur_key = st.session_state.answer_keys[selected_md]
        p1_str_default = "".join([cur_key["P1"][i] for i in range(1, 41)])
        p1_input = st.text_input("Chuỗi 40 đáp án Phần I (VD: ABCDABCD...)", value=p1_str_default, max_chars=40).upper()
        
        cols_p2 = st.columns(8)
        p2_inputs = {}
        for i in range(1, 9):
            with cols_p2[i-1]:
                p2_inputs[i] = st.text_input(f"P2 Câu {i}", value=cur_key["P2"][i], max_chars=4).upper()
                
        cols_p3 = st.columns(6)
        p3_inputs = {}
        for i in range(1, 7):
            with cols_p3[i-1]:
                p3_inputs[i] = st.text_input(f"P3 Câu {i}", value=cur_key["P3"][i], max_chars=4)
                
        if st.button("💾 Lưu đáp án cho mã đề " + selected_md, type="primary"):
            if len(p1_input) == 40:
                for i in range(1, 41):
                    st.session_state.answer_keys[selected_md]["P1"][i] = p1_input[i-1]
            for i in range(1, 9):
                if len(p2_inputs[i]) == 4:
                    st.session_state.answer_keys[selected_md]["P2"][i] = p2_inputs[i]
            for i in range(1, 7):
                st.session_state.answer_keys[selected_md]["P3"][i] = p3_inputs[i]
            st.success(f"Đã lưu thành công đáp án Mã đề {selected_md}!")

with tab2:
    st.subheader("📸 Quét phiếu trực tiếp hoặc tải ảnh hàng loạt")
    st.info("💡 **Mẹo chụp chuẩn như QM:** Đặt phiếu trên mặt bàn phẳng, lấy đủ **4 ô vuông đen ở 4 góc phiếu**, tránh bóng tay che khuất.")
    
    scan_mode = st.radio("Chọn nguồn ảnh:", ["📷 Chụp trực tiếp bằng Camera điện thoại", "📁 Tải nhiều ảnh phiếu từ máy"], horizontal=True)
    
    files_to_process = []
    if scan_mode == "📷 Chụp trực tiếp bằng Camera điện thoại":
        cam_img = st.camera_input("Hướng camera sau vào phiếu trả lời trắc nghiệm")
        if cam_img is not None:
            files_to_process.append(cam_img)
    else:
        uploaded_files = st.file_uploader(
            "Chọn các file ảnh phiếu (JPG, PNG)", type=["jpg", "jpeg", "png"], accept_multiple_files=True
        )
        if uploaded_files:
            files_to_process.extend(uploaded_files)
            
    if files_to_process:
        if st.button(f"🚀 Chấm ngay {len(files_to_process)} phiếu", type="primary", use_container_width=True):
            progress = st.progress(0)
            for idx, f in enumerate(files_to_process):
                file_bytes = np.asarray(bytearray(f.read()), dtype=np.uint8)
                img_bgr = cv2.imdecode(file_bytes, 1)
                
                warped, ok, msg = detect_and_warp_sheet(img_bgr)
                if ok:
                    res = grade_phu_tho_sheet(warped, st.session_state.answer_keys, st.session_state.scoring_cfg)
                    res["FileName"] = getattr(f, "name", f"Camera_{idx+1}")
                    st.session_state.graded_results.append(res)
                    st.success(f"✅ **{res['FileName']}** | SBD: **{res['SBD']}** | Mã đề: **{res['MaDe']}** ➡️ **Điểm: {res['TongDiem']}** {res['CanhBao']}")
                else:
                    st.error(f"❌ **{getattr(f, 'name', 'Ảnh chụp')}**: {msg} Vui lòng chụp lại rõ 4 góc vuông đen.")
                progress.progress((idx + 1) / len(files_to_process))

with tab3:
    st.subheader("🔍 Danh sách bài đã chấm & Đối chiếu trực quan")
    if not st.session_state.graded_results:
        st.warning("Chưa có bài thi nào được chấm. Hãy chuyển sang Tab 2 để quét phiếu.")
    else:
        col_sel, col_del = st.columns([4, 1])
        with col_sel:
            options = [f"SBD: {r['SBD']} | Mã đề: {r['MaDe']} | Điểm: {r['TongDiem']} ({r['FileName']})"
                       for r in st.session_state.graded_results]
            sel_idx = st.selectbox("Chọn bài làm để kiểm tra chi tiết:", range(len(options)), format_func=lambda x: options[x])
        with col_del:
            st.write("")
            if st.button("🗑️ Xóa bài này"):
                st.session_state.graded_results.pop(sel_idx)
                st.rerun()
                
        item = st.session_state.graded_results[sel_idx]
        c_img, c_detail = st.columns([1.3, 1])
        with c_img:
            st.image(cv2.cvtColor(item["AnnotatedImg"], cv2.COLOR_BGR2RGB),
                     caption="Chú thích: Vòng Xanh = Đúng | Vòng Đỏ = Tô sai | Vòng Vàng = Đáp án đúng",
                     use_container_width=True)
        with c_detail:
            st.markdown(f"""
            <div class="qm-card">
                <h4>SBD: {item['SBD']} — Mã đề: {item['MaDe']}</h4>
                <h2 style="color:#d32f2f; margin:0;">Tổng điểm: {item['TongDiem']}</h2>
                <p style="margin-top:8px;">
                    • Phần I: <b>{item['DiemP1']}đ</b> ({item['SoCauDungP1']}/40 câu)<br>
                    • Phần II: <b>{item['DiemP2']}đ</b><br>
                    • Phần III: <b>{item['DiemP3']}đ</b>
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            st.write("**Chi tiết Phần II (Đúng/Sai):**")
            df_p2 = pd.DataFrame([
                {"Câu": k, "Học sinh": v[0], "Đáp án": v[1], "Số ý đúng": v[2]}
                for k, v in item["P2_Detail"].items()
            ])
            st.dataframe(df_p2, hide_index=True, use_container_width=True)
            
            st.write("**Chi tiết Phần III (Trả lời ngắn):**")
            df_p3 = pd.DataFrame([
                {"Câu": k, "Học sinh": v[0], "Đáp án": v[1], "Kết quả": "✅" if v[2] else "❌"}
                for k, v in item["P3_Detail"].items()
            ])
            st.dataframe(df_p3, hide_index=True, use_container_width=True)

with tab4:
    st.subheader("📊 Bảng tổng hợp kết quả & Phân tích phổ điểm")
    if not st.session_state.graded_results:
        st.info("Chưa có dữ liệu thống kê.")
    else:
        df_summary = pd.DataFrame([
            {
                "STT": i + 1,
                "SBD": r["SBD"],
                "Mã đề": r["MaDe"],
                "Đúng P1": r["SoCauDungP1"],
                "Điểm P1": r["DiemP1"],
                "Điểm P2": r["DiemP2"],
                "Điểm P3": r["DiemP3"],
                "Tổng điểm": r["TongDiem"],
                "Xếp loại": "Giỏi/Tốt" if r["TongDiem"] >= 8.0 else ("Khá" if r["TongDiem"] >= 6.5 else ("Đạt" if r["TongDiem"] >= 5.0 else "Chưa đạt"))
            }
            for i, r in enumerate(st.session_state.graded_results)
        ])
        
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Tổng số bài", len(df_summary))
        m2.metric("Điểm trung bình", f"{df_summary['Tổng điểm'].mean():.2f}")
        m3.metric("Điểm cao nhất", f"{df_summary['Tổng điểm'].max():.2f}")
        m4.metric("Tỷ lệ từ Đạt (≥5.0)", f"{(df_summary['Tổng điểm'] >= 5.0).mean()*100:.1f}%")
        
        st.dataframe(df_summary, hide_index=True, use_container_width=True)
        
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            df_summary.to_excel(writer, index=False, sheet_name="Bang_Diem_Tong_Hop")
        st.download_button(
            label="📥 Tải bảng điểm Excel (.xlsx)",
            data=buffer.getvalue(),
            file_name="Ket_Qua_Cham_Thi_Phu_Tho.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary"
        )

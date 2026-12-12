import streamlit as st
import cv2
import numpy as np
import pandas as pd
import io
import hashlib
import fitz  # PyMuPDF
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
        gap: 6px;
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
    .status-ok {
        background-color: #e8f5e9;
        color: #2e7d32;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
    }
    .status-err {
        background-color: #ffebee;
        color: #c62828;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# Khởi tạo Session State
if "answer_keys" not in st.session_state:
    st.session_state.answer_keys = {
        "0101": {
            "P1": {i: ["A", "B", "C", "D"][i % 4] for i in range(1, 41)},
            "P2": {i: "ĐSĐS" for i in range(1, 9)},
            "P3": {1: "-1,5", 2: "12,5", 3: "0,75", 4: "2026", 5: "-12", 6: "100"}
        }
    }
if "scan_queue" not in st.session_state:
    # Lưu danh sách các phiếu đã chụp/tải lên trước khi chấm
    # Mỗi phần tử: {"id": str, "name": str, "raw_bgr": np.ndarray, "status": "pending"|"valid"|"invalid", "msg": str, "warped_bgr": np.ndarray|None}
    st.session_state.scan_queue = []
if "seen_hashes" not in st.session_state:
    st.session_state.seen_hashes = set()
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

# ==========================================
# XỬ LÝ ẢNH & TẠO PDF
# ==========================================
def preprocess_camscanner(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    dilated = cv2.dilate(gray, np.ones((7, 7), np.uint8))
    bg = cv2.medianBlur(dilated, 21)
    diff = 255 - cv2.absdiff(gray, bg)
    norm = cv2.normalize(diff, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    return norm

def check_and_warp_sheet(image_bgr):
    """Kiểm tra độ nét, bắt 4 ô vuông định vị góc phiếu Phú Thọ và nắn thẳng"""
    if image_bgr is None or image_bgr.size == 0:
        return None, False, "Ảnh trống hoặc bị lỗi đọc dữ liệu."

    h, w = image_bgr.shape[:2]
    if w < 500 or h < 500:
        return None, False, f"Độ phân giải quá thấp ({w}x{h}px). Vui lòng chụp rõ nét hơn."

    # Kiểm tra độ mờ (Laplacian variance)
    gray_check = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur_score = cv2.Laplacian(gray_check, cv2.CV_64F).var()
    if blur_score < 35.0:
        return None, False, f"Ảnh bị mờ/rung tay (Độ nét: {blur_score:.1f}). Cần chụp lại."

    target_w = 1200
    scale = target_w / float(w)
    img_resized = cv2.resize(image_bgr, (target_w, int(h * scale)))

    clean_gray = preprocess_camscanner(img_resized)
    _, thresh = cv2.threshold(clean_gray, 160, 255, cv2.THRESH_BINARY_INV)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    markers = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 150 < area < 3800:
            x, y, cw, ch = cv2.boundingRect(cnt)
            aspect_ratio = cw / float(ch)
            if 0.72 <= aspect_ratio <= 1.30:
                hull_area = cv2.contourArea(cv2.convexHull(cnt))
                solidity = area / float(hull_area) if hull_area > 0 else 0
                if solidity > 0.82:
                    markers.append((x + cw // 2, y + ch // 2))

    if len(markers) < 4:
        return None, False, f"Chỉ nhận diện được {len(markers)}/4 ô vuông góc phiếu. Hãy chụp đủ 4 góc đen."

    pts = np.array(markers, dtype="float32")
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)

    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]

    # Kiểm tra tỷ lệ khung hình sau khi tìm 4 góc tránh bắt nhầm điểm nhiễu
    top_w = np.linalg.norm(tr - tl)
    left_h = np.linalg.norm(bl - tl)
    if top_w < 300 or left_h < 400 or (left_h / float(top_w) < 1.05):
        return None, False, "Khung 4 góc bị lệch hoặc bắt nhầm vùng ngoài phiếu. Vui lòng đặt phiếu thẳng trên nền tối."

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
    return warped, True, "Đạt chuẩn (Đã bắt đủ 4 góc & căn thẳng khung)"

def build_pdf_from_bgr_list(bgr_images):
    """Gom danh sách ảnh BGR thành 1 file PDF nhiều trang (mỗi bài 1 trang)"""
    pil_pages = []
    for img_bgr in bgr_images:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        pil_pages.append(pil_img)

    pdf_buffer = io.BytesIO()
    if pil_pages:
        pil_pages[0].save(
            pdf_buffer,
            format="PDF",
            resolution=150.0,
            save_all=True,
            append_images=pil_pages[1:]
        )
    return pdf_buffer.getvalue()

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
    made_warning = "" if made_str in answer_keys else f"(Chưa có mã đề {made_str}, chấm theo mã {list(answer_keys.keys())[0]})"

    # Phần I: 40 câu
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

    # Phần II: 8 câu Đúng/Sai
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

    # Phần III: 6 câu Trả lời ngắn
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

# ==========================================
# GIAO DIỆN CHÍNH 4 TAB CHUẨN QM
# ==========================================
st.title("📱 QM Phú Thọ - Chấm Thi Trắc Nghiệm")
st.caption("Quy trình 3 bước: Chụp/Tải hàng loạt ➔ Kiểm tra Đúng/Sai chuẩn phiếu & Xuất PDF ➔ Chấm điểm tổng hợp")

tab1, tab2, tab3, tab4 = st.tabs([
    "1️⃣ Đáp án & Thang điểm",
    f"2️⃣ Chụp & Kiểm duyệt ({len(st.session_state.scan_queue)})",
    f"3️⃣ Bài đã chấm ({len(st.session_state.graded_results)})",
    "4️⃣ Thống kê & Excel"
])

# ------------------------------------------
# TAB 1: CẤU HÌNH ĐÁP ÁN
# ------------------------------------------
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

# ------------------------------------------
# TAB 2: CHỤP HÀNG LOẠT -> KIỂM TRA ĐÚNG/SAI -> XUẤT PDF -> CHẤM ĐIỂM
# ------------------------------------------
with tab2:
    st.subheader("📸 Bước 1: Chụp ảnh hàng loạt hoặc tải ảnh/PDF vào hàng đợi")
    st.info("💡 Chụp liên tiếp từng bài bằng Camera (mỗi lần chụp ảnh tự động cộng dồn vào danh sách bên dưới) hoặc chọn nhiều ảnh cùng lúc.")

    mode = st.radio(
        "Chọn cách đưa bài vào danh sách:",
        ["📷 Chụp liên tiếp bằng Camera (Cộng dồn hàng loạt)", "📁 Tải nhiều ảnh (JPG/PNG) hoặc file PDF"],
        horizontal=True
    )

    if mode == "📷 Chụp liên tiếp bằng Camera (Cộng dồn hàng loạt)":
        cam_photo = st.camera_input("Chụp phiếu trả lời trắc nghiệm (Chụp xong bấm 'Clear photo' để chụp tờ tiếp theo)")
        if cam_photo is not None:
            raw_bytes = cam_photo.getvalue()
            img_hash = hashlib.md5(raw_bytes).hexdigest()
            if img_hash not in st.session_state.seen_hashes:
                file_bytes = np.asarray(bytearray(raw_bytes), dtype=np.uint8)
                img_bgr = cv2.imdecode(file_bytes, 1)
                idx_num = len(st.session_state.scan_queue) + 1
                st.session_state.scan_queue.append({
                    "id": img_hash,
                    "name": f"Phieu_Chup_{idx_num:03d}.jpg",
                    "raw_bgr": img_bgr,
                    "status": "pending",
                    "msg": "Chưa kiểm tra khung phiếu",
                    "warped_bgr": None
                })
                st.session_state.seen_hashes.add(img_hash)
                st.toast(f"✅ Đã thêm Phieu_Chup_{idx_num:03d}.jpg vào danh sách hàng loạt!")
                st.rerun()
    else:
        uploaded_items = st.file_uploader(
            "Chọn hàng loạt ảnh phiếu hoặc file PDF đã scan",
            type=["jpg", "jpeg", "png", "pdf"],
            accept_multiple_files=True
        )
        if uploaded_items:
            added_cnt = 0
            for f in uploaded_items:
                raw_bytes = f.getvalue()
                f_hash = hashlib.md5(raw_bytes).hexdigest()
                if f_hash in st.session_state.seen_hashes:
                    continue

                if f.name.lower().endswith(".pdf"):
                    doc = fitz.open(stream=raw_bytes, filetype="pdf")
                    for p_idx in range(len(doc)):
                        page = doc.load_page(p_idx)
                        pix = page.get_pixmap(dpi=200)
                        img_arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
                        img_bgr = cv2.cvtColor(img_arr, cv2.COLOR_RGB2BGR) if pix.n == 3 else cv2.cvtColor(img_arr, cv2.COLOR_RGBA2BGR)
                        st.session_state.scan_queue.append({
                            "id": f"{f_hash}_{p_idx}",
                            "name": f"{f.name}_Trang_{p_idx+1}",
                            "raw_bgr": img_bgr,
                            "status": "pending",
                            "msg": "Chưa kiểm tra khung phiếu",
                            "warped_bgr": None
                        })
                        added_cnt += 1
                else:
                    file_bytes = np.asarray(bytearray(raw_bytes), dtype=np.uint8)
                    img_bgr = cv2.imdecode(file_bytes, 1)
                    st.session_state.scan_queue.append({
                        "id": f_hash,
                        "name": f.name,
                        "raw_bgr": img_bgr,
                        "status": "pending",
                        "msg": "Chưa kiểm tra khung phiếu",
                        "warped_bgr": None
                    })
                    added_cnt += 1
                st.session_state.seen_hashes.add(f_hash)

            if added_cnt > 0:
                st.success(f"Đã nạp thêm {added_cnt} phiếu vào danh sách chờ kiểm tra!")
                st.rerun()

    st.divider()
    st.subheader(f"🔍 Bước 2: Kiểm tra Đúng / Sai chuẩn phiếu & Đóng gói PDF ({len(st.session_state.scan_queue)} bài)")

    if not st.session_state.scan_queue:
        st.warning("Danh sách đang trống. Hãy chụp ảnh bằng Camera hoặc tải ảnh/PDF ở Bước 1.")
    else:
        col_btn1, col_btn2, col_btn3 = st.columns([2, 2, 1])
        with col_btn1:
            if st.button("🔎 Kiểm tra Đúng/Sai toàn bộ ảnh vừa chụp", type="primary", use_container_width=True):
                prog = st.progress(0)
                for i, item in enumerate(st.session_state.scan_queue):
                    warped, ok, msg = check_and_warp_sheet(item["raw_bgr"])
                    item["status"] = "valid" if ok else "invalid"
                    item["msg"] = msg
                    item["warped_bgr"] = warped
                    prog.progress((i + 1) / len(st.session_state.scan_queue))
                st.rerun()

        valid_items = [x for x in st.session_state.scan_queue if x["status"] == "valid"]
        invalid_items = [x for x in st.session_state.scan_queue if x["status"] == "invalid"]
        pending_items = [x for x in st.session_state.scan_queue if x["status"] == "pending"]

        with col_btn2:
            # Xuất PDF toàn bộ bài làm học sinh (ưu tiên bản đã nắn thẳng góc, nếu chưa kiểm tra thì lấy ảnh gốc)
            imgs_for_pdf = [
                x["warped_bgr"] if x["warped_bgr"] is not None else x["raw_bgr"]
                for x in st.session_state.scan_queue if x["status"] != "invalid"
            ]
            if imgs_for_pdf:
                pdf_bytes = build_pdf_from_bgr_list(imgs_for_pdf)
                st.download_button(
                    label=f"📄 Xuất PDF bài học sinh ({len(imgs_for_pdf)} trang)",
                    data=pdf_bytes,
                    file_name="Ho_So_Bai_Lam_Hoc_Sinh.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )

        with col_btn3:
            if st.button("🗑️ Xóa tất cả", use_container_width=True):
                st.session_state.scan_queue = []
                st.session_state.seen_hashes = set()
                st.rerun()

        # Thống kê nhanh trạng thái kiểm duyệt
        st.markdown(
            f"**Trạng thái lô chụp:** ✅ Hợp lệ: **{len(valid_items)}** | "
            f"❌ Lỗi cần chụp lại: **{len(invalid_items)}** | "
            f"⏳ Chưa kiểm tra: **{len(pending_items)}**"
        )

        # Hiển thị từng phiếu để giáo viên kiểm tra trực quan
        cols_grid = st.columns(3)
        for idx, item in enumerate(st.session_state.scan_queue):
            with cols_grid[idx % 3]:
                with st.container(border=True):
                    st.write(f"**#{idx+1}. {item['name']}**")
                    if item["status"] == "valid":
                        st.markdown(f"<span class='status-ok'>✅ ĐÚNG CHUẨN</span>", unsafe_allow_html=True)
                        st.caption(item["msg"])
                        disp_img = item["warped_bgr"]
                    elif item["status"] == "invalid":
                        st.markdown(f"<span class='status-err'>❌ SAI / LỖI ẢNH</span>", unsafe_allow_html=True)
                        st.caption(item["msg"])
                        disp_img = item["raw_bgr"]
                    else:
                        st.caption("⏳ Chưa bấm nút kiểm tra")
                        disp_img = item["raw_bgr"]

                    st.image(cv2.cvtColor(disp_img, cv2.COLOR_BGR2RGB), use_container_width=True)
                    if st.button(f"🗑️ Xóa bài #{idx+1} (Chụp lại)", key=f"del_q_{item['id']}_{idx}", use_container_width=True):
                        st.session_state.scan_queue.pop(idx)
                        st.rerun()

        st.divider()
        st.subheader("🚀 Bước 3: Chấm điểm hàng loạt")
        if len(valid_items) == 0:
            st.info("Vui lòng bấm **'🔎 Kiểm tra Đúng/Sai toàn bộ ảnh vừa chụp'** ở Bước 2 để xác nhận các phiếu đạt chuẩn trước khi chấm điểm.")
        else:
            if len(invalid_items) > 0:
                st.warning(f"⚠️ Đang có **{len(invalid_items)} phiếu lỗi**. Hệ thống sẽ chỉ chấm **{len(valid_items)} phiếu hợp lệ** (bạn có thể xóa phiếu lỗi để chụp bù trước khi bấm chấm).")

            if st.button(f"✅ XÁC NHẬN CHẤM ĐIỂM {len(valid_items)} BÀI HỢP LỆ", type="primary", use_container_width=True):
                progress_grade = st.progress(0)
                graded_cnt = 0
                for i, v_item in enumerate(valid_items):
                    res = grade_phu_tho_sheet(v_item["warped_bgr"], st.session_state.answer_keys, st.session_state.scoring_cfg)
                    res["FileName"] = v_item["name"]
                    st.session_state.graded_results.append(res)
                    graded_cnt += 1
                    progress_grade.progress((i + 1) / len(valid_items))

                # Xóa các bài đã chấm khỏi hàng đợi chờ
                st.session_state.scan_queue = [x for x in st.session_state.scan_queue if x["status"] != "valid"]
                st.success(f"🎉 Đã chấm xong {graded_cnt} bài! Chuyển sang Tab '3️⃣ Bài đã chấm' hoặc '4️⃣ Thống kê & Excel' để xem kết quả.")

# ------------------------------------------
# TAB 3: XEM LẠI BÀI ĐÃ CHẤM & XUẤT PDF ĐÃ CHẤM
# ------------------------------------------
with tab3:
    st.subheader("🔍 Đối chiếu bài đã chấm trực quan (Chuẩn QM)")
    if not st.session_state.graded_results:
        st.warning("Chưa có bài thi nào được chấm. Hãy hoàn tất 3 bước ở Tab 2.")
    else:
        # Nút tải toàn bộ bài đã vẽ vòng tròn Đúng/Sai thành file PDF trả bài cho học sinh
        graded_pdf_bytes = build_pdf_from_bgr_list([r["AnnotatedImg"] for r in st.session_state.graded_results])
        st.download_button(
            label=f"📥 Tải PDF toàn bộ bài đã chấm có dấu Đúng/Sai ({len(st.session_state.graded_results)} trang)",
            data=graded_pdf_bytes,
            file_name="Ket_Qua_Bai_Cham_Chi_Tiet.pdf",
            mime="application/pdf",
            type="primary"
        )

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

# ------------------------------------------
# TAB 4: THỐNG KÊ & XUẤT EXCEL
# ------------------------------------------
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

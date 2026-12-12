import streamlit as st
import streamlit.components.v1 as components
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import io
import os
import signal
import time
import socket
import qrcode

st.set_page_config(page_title="Phần Mềm Chấm Trắc Nghiệm - Phú Thọ", page_icon="📝", layout="wide")

if 'bang_diem' not in st.session_state:
    st.session_state.bang_diem = []
if 'kho_dap_an' not in st.session_state:
    st.session_state.kho_dap_an = {}
if 'diem_p1' not in st.session_state:
    st.session_state.diem_p1 = 0.25
if 'diem_p3' not in st.session_state:
    st.session_state.diem_p3 = 0.50

# ==========================================
# HÀM HỖ TRỢ KẾT NỐI QR, TẮT ỨNG DỤNG & EXCEL MẪU
# ==========================================
def lay_ip_noi_bo():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"

def tao_qr_ket_noi(url):
    qr = qrcode.QRCode(box_size=6, border=2)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

def tat_hoan_toan_phan_mem():
    pid = os.getpid()
    os.kill(pid, signal.SIGTERM)
    os._exit(0)

def tao_file_excel_dap_an_mau():
    cols = ["MaDe"] + [f"P1_C{i}" for i in range(1, 41)] + [f"P2_C{i}" for i in range(1, 9)] + [f"P3_C{i}" for i in range(1, 7)]
    row_101 = ["0101"] + ["A", "B", "C", "D"] * 10 + ["ĐSĐS"] * 8 + ["-1,5", "12,5", "0,75", "2026", "-12", "100"]
    row_102 = ["0102"] + ["D", "C", "B", "A"] * 10 + ["SĐSĐ"] * 8 + ["2026", "0,75", "-1,5", "12,5", "100", "-12"]
    df = pd.DataFrame([row_101, row_102], columns=cols)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="DapAn")
    return buf.getvalue()

def doc_excel_dap_an(uploaded_file):
    df = pd.read_excel(uploaded_file, dtype=str)
    df.columns = [str(c).strip() for c in df.columns]
    kho_moi = {}
    for _, row in df.iterrows():
        ma_de = str(row.get("MaDe", "")).strip()
        if not ma_de or ma_de.lower() == "nan":
            continue
        ma_de = ma_de.zfill(4) if ma_de.isdigit() and len(ma_de) < 4 else ma_de

        p1 = {i: (str(row.get(f"P1_C{i}", "")).strip().upper() if str(row.get(f"P1_C{i}", "")).strip().upper() in ["A", "B", "C", "D"] else "") for i in range(1, 41)}
        p2 = {}
        for i in range(1, 9):
            val = str(row.get(f"P2_C{i}", "")).strip().upper().replace("D", "Đ")
            p2[i] = list(val[:4]) if len(val) >= 4 else ['-', '-', '-', '-']
        p3 = {i: ("" if str(row.get(f"P3_C{i}", "")).strip().lower() == "nan" else str(row.get(f"P3_C{i}", "")).strip()) for i in range(1, 7)}

        kho_moi[ma_de] = {"Phan1": p1, "Phan2": p2, "Phan3": p3}
    return kho_moi

# ==========================================
# HÀM XỬ LÝ ẢNH & NẮN PHẲNG 4 GÓC THÔNG MINH
# ==========================================
def tim_4_goc_chuan(pts, w_img, h_img):
    corners_ref = np.array([
        [0, 0],
        [w_img, 0],
        [w_img, h_img],
        [0, h_img]
    ], dtype="float32")

    rect = np.zeros((4, 2), dtype="float32")
    for i in range(4):
        dists = np.linalg.norm(pts - corners_ref[i], axis=1)
        rect[i] = pts[np.argmin(dists)]

    h_left = rect[3][1] - rect[0][1]
    h_right = rect[2][1] - rect[1][1]
    if h_left > 0 and h_right < h_left * 0.82:
        rect[2] = rect[1] + (rect[3] - rect[0])
    elif h_right > 0 and h_left < h_right * 0.82:
        rect[3] = rect[0] + (rect[2] - rect[1])

    return rect

def can_chinh_phieu_tu_dong(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray)
    blurred = cv2.GaussianBlur(gray_eq, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 51, 18)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h_img, w_img = gray.shape
    min_area = (w_img * h_img) * 0.00012
    max_area = (w_img * h_img) * 0.006

    cac_o_vuong = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if min_area < area < max_area:
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
            if len(approx) == 4:
                x, y, w, h = cv2.boundingRect(approx)
                aspect_ratio = w / float(h)
                hull_area = cv2.contourArea(cv2.convexHull(cnt))
                solidity = area / float(hull_area) if hull_area > 0 else 0
                if 0.70 <= aspect_ratio <= 1.30 and solidity > 0.82:
                    M = cv2.moments(cnt)
                    if M["m00"] != 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
                        cac_o_vuong.append([cx, cy])

    width, height = 1200, 1700
    da_can_chinh = False
    debug_img = image_bgr.copy()

    if len(cac_o_vuong) >= 4:
        pts = np.array(cac_o_vuong, dtype="float32")
        rect = tim_4_goc_chuan(pts, w_img, h_img)
        cv2.polylines(debug_img, [rect.astype(np.int32)], True, (0, 0, 255), 5)
        for p in rect:
            cv2.circle(debug_img, (int(p[0]), int(p[1])), 12, (255, 0, 0), -1)

        dst = np.array([
            [35, 35],
            [width - 35, 35],
            [width - 35, height - 35],
            [35, height - 35]
        ], dtype="float32")
        M_warp = cv2.getPerspectiveTransform(rect, dst)
        warped_color = cv2.warpPerspective(image_bgr, M_warp, (width, height))
        da_can_chinh = True
    else:
        warped_color = cv2.resize(image_bgr, (width, height))

    warped_gray = cv2.cvtColor(warped_color, cv2.COLOR_BGR2GRAY)
    warped_blur = cv2.GaussianBlur(warped_gray, (5, 5), 0)
    _, warped_thresh = cv2.threshold(warped_blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return warped_thresh, warped_color, debug_img, da_can_chinh

def quet_luoi_o_tron(thresh_img, color_img, x_start, y_start, w_box, h_box, rows, cols, nguong_to=0.58):
    cell_w = w_box / cols
    cell_h = h_box / rows
    ty_le_den = np.zeros((rows, cols))
    toa_do_o = {}

    for r in range(rows):
        for c in range(cols):
            margin_x = int(cell_w * 0.28)
            margin_y = int(cell_h * 0.28)
            x1 = int(x_start + c * cell_w) + margin_x
            y1 = int(y_start + r * cell_h) + margin_y
            x2 = int(x_start + (c + 1) * cell_w) - margin_x
            y2 = int(y_start + (r + 1) * cell_h) - margin_y

            roi = thresh_img[y1:y2, x1:x2]
            total = roi.shape[0] * roi.shape[1]
            ratio = (cv2.countNonZero(roi) / total) if total > 0 else 0
            ty_le_den[r, c] = ratio
            toa_do_o[(r, c)] = (x1, y1, x2, y2)

    ket_qua = []
    for r in range(rows):
        row_selected = []
        for c in range(cols):
            if ty_le_den[r, c] >= nguong_to:
                row_selected.append(c)
                x1, y1, x2, y2 = toa_do_o[(r, c)]
                cv2.rectangle(color_img, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (0, 220, 0), 3)
        ket_qua.append(row_selected)
    return ket_qua

def doc_phieu_phu_tho(image_bgr, do_nhay=0.58):
    thresh, color_img, debug_img, da_can_chinh = can_chinh_phieu_tu_dong(image_bgr)

    # 1. Số báo danh (9 cột x 10 hàng)
    sbd_grid = quet_luoi_o_tron(thresh, color_img, 735, 215, 235, 290, 10, 9, do_nhay)
    sbd = "".join([str([r for r in range(10) if c in sbd_grid[r]][0])
                   if len([r for r in range(10) if c in sbd_grid[r]]) == 1 else "?" for c in range(9)])

    # 2. Mã đề (4 cột x 10 hàng)
    made_grid = quet_luoi_o_tron(thresh, color_img, 995, 215, 110, 290, 10, 4, do_nhay)
    ma_de = "".join([str([r for r in range(10) if c in made_grid[r]][0])
                     if len([r for r in range(10) if c in made_grid[r]]) == 1 else "?" for c in range(4)])

    # 3. Phần I (40 câu)
    phan_1 = {}
    labels_p1 = ['A', 'B', 'C', 'D']
    x_offsets_p1 = [105, 365, 625, 885]
    for block_idx, x_off in enumerate(x_offsets_p1):
        grid = quet_luoi_o_tron(thresh, color_img, x_off, 575, 195, 330, 10, 4, do_nhay)
        for r in range(10):
            cau_so = block_idx * 10 + r + 1
            phan_1[cau_so] = labels_p1[grid[r][0]] if len(grid[r]) == 1 else ""

    # 4. Phần II (8 câu Đúng/Sai)
    phan_2 = {}
    for c_idx in range(8):
        x_off = 105 + c_idx * 128
        grid = quet_luoi_o_tron(thresh, color_img, x_off, 1020, 85, 125, 4, 2, do_nhay)
        phan_2[c_idx + 1] = [('Đ' if grid[r][0] == 0 else 'S') if len(grid[r]) == 1 else '-' for r in range(4)]

    # 5. Phần III (6 câu Trả lời ngắn)
    phan_3 = {}
    ky_tu_p3 = ['-', ',', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
    for c_idx in range(6):
        x_off = 105 + c_idx * 172
        grid = quet_luoi_o_tron(thresh, color_img, x_off, 1235, 130, 350, 12, 4, do_nhay)
        chuoi = ""
        for col in range(4):
            sel = [ky_tu_p3[r] for r in range(12) if col in grid[r]]
            if len(sel) == 1:
                chuoi += sel[0]
            elif len(sel) == 0:
                break
            else:
                chuoi += "?"
        phan_3[c_idx + 1] = chuoi

    return {
        "SBD": sbd,
        "MaDe": ma_de,
        "Phan1": phan_1,
        "Phan2": phan_2,
        "Phan3": phan_3,
        "Anh": color_img,
        "AnhGocKhung": debug_img,
        "DaCanChinh": da_can_chinh
    }

# ==========================================
# HÀM CHẤM ĐIỂM, PHÂN TÍCH LỖI SAI & XẾP LOẠI THCS (TT 22)
# ==========================================
def xep_loai_thcs(diem):
    """Xếp loại mức đánh giá theo Thông tư 22/2021/TT-BGDĐT cấp THCS"""
    if diem >= 8.0:
        return "Tốt (8.0 - 10)"
    elif diem >= 6.5:
        return "Khá (6.5 - < 8.0)"
    elif diem >= 5.0:
        return "Đạt (5.0 - < 6.5)"
    else:
        return "Chưa đạt (< 5.0)"

def cham_diem_va_phan_tich(bai_lam, da_chuan, d_p1=0.25, d_p3=0.5):
    """Chấm điểm đồng thời trích xuất chi tiết từng câu đúng/sai của học sinh"""
    chi_tiet_loi = []
    bang_doi_chieu = []

    # 1. Phân tích Phần I
    dung_p1 = 0
    for k in range(1, 41):
        chuan = da_chuan["Phan1"].get(k, "")
        if not chuan:
            continue
        hs = bai_lam["Phan1"].get(k, "")
        is_ok = (hs == chuan)
        if is_ok:
            dung_p1 += 1
        else:
            hs_hien_thi = hs if hs else "Bỏ trống/Tô lỗi"
            chi_tiet_loi.append(f"P1-Câu {k} (Chọn: {hs_hien_thi} | Đúng: {chuan})")
        bang_doi_chieu.append({
            "Phần": "Phần I",
            "Câu": f"Câu {k}",
            "HS trả lời": hs if hs else "(Trống)",
            "Đáp án đúng": chuan,
            "Kết quả": "✅ Đúng" if is_ok else "❌ Sai"
        })
    diem_1 = dung_p1 * d_p1

    # 2. Phân tích Phần II
    thang_p2 = {0: 0.0, 1: 0.1, 2: 0.25, 3: 0.5, 4: 1.0}
    diem_2 = 0.0
    nhan_y = ['a', 'b', 'c', 'd']
    for cau in range(1, 9):
        ds_chuan = da_chuan["Phan2"].get(cau, [])
        if not ds_chuan or all(x == '-' for x in ds_chuan):
            continue
        ds_hs = bai_lam["Phan2"].get(cau, ['-', '-', '-', '-'])
        so_y_dung = 0
        y_sai = []
        for i in range(4):
            hs_i = ds_hs[i] if i < len(ds_hs) else '-'
            chuan_i = ds_chuan[i] if i < len(ds_chuan) else '-'
            if hs_i == chuan_i:
                so_y_dung += 1
            else:
                y_sai.append(f"{nhan_y[i]}({hs_i}->{chuan_i})")
        diem_2 += thang_p2[so_y_dung]
        if y_sai:
            chi_tiet_loi.append(f"P2-Câu {cau} sai ý: {', '.join(y_sai)}")
        bang_doi_chieu.append({
            "Phần": "Phần II",
            "Câu": f"Câu {cau}",
            "HS trả lời": "".join(ds_hs),
            "Đáp án đúng": "".join(ds_chuan),
            "Kết quả": "✅ Đúng cả 4 ý" if so_y_dung == 4 else f"⚠️ Đúng {so_y_dung}/4 ý"
        })

    # 3. Phân tích Phần III
    dung_p3 = 0
    for cau in range(1, 7):
        val_chuan = str(da_chuan["Phan3"].get(cau, "")).strip()
        if not val_chuan:
            continue
        val_hs_raw = bai_lam["Phan3"].get(cau, "").strip()
        val_hs = val_hs_raw.replace(",", ".")
        is_ok = (val_hs != "" and val_hs == val_chuan.replace(",", "."))
        if is_ok:
            dung_p3 += 1
        else:
            hs_hien_thi = val_hs_raw if val_hs_raw else "Bỏ trống"
            chi_tiet_loi.append(f"P3-Câu {cau} (Ghi: {hs_hien_thi} | Đúng: {val_chuan})")
        bang_doi_chieu.append({
            "Phần": "Phần III",
            "Câu": f"Câu {cau}",
            "HS trả lời": val_hs_raw if val_hs_raw else "(Trống)",
            "Đáp án đúng": val_chuan,
            "Kết quả": "✅ Đúng" if is_ok else "❌ Sai"
        })
    diem_3 = dung_p3 * d_p3

    tong = round(diem_1 + diem_2 + diem_3, 2)
    tom_tat_loi = "; ".join(chi_tiet_loi) if chi_tiet_loi else "Làm đúng 100% các câu"
    return {
        "d1": round(diem_1, 2),
        "d2": round(diem_2, 2),
        "d3": round(diem_3, 2),
        "tong": tong,
        "xep_loai": xep_loai_thcs(tong),
        "tom_tat_loi": tom_tat_loi,
        "chi_tiet_loi_list": chi_tiet_loi,
        "bang_doi_chieu": bang_doi_chieu
    }

# ==========================================
# GIAO DIỆN CHÍNH CỦA PHẦN MỀM
# ==========================================
with st.sidebar:
    st.header("📱 Kết nối Điện thoại")
    ip_may = lay_ip_noi_bo()
    url_dien_thoai = f"http://{ip_may}:8501"
    st.image(tao_qr_ket_noi(url_dien_thoai), caption="Quét mã QR bằng Camera điện thoại (khi chạy nội bộ)")
    st.code(url_dien_thoai)

    st.divider()
    st.subheader("🎛️ Tinh chỉnh quét")
    do_nhay_to = st.slider("Ngưỡng nhận diện tô chì (tăng nếu bắt nhầm ô trắng, giảm nếu chì nhạt):", 0.35, 0.80, 0.58, 0.02)

    st.divider()
    st.subheader("⚙️ Hệ thống")
    if st.button("🔴 Thoát & Tắt phần mềm", use_container_width=True):
        st.warning("Đang tắt phần mềm chạy ngầm...")
        time.sleep(1)
        tat_hoan_toan_phan_mem()

st.title("📝 Phần Mềm Chấm Thi Trắc Nghiệm Toán - Đánh Giá Năng Lực THCS")

tab1, tab2, tab3, tab4 = st.tabs([
    "1️⃣ Nhập Đáp Án",
    "2️⃣ Chụp & Quét Phiếu",
    "3️⃣ Báo Cáo Làn Điểm (THCS)",
    "4️⃣ Đánh Giá Từng Học Sinh"
])

with tab1:
    st.subheader("Cấu hình thang điểm chung")
    col_d1, col_d2 = st.columns(2)
    st.session_state.diem_p1 = col_d1.number_input("Điểm mỗi câu Phần I", value=st.session_state.diem_p1, step=0.05)
    st.session_state.diem_p3 = col_d2.number_input("Điểm mỗi câu Phần III", value=st.session_state.diem_p3, step=0.05)

    st.divider()
    st.subheader("Cách 1: Nhập hàng loạt nhiều Mã đề từ File Excel (Khuyên dùng)")
    col_ex1, col_ex2 = st.columns([1, 2])
    with col_ex1:
        st.download_button(
            label="📥 Tải File Excel Đáp Án Mẫu",
            data=tao_file_excel_dap_an_mau(),
            file_name="Mau_Nhap_Dap_An_Nhieu_Ma_De.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
    with col_ex2:
        file_excel_da = st.file_uploader("Tải lên File Excel chứa đáp án các mã đề (.xlsx)", type=["xlsx"])
        if file_excel_da is not None:
            try:
                kho_moi = doc_excel_dap_an(file_excel_da)
                st.session_state.kho_dap_an.update(kho_moi)
                st.success(f"Đã nạp thành công **{len(kho_moi)} mã đề** từ Excel: {', '.join(kho_moi.keys())}")
            except Exception as e:
                st.error(f"Lỗi đọc file Excel: {e}")

    with st.expander("Cách 2: Nhập hoặc sửa thủ công từng mã đề"):
        ma_de_tay = st.text_input("Mã đề (4 chữ số)", value="0101")
        da_p1_txt = st.text_input("Đáp án Phần I (40 câu liền nhau, VD: ABCD...)", value="ABCD" * 10)
        
        st.write("**Đáp án Phần II (8 câu Đúng/Sai):**")
        cols_p2 = st.columns(8)
        da_p2_dict = {}
        for i in range(8):
            val = cols_p2[i].text_input(f"Câu {i+1}", value="ĐSĐS", max_chars=4, key=f"p2_{i}")
            da_p2_dict[i+1] = list(val.upper())

        st.write("**Đáp án Phần III (6 câu Trả lời ngắn):**")
        cols_p3 = st.columns(6)
        da_p3_dict = {}
        mau_p3 = ["-1,5", "12,5", "0,75", "2026", "-12", "100"]
        for i in range(6):
            val = cols_p3[i].text_input(f"Câu {i+1}", value=mau_p3[i], max_chars=4, key=f"p3_{i}")
            da_p3_dict[i+1] = val

        if st.button("💾 Lưu Mã Đề Thủ Công Này"):
            st.session_state.kho_dap_an[ma_de_tay] = {
                "Phan1": {i+1: da_p1_txt[i].upper() for i in range(min(40, len(da_p1_txt)))},
                "Phan2": da_p2_dict,
                "Phan3": da_p3_dict
            }
            st.success(f"Đã lưu mã đề {ma_de_tay}!")

    if st.session_state.kho_dap_an:
        st.info(f"📚 Kho đáp án hiện có **{len(st.session_state.kho_dap_an)} mã đề**: **{', '.join(st.session_state.kho_dap_an.keys())}**")

with tab2:
    st.subheader("Chụp phiếu bằng Camera điện thoại hoặc tải ảnh lên")
    
    components.html("""
        <div style="margin-bottom: 10px;">
            <button onclick="yeuCauQuyenCamera()" style="
                background-color: #0068c9; color: white; border: none;
                padding: 12px 18px; border-radius: 8px; font-size: 15px;
                font-weight: bold; cursor: pointer; width: 100%;
            ">
                🔓 Bấm vào đây để Cấp quyền & Kiểm tra Camera sau
            </button>
            <p id="cam-status" style="font-family: sans-serif; font-size: 13px; color: #333; margin-top: 6px;"></p>
        </div>
        <script>
            async function yeuCauQuyenCamera() {
                const statusEl = document.getElementById('cam-status');
                try {
                    const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
                    stream.getTracks().forEach(track => track.stop());
                    statusEl.style.color = "green";
                    statusEl.innerText = "✅ Đã cấp quyền Camera thành công! Thầy/cô hãy bấm 'Browse files' bên dưới -> chọn 'Chụp ảnh / Camera' để quét bài.";
                } catch (err) {
                    statusEl.style.color = "red";
                    statusEl.innerText = "❌ Trình duyệt đang chặn Camera (" + err.message + "). Hãy mở link bằng Safari/Chrome và bật quyền Camera trong cài đặt trang web.";
                }
            }
        </script>
    """, height=100)

    che_do = st.radio(
        "Chọn cách đưa phiếu vào chấm:",
        ["📸 Chụp trực tiếp bằng Camera gốc (Khuyên dùng - Ảnh nét cao)", "🖥️ Khung Camera nhanh trên web"],
        horizontal=True
    )
    
    files = []
    if che_do == "📸 Chụp trực tiếp bằng Camera gốc (Khuyên dùng - Ảnh nét cao)":
        st.caption("Mẹo chụp: Đặt phiếu thẳng trên bàn, chừa khoảng trống nhỏ ở 4 góc để lọt đủ 4 ô vuông đen ngoài cùng vào khung hình.")
        up_files = st.file_uploader(
            "Chụp ảnh phiếu hoặc chọn nhiều ảnh cùng lúc",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True
        )
        if up_files:
            files.extend(up_files)
    else:
        cam_img = st.camera_input("Đặt phiếu phẳng, đủ ánh sáng và bấm chụp")
        if cam_img:
            files.append(cam_img)

    if files:
        if not st.session_state.kho_dap_an:
            st.error("⚠️ Kho đáp án đang trống! Vui lòng sang Tab 1 tải file Excel đáp án trước.")
        else:
            for idx, f in enumerate(files):
                img = Image.open(f)
                img_bgr = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
                kq = doc_phieu_phu_tho(img_bgr, do_nhay=do_nhay_to)

                if kq["DaCanChinh"]:
                    st.success("✅ Đã tự động bắt 4 góc định vị và nắn phẳng phiếu vuông góc!")
                else:
                    st.warning("⚠️ Chưa bắt đủ 4 ô vuông đen ở 4 góc phiếu. Hãy chụp lùi ra xa một chút để lọt cả 4 góc đen vào khung hình.")

                ma_de_doc = kq["MaDe"]
                ds_ma_de = list(st.session_state.kho_dap_an.keys())
                default_idx = ds_ma_de.index(ma_de_doc) if ma_de_doc in ds_ma_de else 0

                col_a, col_b, col_c = st.columns([1, 1, 1.2])
                with col_a:
                    st.image(kq["AnhGocKhung"], caption="1. Khung nhận diện 4 góc từ Camera", channels="BGR")
                with col_b:
                    st.image(kq["Anh"], caption="2. Phiếu đã nắn phẳng & quét ô tô", channels="BGR")
                with col_c:
                    ma_de_chon = st.selectbox("Mã đề áp dụng chấm:", options=ds_ma_de, index=default_idx, key=f"md_{idx}_{f.name}")
                    da = st.session_state.kho_dap_an[ma_de_chon]
                    pt = cham_diem_va_phan_tich(kq, da, st.session_state.diem_p1, st.session_state.diem_p3)

                    st.metric("TỔNG ĐIỂM BÀI THI", f"{pt['tong']} điểm ({pt['xep_loai'].split(' ')[0]})")
                    sbd_chinh = st.text_input("Số báo danh:", value=kq["SBD"], key=f"sbd_{idx}_{f.name}")
                    ho_ten_hs = st.text_input("Họ và tên học sinh (tùy chọn):", value="", key=f"name_{idx}_{f.name}")
                    st.write(f"- **Phần I:** `{pt['d1']}` đ | **Phần II:** `{pt['d2']}` đ | **Phần III:** `{pt['d3']}` đ")

                    if pt["chi_tiet_loi_list"]:
                        with st.expander(f"🔍 Xem nhanh {len(pt['chi_tiet_loi_list'])} câu làm sai"):
                            for err_item in pt["chi_tiet_loi_list"]:
                                st.write(f"- {err_item}")

                    if st.button("✅ Lưu vào Bảng tổng kết", key=f"save_{idx}_{f.name}", type="primary"):
                        st.session_state.bang_diem.append({
                            "Số báo danh": sbd_chinh,
                            "Họ và tên": ho_ten_hs if ho_ten_hs else f"Học sinh {sbd_chinh}",
                            "Mã đề": ma_de_chon,
                            "Điểm Phần I": pt["d1"],
                            "Điểm Phần II": pt["d2"],
                            "Điểm Phần III": pt["d3"],
                            "Tổng điểm": pt["tong"],
                            "Mức đánh giá (THCS)": pt["xep_loai"],
                            "Chi tiết câu sai": pt["tom_tat_loi"],
                            "_bang_doi_chieu": pt["bang_doi_chieu"],
                            "_loi_list": pt["chi_tiet_loi_list"]
                        })
                        st.toast(f"Đã lưu điểm SBD {sbd_chinh}!")

with tab3:
    st.subheader("📊 Báo cáo thống kê theo làn điểm Bộ GD&ĐT (Cấp THCS - Thông tư 22)")
    if st.session_state.bang_diem:
        df_full = pd.DataFrame(st.session_state.bang_diem)
        df_hien_thi = df_full.drop(columns=["_bang_doi_chieu", "_loi_list"])
        tong_hs = len(df_hien_thi)

        # Chỉ số tổng quan
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Tổng số bài thi", tong_hs)
        c2.metric("Điểm trung bình", round(df_hien_thi["Tổng điểm"].mean(), 2))
        c3.metric("Điểm cao nhất", df_hien_thi["Tổng điểm"].max())
        c4.metric("Điểm thấp nhất", df_hien_thi["Tổng điểm"].min())

        st.divider()
        st.write("### 1. Thống kê phân loại theo 4 mức đánh giá cấp THCS")
        
        cac_muc_thcs = [
            "Tốt (8.0 - 10)",
            "Khá (6.5 - < 8.0)",
            "Đạt (5.0 - < 6.5)",
            "Chưa đạt (< 5.0)"
        ]
        du_lieu_lan_diem = []
        for muc in cac_muc_thcs:
            so_luong = int((df_hien_thi["Mức đánh giá (THCS)"] == muc).sum())
            ty_le = round((so_luong / tong_hs) * 100, 2) if tong_hs > 0 else 0.0
            du_lieu_lan_diem.append({
                "Mức đánh giá (Thông tư 22)": muc,
                "Số lượng (HS)": so_luong,
                "Tỷ lệ (%)": f"{ty_le}%"
            })
        
        # Thêm dòng tổng hợp Đạt từ 5.0 trở lên
        so_dat_tro_len = int((df_hien_thi["Tổng điểm"] >= 5.0).sum())
        ty_le_dat_tro_len = round((so_dat_tro_len / tong_hs) * 100, 2) if tong_hs > 0 else 0.0
        du_lieu_lan_diem.append({
            "Mức đánh giá (Thông tư 22)": "TỔNG ĐẠT YÊU CẦU (Từ 5.0 trở lên)",
            "Số lượng (HS)": so_dat_tro_len,
            "Tỷ lệ (%)": f"{ty_le_dat_tro_len}%"
        })

        df_lan_diem = pd.DataFrame(du_lieu_lan_diem)
        
        col_tbl, col_chart = st.columns([1.2, 1])
        with col_tbl:
            st.table(df_lan_diem)
        with col_chart:
            chart_data = pd.DataFrame({
                "Số lượng HS": [d["Số lượng (HS)"] for d in du_lieu_lan_diem[:4]]
            }, index=["Tốt (8-10)", "Khá (6.5-<8)", "Đạt (5-<6.5)", "Chưa đạt (<5)"])
            st.bar_chart(chart_data)

        st.divider()
        st.write("### 2. Bảng điểm tổng hợp & Lỗi sai của cả lớp")
        st.dataframe(df_hien_thi, use_container_width=True)

        # Xuất Excel gồm 2 Sheet: Bảng điểm chi tiết + Báo cáo làn điểm THCS
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            df_hien_thi.to_excel(writer, index=False, sheet_name="BangDiemChiTiet")
            df_lan_diem.to_excel(writer, index=False, sheet_name="ThongKeLanDiem_THCS")

        st.download_button(
            label="📥 Tải về Báo Cáo Excel Đầy Đủ (2 Sheet: Điểm + Làn điểm THCS)",
            data=buf.getvalue(),
            file_name="Bao_Cao_Ket_Qua_Thi_Toan_THCS.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary"
        )

        if st.button("🗑️ Xóa toàn bộ dữ liệu để chấm đợt mới"):
            st.session_state.bang_diem = []
            st.rerun()
    else:
        st.info("Chưa có dữ liệu điểm. Hãy chụp hoặc tải phiếu ở Tab 2.")

with tab4:
    st.subheader("🧑‍🎓 Phiếu đánh giá chi tiết & Phân tích lỗi sai từng học sinh")
    if st.session_state.bang_diem:
        df_full = pd.DataFrame(st.session_state.bang_diem)
        danh_sach_chon = [
            f"{i+1}. SBD: {row['Số báo danh']} - {row['Họ và tên']} (Điểm: {row['Tổng điểm']})"
            for i, row in df_full.iterrows()
        ]
        lua_chon = st.selectbox("Chọn học sinh cần xem phiếu đánh giá chi tiết:", options=danh_sach_chon)
        idx_chon = danh_sach_chon.index(lua_chon)
        hs_data = st.session_state.bang_diem[idx_chon]

        # Thẻ thông tin tổng hợp của học sinh
        st.markdown(f"### Phiếu Kết Quả Bài Làm: **{hs_data['Họ và tên']}** (SBD: `{hs_data['Số báo danh']}` | Mã đề: `{hs_data['Mã đề']}`)")
        
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Tổng điểm", f"{hs_data['Tổng điểm']} đ")
        k2.metric("Mức đánh giá", hs_data["Mức đánh giá (THCS)"].split(" ")[0])
        k3.metric("Phần I (TN)", f"{hs_data['Điểm Phần I']} đ")
        k4.metric("Phần II (Đ/S)", f"{hs_data['Điểm Phần II']} đ")
        k5.metric("Phần III (TLN)", f"{hs_data['Điểm Phần III']} đ")

        st.divider()
        col_loi, col_full = st.columns([1, 1.3])
        with col_loi:
            st.write("#### ❌ Danh sách các câu làm sai cần rút kinh nghiệm")
            if hs_data["_loi_list"]:
                for idx_l, loi in enumerate(hs_data["_loi_list"], 1):
                    st.error(f"**{idx_l}.** {loi}")
            else:
                st.success("🎉 Xuất sắc! Học sinh làm đúng tất cả các câu hỏi trong đề.")

            # Nhận xét tự động gợi ý cho giáo viên
            st.write("#### 💬 Nhận xét gợi ý cho giáo viên")
            diem_so = hs_data["Tổng điểm"]
            if diem_so >= 8.0:
                nhan_xet = "Nắm vững kiến thức trọng tâm và kỹ năng giải toán tốt. Cần rà soát lại các lỗi sai nhỏ (nếu có) để đạt điểm tối đa."
            elif diem_so >= 6.5:
                nhan_xet = "Đạt mức Khá, làm tốt các câu hỏi nhận biết và thông hiểu. Cần luyện thêm các câu vận dụng ở Phần II và Phần III."
            elif diem_so >= 5.0:
                nhan_xet = "Đạt yêu cầu chuẩn kiến thức kỹ năng cơ bản. Cần ôn tập kỹ hơn các dạng bài nền tảng ở Phần I và tránh mất điểm do tô sai quy cách."
            else:
                nhan_xet = "Chưa đạt yêu cầu. Giáo viên cần phụ đạo lại kiến thức cơ bản từng chuyên đề và hướng dẫn học sinh cách kiểm tra lại bài làm."
            st.info(nhan_xet)

        with col_full:
            st.write("#### 📋 Bảng đối chiếu chi tiết toàn bộ bài làm")
            df_doi_chieu = pd.DataFrame(hs_data["_bang_doi_chieu"])
            loc_chi_sai = st.checkbox("Chỉ hiển thị những câu làm sai / thiếu ý", value=True)
            if loc_chi_sai:
                df_doi_chieu = df_doi_chieu[~df_doi_chieu["Kết quả"].str.contains("✅")]
            st.dataframe(df_doi_chieu, use_container_width=True, height=420)
    else:
        st.info("Chưa có dữ liệu học sinh. Hãy chụp hoặc tải phiếu ở Tab 2 và bấm 'Lưu vào Bảng tổng kết'.")

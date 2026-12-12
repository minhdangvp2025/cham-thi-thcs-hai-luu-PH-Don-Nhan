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
    """Tạo file Excel mẫu chuẩn cho nhiều mã đề"""
    cols = ["MaDe"] + [f"P1_C{i}" for i in range(1, 41)] + [f"P2_C{i}" for i in range(1, 9)] + [f"P3_C{i}" for i in range(1, 7)]
    row_101 = ["0101"] + ["A", "B", "C", "D"] * 10 + ["ĐSĐS"] * 8 + ["-1,5", "12,5", "0,75", "2026", "-12", "100"]
    row_102 = ["0102"] + ["D", "C", "B", "A"] * 10 + ["SĐSĐ"] * 8 + ["2026", "0,75", "-1,5", "12,5", "100", "-12"]
    df = pd.DataFrame([row_101, row_102], columns=cols)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="DapAn")
    return buf.getvalue()

def doc_excel_dap_an(uploaded_file):
    """Đọc toàn bộ mã đề từ file Excel giáo viên tải lên"""
    df = pd.read_excel(uploaded_file, dtype=str)
    df.columns = [str(c).strip() for c in df.columns]
    kho_moi = {}
    for _, row in df.iterrows():
        ma_de = str(row.get("MaDe", "")).strip()
        if not ma_de or ma_de.lower() == "nan":
            continue
        ma_de = ma_de.zfill(4) if ma_de.isdigit() and len(ma_de) < 4 else ma_de

        p1 = {}
        for i in range(1, 41):
            val = str(row.get(f"P1_C{i}", "")).strip().upper()
            p1[i] = val if val in ["A", "B", "C", "D"] else ""

        p2 = {}
        for i in range(1, 9):
            val = str(row.get(f"P2_C{i}", "")).strip().upper()
            val = val.replace("D", "Đ")
            p2[i] = list(val[:4]) if len(val) >= 4 else ['-', '-', '-', '-']

        p3 = {}
        for i in range(1, 7):
            val = str(row.get(f"P3_C{i}", "")).strip()
            p3[i] = "" if val.lower() == "nan" else val

        kho_moi[ma_de] = {"Phan1": p1, "Phan2": p2, "Phan3": p3}
    return kho_moi

# ==========================================
# HÀM XỬ LÝ ẢNH & TỰ ĐỘNG CĂN CHỈNH 4 GÓC CAMERA
# ==========================================
def sap_xep_4_goc(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]      # Trên - Trái
    rect[2] = pts[np.argmax(s)]      # Dưới - Phải
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]   # Trên - Phải
    rect[3] = pts[np.argmax(diff)]   # Dưới - Trái
    return rect

def can_chinh_phieu_tu_dong(image_bgr):
    """Tự động phát hiện 4 ô vuông đen ngoài cùng của phiếu khi chụp nghiêng và nắn phẳng"""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray)
    blurred = cv2.GaussianBlur(gray_eq, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 51, 15)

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
                if 0.70 <= aspect_ratio <= 1.30 and solidity > 0.80:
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
        rect = sap_xep_4_goc(pts)
        cv2.polylines(debug_img, [rect.astype(np.int32)], True, (0, 0, 255), 4)
        for p in rect:
            cv2.circle(debug_img, (int(p[0]), int(p[1])), 10, (255, 0, 0), -1)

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
    warped_eq = clahe.apply(warped_gray)
    warped_thresh = cv2.adaptiveThreshold(cv2.GaussianBlur(warped_eq, (5, 5), 0), 255,
                                          cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 15)
    return warped_thresh, warped_color, debug_img, da_can_chinh

def quet_luoi_o_tron(thresh_img, color_img, x_start, y_start, w_box, h_box, rows, cols, nguong=0.45):
    cell_w = w_box / cols
    cell_h = h_box / rows
    ket_qua = []

    for r in range(rows):
        row_selected = []
        for c in range(cols):
            margin_x = int(cell_w * 0.22)
            margin_y = int(cell_h * 0.22)
            x1 = int(x_start + c * cell_w) + margin_x
            y1 = int(y_start + r * cell_h) + margin_y
            x2 = int(x_start + (c + 1) * cell_w) - margin_x
            y2 = int(y_start + (r + 1) * cell_h) - margin_y

            roi = thresh_img[y1:y2, x1:x2]
            total = roi.shape[0] * roi.shape[1]
            if total > 0 and (cv2.countNonZero(roi) / total) >= nguong:
                row_selected.append(c)
                cv2.rectangle(color_img, (x1, y1), (x2, y2), (0, 220, 0), 2)
        ket_qua.append(row_selected)
    return ket_qua

def doc_phieu_phu_tho(image_bgr):
    thresh, color_img, debug_img, da_can_chinh = can_chinh_phieu_tu_dong(image_bgr)

    # 1. Số báo danh (9 cột x 10 hàng)
    sbd_grid = quet_luoi_o_tron(thresh, color_img, 735, 215, 235, 290, 10, 9)
    sbd = "".join([str([r for r in range(10) if c in sbd_grid[r]][0])
                   if len([r for r in range(10) if c in sbd_grid[r]]) == 1 else "?" for c in range(9)])

    # 2. Mã đề (4 cột x 10 hàng)
    made_grid = quet_luoi_o_tron(thresh, color_img, 995, 215, 110, 290, 10, 4)
    ma_de = "".join([str([r for r in range(10) if c in made_grid[r]][0])
                     if len([r for r in range(10) if c in made_grid[r]]) == 1 else "?" for c in range(4)])

    # 3. Phần I (40 câu)
    phan_1 = {}
    labels_p1 = ['A', 'B', 'C', 'D']
    x_offsets_p1 = [105, 365, 625, 885]
    for block_idx, x_off in enumerate(x_offsets_p1):
        grid = quet_luoi_o_tron(thresh, color_img, x_off, 575, 195, 330, 10, 4)
        for r in range(10):
            cau_so = block_idx * 10 + r + 1
            phan_1[cau_so] = labels_p1[grid[r][0]] if len(grid[r]) == 1 else ""

    # 4. Phần II (8 câu Đúng/Sai)
    phan_2 = {}
    for c_idx in range(8):
        x_off = 105 + c_idx * 128
        grid = quet_luoi_o_tron(thresh, color_img, x_off, 1020, 85, 125, 4, 2)
        phan_2[c_idx + 1] = [('Đ' if grid[r][0] == 0 else 'S') if len(grid[r]) == 1 else '-' for r in range(4)]

    # 5. Phần III (6 câu Trả lời ngắn)
    phan_3 = {}
    ky_tu_p3 = ['-', ',', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
    for c_idx in range(6):
        x_off = 105 + c_idx * 172
        grid = quet_luoi_o_tron(thresh, color_img, x_off, 1235, 130, 350, 12, 4)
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
# HÀM CHẤM ĐIỂM CHUẨN MÔN TOÁN
# ==========================================
def cham_diem_bai_lam(bai_lam, da_chuan, d_p1=0.25, d_p3=0.5):
    dung_p1 = sum(1 for k, v in da_chuan["Phan1"].items() if bai_lam["Phan1"].get(k) == v)
    diem_1 = dung_p1 * d_p1

    thang_p2 = {0: 0.0, 1: 0.1, 2: 0.25, 3: 0.5, 4: 1.0}
    diem_2 = 0.0
    for cau, ds_chuan in da_chuan["Phan2"].items():
        ds_hs = bai_lam["Phan2"].get(cau, [])
        so_y_dung = sum(1 for i in range(4) if i < len(ds_hs) and ds_hs[i] == ds_chuan[i])
        diem_2 += thang_p2[so_y_dung]

    dung_p3 = 0
    for cau, val_chuan in da_chuan["Phan3"].items():
        val_hs = bai_lam["Phan3"].get(cau, "").replace(",", ".").strip()
        if val_hs != "" and val_hs == str(val_chuan).replace(",", ".").strip():
            dung_p3 += 1
    diem_3 = dung_p3 * d_p3

    tong = round(diem_1 + diem_2 + diem_3, 2)
    return round(diem_1, 2), round(diem_2, 2), round(diem_3, 2), tong

# ==========================================
# GIAO DIỆN CHÍNH CỦA PHẦN MỀM
# ==========================================
with st.sidebar:
    st.header("📱 Kết nối Điện thoại")
    ip_may = lay_ip_noi_bo()
    url_dien_thoai = f"http://{ip_may}:8501"
    st.image(tao_qr_ket_noi(url_dien_thoai), caption="Quét mã QR bằng Camera điện thoại (khi chạy nội bộ)")
    st.code(url_dien_thoai)
    st.caption("Nếu dùng trên Streamlit Cloud, hãy mở bằng Safari (iPhone) hoặc Chrome (Android).")
    
    st.divider()
    st.subheader("⚙️ Hệ thống")
    if st.button("🔴 Thoát & Tắt phần mềm", use_container_width=True):
        st.warning("Đang tắt phần mềm chạy ngầm... Thầy/cô có thể đóng tab trình duyệt này.")
        time.sleep(1)
        tat_hoan_toan_phan_mem()

st.title("📝 Phần Mềm Chấm Thi Trắc Nghiệm Toán (Mẫu Sở GDĐT Phú Thọ)")

tab1, tab2, tab3 = st.tabs(["1️⃣ Nhập Đáp Án (Excel / Thủ Công)", "2️⃣ Chụp & Tự Căn Chỉnh Phiếu", "3️⃣ Bảng Tổng Kết & Xuất Excel"])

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
    
    # Nút kích hoạt xin quyền Camera trực tiếp từ trình duyệt (HTML5/JS)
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
        st.caption("Trên điện thoại: Bấm nút **Browse files** bên dưới -> Chọn **Chụp ảnh (Camera)** để chụp từng tờ, hoặc chọn nhiều ảnh đã chụp sẵn trong thư viện.")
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
                kq = doc_phieu_phu_tho(img_bgr)

                if kq["DaCanChinh"]:
                    st.success("✅ Đã tự động bắt đủ 4 góc định vị và nắn phẳng phiếu chuẩn xác!")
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
                    d1, d2, d3, tong = cham_diem_bai_lam(kq, da, st.session_state.diem_p1, st.session_state.diem_p3)

                    st.metric("TỔNG ĐIỂM BÀI THI", f"{tong} điểm")
                    sbd_chinh = st.text_input("Số báo danh:", value=kq["SBD"], key=f"sbd_{idx}_{f.name}")
                    st.write(f"- **Phần I:** `{d1}` đ | **Phần II:** `{d2}` đ | **Phần III:** `{d3}` đ")
                    st.write("**Phần III đọc được:**", kq["Phan3"])

                    if st.button("✅ Lưu vào Bảng tổng kết", key=f"save_{idx}_{f.name}", type="primary"):
                        st.session_state.bang_diem.append({
                            "Số báo danh": sbd_chinh,
                            "Mã đề": ma_de_chon,
                            "Điểm Phần I": d1,
                            "Điểm Phần II": d2,
                            "Điểm Phần III": d3,
                            "Tổng điểm": tong
                        })
                        st.toast(f"Đã lưu điểm SBD {sbd_chinh} (Mã đề {ma_de_chon})!")

with tab3:
    st.subheader("Bảng tổng kết kết quả thi")
    if st.session_state.bang_diem:
        df = pd.DataFrame(st.session_state.bang_diem)
        st.dataframe(df, use_container_width=True)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Số bài đã chấm", len(df))
        m2.metric("Điểm trung bình", round(df["Tổng điểm"].mean(), 2))
        m3.metric("Điểm cao nhất", df["Tổng điểm"].max())
        m4.metric("Điểm thấp nhất", df["Tổng điểm"].min())

        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="KetQuaChamThi")

        st.download_button(
            label="📥 Tải về File Excel Tổng Kết (.xlsx)",
            data=buf.getvalue(),
            file_name="Ket_Qua_Cham_Thi_Toan_PhuTho.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary"
        )

        if st.button("🗑️ Xóa toàn bộ danh sách để chấm đợt mới"):
            st.session_state.bang_diem = []
            st.rerun()
    else:
        st.info("Chưa có dữ liệu điểm. Hãy chụp hoặc tải phiếu ở Tab 2.")

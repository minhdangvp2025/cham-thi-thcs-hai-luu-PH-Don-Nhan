import streamlit as st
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

st.set_page_config(page_title="Chấm Thi Trắc Nghiệm QM - Phú Thọ", page_icon="📱", layout="wide")

if 'danh_sach_bai_cham' not in st.session_state:
    st.session_state.danh_sach_bai_cham = {
        "Kiểm tra Toán - Đợt 1": {
            "kho_dap_an": {},
            "khay_anh_cho": [],
            "ket_qua_hs": [],
            "diem_p1": 0.25,
            "diem_p3": 0.50
        }
    }
if 'bai_cham_hien_tai' not in st.session_state:
    st.session_state.bai_cham_hien_tai = "Kiểm tra Toán - Đợt 1"
if 'last_cam_hash' not in st.session_state:
    st.session_state.last_cam_hash = ""

# ==========================================
# HÀM HỖ TRỢ KẾT NỐI QR, EXCEL & HỆ THỐNG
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
    qr = qrcode.QRCode(box_size=5, border=2)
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
# BỘ XỬ LÝ ẢNH CHUẨN CAMSCANNER (KHỬ BÓNG + BẮT VIỀN 2 LỚP)
# ==========================================
def sap_xep_4_goc_tu_giac(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]      # Trên - Trái
    rect[2] = pts[np.argmax(s)]      # Dưới - Phải
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]   # Trên - Phải
    rect[3] = pts[np.argmax(diff)]   # Dưới - Trái
    return rect

def lam_net_kieu_camscanner(image_bgr):
    """Khử bóng đổ điện thoại và làm trắng nền giấy giống chế độ Magic Color của CamScanner"""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    # Ước lượng nền chiếu sáng bằng kernel lớn để loại bỏ bóng tay/điện thoại
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 35))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    # Chia ảnh gốc cho nền -> Giấy trắng tinh, nét chữ & bút chì đen sắc nét
    clean_gray = cv2.divide(gray, bg, scale=255)
    # Tăng tương phản nhẹ để giữ trọn chi tiết ô tô
    clean_gray = np.clip((clean_gray.astype(np.float32) - 15) * 1.12, 0, 255).astype(np.uint8)
    clean_bgr = cv2.cvtColor(clean_gray, cv2.COLOR_GRAY2BGR)
    return clean_gray, clean_bgr

def tim_khung_to_giay_camscanner(image_bgr):
    """Lớp 1: Tìm 4 góc mép ngoài của tờ giấy A4 trên nền bàn (giống CamScanner)"""
    h, w = image_bgr.shape[:2]
    scale = 800.0 / max(h, w)
    small = cv2.resize(image_bgr, (int(w * scale), int(h * scale)))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    # Dùng Canny kết hợp đóng khe hở viền giấy
    edged = cv2.Canny(blur, 40, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edged = cv2.dilate(edged, kernel, iterations=2)

    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    min_paper_area = (small.shape[0] * small.shape[1]) * 0.25
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > min_paper_area:
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) == 4:
                pts = approx.reshape(4, 2).astype("float32") / scale
                rect = sap_xep_4_goc_tu_giac(pts)
                dst = np.array([[0, 0], [1200, 0], [1200, 1700], [0, 1700]], dtype="float32")
                M = cv2.getPerspectiveTransform(rect, dst)
                return cv2.warpPerspective(image_bgr, M, (1200, 1700)), True
    return image_bgr, False

def tim_4_goc_o_vuong_den(pts, w_img, h_img):
    corners_ref = np.array([[0, 0], [w_img, 0], [w_img, h_img], [0, h_img]], dtype="float32")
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

def can_chinh_phieu_camscanner(image_bgr):
    """Quy trình quét 2 lớp: Cắt viền giấy CamScanner -> Khóa 4 ô vuông đen -> Khử bóng làm nét"""
    # Bước 1: Cắt khung tờ giấy khỏi mặt bàn
    paper_img, tim_thay_giay = tim_khung_to_giay_camscanner(image_bgr)

    # Bước 2: Khử bóng đổ và làm trắng nền giấy
    clean_gray, clean_bgr = lam_net_kieu_camscanner(paper_img)
    _, thresh = cv2.threshold(clean_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Bước 3: Khóa chuẩn 4 ô vuông đen định vị trên mặt phiếu
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h_img, w_img = clean_gray.shape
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
                        cac_o_vuong.append([int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])])

    width, height = 1200, 1700
    da_khoa_4_goc = False
    if len(cac_o_vuong) >= 4:
        pts = np.array(cac_o_vuong, dtype="float32")
        rect = tim_4_goc_o_vuong_den(pts, w_img, h_img)
        dst = np.array([[35, 35], [width - 35, 35], [width - 35, height - 35], [35, height - 35]], dtype="float32")
        M_warp = cv2.getPerspectiveTransform(rect, dst)
        warped_color = cv2.warpPerspective(clean_bgr, M_warp, (width, height))
        da_khoa_4_goc = True
    else:
        warped_color = cv2.resize(clean_bgr, (width, height))

    warped_gray = cv2.cvtColor(warped_color, cv2.COLOR_BGR2GRAY)
    _, warped_thresh = cv2.threshold(warped_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return warped_thresh, warped_color, (da_khoa_4_goc or tim_thay_giay)

# ==========================================
# HÀM ĐỌC LƯỚI OMR & CHẤM ĐIỂM
# ==========================================
def quet_luoi_va_lay_tam(thresh_img, x_start, y_start, w_box, h_box, rows, cols, nguong_to=0.52):
    cell_w = w_box / cols
    cell_h = h_box / rows
    ket_qua = []
    tam_cac_o = {}

    for r in range(rows):
        row_selected = []
        for c in range(cols):
            cx = int(x_start + (c + 0.5) * cell_w)
            cy = int(y_start + (r + 0.5) * cell_h)
            tam_cac_o[(r, c)] = (cx, cy)

            margin_x = int(cell_w * 0.28)
            margin_y = int(cell_h * 0.28)
            x1 = int(x_start + c * cell_w) + margin_x
            y1 = int(y_start + r * cell_h) + margin_y
            x2 = int(x_start + (c + 1) * cell_w) - margin_x
            y2 = int(y_start + (r + 1) * cell_h) - margin_y

            roi = thresh_img[y1:y2, x1:x2]
            total = roi.shape[0] * roi.shape[1]
            if total > 0 and (cv2.countNonZero(roi) / total) >= nguong_to:
                row_selected.append(c)
        ket_qua.append(row_selected)
    return ket_qua, tam_cac_o

def doc_nhanh_sbd_made_va_scan(image_bgr, do_nhay=0.52):
    thresh, scan_img, da_can_chinh = can_chinh_phieu_camscanner(image_bgr)
    sbd_grid, _ = quet_luoi_va_lay_tam(thresh, 735, 215, 235, 290, 10, 9, do_nhay)

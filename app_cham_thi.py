import streamlit as st
import streamlit.components.v1 as components
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import io
import os
import base64
import signal
import time
import socket
import qrcode
import hashlib
import fitz  # PyMuPDF - đọc siêu tốc file PDF nhiều trang (1000+ trang)

st.set_page_config(page_title="Hệ Thống Quét & Chấm Thi Trực Tiếp (1000+ Bài) - Phú Thọ", page_icon="📱", layout="wide")

# Khởi tạo trạng thái lưu trữ
if 'danh_sach_bai_cham' not in st.session_state:
    st.session_state.danh_sach_bai_cham = {
        "Kỳ thi Toán - Đợt 1": {
            "kho_dap_an": {},
            "ds_thi_sinh": {},
            "ket_qua_hs": [],
            "diem_p1": 0.25,
            "diem_p3": 0.50
        }
    }
if 'bai_cham_hien_tai' not in st.session_state:
    st.session_state.bai_cham_hien_tai = "Kỳ thi Toán - Đợt 1"
if 'last_cam_hash' not in st.session_state:
    st.session_state.last_cam_hash = ""
if 'processed_hashes' not in st.session_state:
    st.session_state.processed_hashes = set()
if 'bai_vua_cham' not in st.session_state:
    st.session_state.bai_vua_cham = None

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

def tao_file_excel_thi_sinh_mau():
    df = pd.DataFrame([
        {"SBD": "000000101", "HoTen": "Nguyễn Văn An", "Lop": "9A1"},
        {"SBD": "000000102", "HoTen": "Trần Thị Bình", "Lop": "9A1"},
        {"SBD": "000000103", "HoTen": "Lê Hoàng Cường", "Lop": "9A2"}
    ])
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="DanhSachThiSinh")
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

def doc_excel_thi_sinh(uploaded_file):
    df = pd.read_excel(uploaded_file, dtype=str)
    df.columns = [str(c).strip() for c in df.columns]
    ds = {}
    for _, row in df.iterrows():
        sbd = str(row.get("SBD", "")).strip()
        if not sbd or sbd.lower() == "nan":
            continue
        sbd_chuan = sbd.zfill(9) if sbd.isdigit() and len(sbd) < 9 else sbd
        ho_ten = str(row.get("HoTen", "")).strip()
        lop = str(row.get("Lop", "")).strip()
        ds[sbd_chuan] = {
            "HoTen": ho_ten if ho_ten.lower() != "nan" else "",
            "Lop": lop if lop.lower() != "nan" else ""
        }
    return ds

# ==========================================
# LÕI QUÉT CAMSCANNER 2 LỚP + CHẤM ĐIỂM TỨC THÌ (REAL-TIME)
# ==========================================
def sap_xep_4_goc_tu_giac(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def lam_net_kieu_camscanner(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 35))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    clean_gray = cv2.divide(gray, bg, scale=255)
    clean_gray = np.clip((clean_gray.astype(np.float32) - 15) * 1.12, 0, 255).astype(np.uint8)
    clean_bgr = cv2.cvtColor(clean_gray, cv2.COLOR_GRAY2BGR)
    return clean_gray, clean_bgr

def tim_khung_to_giay_camscanner(image_bgr):
    h, w = image_bgr.shape[:2]
    scale = 800.0 / max(h, w)
    small = cv2.resize(image_bgr, (int(w * scale), int(h * scale)))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)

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
    paper_img, tim_thay_giay = tim_khung_to_giay_camscanner(image_bgr)
    clean_gray, clean_bgr = lam_net_kieu_camscanner(paper_img)
    _, thresh = cv2.threshold(clean_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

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

def doc_chuoi_theo_cot(grid, so_cot):
    ket_qua = ""
    for col in range(so_cot):
        cac_hang_chon = [str(r) for r in range(10) if col in grid[r]]
        if len(cac_hang_chon) == 1:
            ket_qua += cac_hang_chon[0]
        else:
            ket_qua += "?"
    return ket_qua

def quet_va_cham_truc_tiep_1_buoc(image_bgr, kho_dap_an, ds_thi_sinh, d_p1=0.25, d_p3=0.5, do_nhay=0.52):
    """Hàm hợp nhất: Quét CamScanner + Giải mã OMR + Chấm điểm ngay lập tức trong 1 bước duy nhất"""
    thresh, color_img, da_can_chinh = can_chinh_phieu_camscanner(image_bgr)

    # 1. Đọc SBD & Mã đề
    sbd_grid, _ = quet_luoi_va_lay_tam(thresh, 735, 215, 235, 290, 10, 9, do_nhay)
    sbd = doc_chuoi_theo_cot(sbd_grid, 9)

    made_grid, _ = quet_luoi_va_lay_tam(thresh, 995, 215, 110, 290, 10, 4, do_nhay)
    ma_de_doc = doc_chuoi_theo_cot(made_grid, 4)

    ds_ma_de = list(kho_dap_an.keys())
    ma_de_dung = ma_de_doc if ma_de_doc in kho_dap_an else ds_ma_de[0]
    da_chuan = kho_dap_an[ma_de_dung]

    # Ghép họ tên & lớp nếu có danh sách thí sinh
    info_ts = ds_thi_sinh.get(sbd, {})
    ho_ten = info_ts.get("HoTen", "") if info_ts.get("HoTen") else f"Thí sinh {sbd}"
    lop = info_ts.get("Lop", "")

    chi_tiet_loi = []
    bang_doi_chieu = []
    cau_sai_ids = []

    # 2. Phần I (40 câu)
    labels_p1 = ['A', 'B', 'C', 'D']
    x_offsets_p1 = [105, 365, 625, 885]
    dung_p1 = 0
    for block_idx, x_off in enumerate(x_offsets_p1):
        grid, centers = quet_luoi_va_lay_tam(thresh, x_off, 575, 195, 330, 10, 4, do_nhay)
        for r in range(10):
            cau_so = block_idx * 10 + r + 1
            chuan = da_chuan["Phan1"].get(cau_so, "")
            if not chuan:
                continue
            c_chuan = labels_p1.index(chuan)
            hs = labels_p1[grid[r][0]] if len(grid[r]) == 1 else ""

            if hs == chuan:
                dung_p1 += 1
                cv2.circle(color_img, centers[(r, c_chuan)], 14, (0, 200, 0), 3)
            else:
                cv2.circle(color_img, centers[(r, c_chuan)], 14, (0, 215, 255), 3)
                for c_sai in grid[r]:
                    cv2.circle(color_img, centers[(r, c_sai)], 14, (0, 0, 255), 3)
                chi_tiet_loi.append(f"P1-Câu {cau_so} (Chọn: {hs if hs else 'Trống'} | Đúng: {chuan})")
                cau_sai_ids.append(f"Phần I - Câu {cau_so}")

            bang_doi_chieu.append({
                "Phần": "Phần I", "Câu": f"Câu {cau_so}",
                "HS trả lời": hs if hs else "(Trống)", "Đáp án đúng": chuan,
                "Kết quả": "✅ Đúng" if hs == chuan else "❌ Sai"
            })
    diem_1 = round(dung_p1 * d_p1, 2)

    # 3. Phần II (8 câu Đúng/Sai)
    thang_p2 = {0: 0.0, 1: 0.1, 2: 0.25, 3: 0.5, 4: 1.0}
    diem_2 = 0.0
    nhan_y = ['a', 'b', 'c', 'd']
    for c_idx in range(8):
        cau = c_idx + 1
        ds_chuan = da_chuan["Phan2"].get(cau, [])
        if not ds_chuan or all(x == '-' for x in ds_chuan):
            continue
        x_off = 105 + c_idx * 128
        grid, centers = quet_luoi_va_lay_tam(thresh, x_off, 1020, 85, 125, 4, 2, do_nhay)
        so_y_dung = 0
        y_sai = []
        ds_hs_str = ""
        for r in range(4):
            hs_i = ('Đ' if grid[r][0] == 0 else 'S') if len(grid[r]) == 1 else '-'
            ds_hs_str += hs_i
            chuan_i = ds_chuan[r]
            c_chuan = 0 if chuan_i == 'Đ' else 1
            if hs_i == chuan_i:
                so_y_dung += 1
                cv2.circle(color_img, centers[(r, c_chuan)], 12, (0, 200, 0), 3)
            else:
                cv2.circle(color_img, centers[(r, c_chuan)], 12, (0, 215, 255), 3)
                for c_sai in grid[r]:
                    cv2.circle(color_img, centers[(r, c_sai)], 12, (0, 0, 255), 3)
                y_sai.append(f"{nhan_y[r]}({hs_i}->{chuan_i})")
        diem_2 += thang_p2[so_y_dung]
        if y_sai:
            chi_tiet_loi.append(f"P2-Câu {cau} sai ý: {', '.join(y_sai)}")
            cau_sai_ids.append(f"Phần II - Câu {cau}")
        bang_doi_chieu.append({
            "Phần": "Phần II", "Câu": f"Câu {cau}",
            "HS trả lời": ds_hs_str, "Đáp án đúng": "".join(ds_chuan),
            "Kết quả": "✅ Đúng cả 4 ý" if so_y_dung == 4 else f"⚠️ Đúng {so_y_dung}/4 ý"
        })
    diem_2 = round(diem_2, 2)

    # 4. Phần III (6 câu Trả lời ngắn)
    ky_tu_p3 = ['-', ',', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
    dung_p3 = 0
    for c_idx in range(6):
        cau = c_idx + 1
        val_chuan = str(da_chuan["Phan3"].get(cau, "")).strip()
        if not val_chuan:
            continue
        x_off = 105 + c_idx * 172
        grid, centers = quet_luoi_va_lay_tam(thresh, x_off, 1235, 130, 350, 12, 4, do_nhay)
        chuoi = ""
        for col in range(4):
            sel = [ky_tu_p3[r] for r in range(12) if col in grid[r]]
            if len(sel) == 1:
                chuoi += sel[0]
            elif len(sel) == 0:
                break
            else:
                chuoi += "?"

        is_ok = (chuoi.replace(",", ".") != "" and chuoi.replace(",", ".") == val_chuan.replace(",", "."))
        if is_ok:
            dung_p3 += 1
        else:
            chi_tiet_loi.append(f"P3-Câu {cau} (Ghi: {chuoi if chuoi else 'Trống'} | Đúng: {val_chuan})")
            cau_sai_ids.append(f"Phần III - Câu {cau}")

        for r in range(12):
            for col in grid[r]:
                mau = (0, 200, 0) if is_ok else (0, 0, 255)
                cv2.circle(color_img, centers[(r, col)], 11, mau, 3)

        bang_doi_chieu.append({
            "Phần": "Phần III", "Câu": f"Câu {cau}",
            "HS trả lời": chuoi if chuoi else "(Trống)", "Đáp án đúng": val_chuan,
            "Kết quả": "✅ Đúng" if is_ok else "❌ Sai"
        })
    diem_3 = round(dung_p3 * d_p3, 2)
    tong = round(diem_1 + diem_2 + diem_3, 2)

    # Cảnh báo kỹ thuật nếu có
    canh_bao = []
    if not da_can_chinh:
        canh_bao.append("Lệch góc")
    if "?" in sbd:
        canh_bao.append("SBD mờ")
    if "?" in ma_de_doc or ma_de_doc not in kho_dap_an:
        canh_bao.append("Mã đề lạ/mờ")

    # Đóng dấu kết quả trực tiếp lên phiếu
    cv2.rectangle(color_img, (40, 20), (680, 125), (255, 255, 255), -1)
    cv2.rectangle(color_img, (40, 20), (680, 125), (0, 128, 0), 3)
    cv2.putText(color_img, f"DIEM: {tong} d  |  Ma de: {ma_de_dung}", (55, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 0, 220), 3)
    cv2.putText(color_img, f"P1: {diem_1}d  |  P2: {diem_2}d  |  P3: {diem_3}d  |  SBD: {sbd}", (55, 108),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2)

    # Nén ảnh đã chấm xuống JPEG chuẩn nhẹ (~65KB) để chịu tải 1000+ bài
    small_graded = cv2.resize(color_img, (720, 1020))
    _, enc_jpg = cv2.imencode(".jpg", small_graded, [int(cv2.IMWRITE_JPEG_QUALITY), 75])

    if tong >= 8.0:
        xep_loai = "Tốt (8.0 - 10)"
    elif tong >= 6.5:
        xep_loai = "Khá (6.5 - < 8.0)"
    elif tong >= 5.0:
        xep_loai = "Đạt (5.0 - < 6.5)"
    else:
        xep_loai = "Chưa đạt (< 5.0)"

    return {
        "id": f"{time.time()}_{sbd}",
        "Số báo danh": sbd,
        "Họ và tên": ho_ten,
        "Lớp": lop,
        "Mã đề": ma_de_dung,
        "Điểm Phần I": diem_1,
        "Điểm Phần II": diem_2,
        "Điểm Phần III": diem_3,
        "Tổng điểm": tong,
        "Mức đánh giá (THCS)": xep_loai,
        "Chi tiết câu sai": "; ".join(chi_tiet_loi) if chi_tiet_loi else "Đúng 100%",
        "Trạng thái quét": "⚠️ " + ", ".join(canh_bao) if canh_bao else "✅ Chuẩn",
        "_canh_bao": canh_bao,
        "_cau_sai_ids": cau_sai_ids,
        "_bang_doi_chieu": bang_doi_chieu,
        "_loi_list": chi_tiet_loi,
        "_graded_jpg": enc_jpg.tobytes()
    }

# ==========================================
# GIAO DIỆN CHÍNH: QUÉT TRỰC TIẾP -> CHẤM LUÔN
# ==========================================
with st.sidebar:
    st.header("🏫 Quản lý Kỳ Thi")
    ds_ten_bai = list(st.session_state.danh_sach_bai_cham.keys())
    bai_chon = st.selectbox("Chọn kỳ / đợt kiểm tra:", options=ds_ten_bai, index=ds_ten_bai.index(st.session_state.bai_cham_hien_tai))
    st.session_state.bai_cham_hien_tai = bai_chon

    ten_bai_moi = st.text_input("Tạo kỳ kiểm tra mới:", placeholder="VD: Khảo sát Toán 9")
    if st.button("➕ Tạo Kỳ Thi Mới", use_container_width=True):
        if ten_bai_moi and ten_bai_moi not in st.session_state.danh_sach_bai_cham:
            st.session_state.danh_sach_bai_cham[ten_bai_moi] = {
                "kho_dap_an": {}, "ds_thi_sinh": {}, "ket_qua_hs": [], "diem_p1": 0.25, "diem_p3": 0.50
            }
            st.session_state.bai_cham_hien_tai = ten_bai_moi
            st.rerun()

    st.divider()
    st.subheader("🎛️ Độ nhạy nhận diện chì")
    do_nhay_to = st.slider("Ngưỡng đậm nét tô:", 0.35, 0.80, 0.52, 0.02)

    st.divider()
    st.subheader("📱 Kết nối nội bộ & Hệ thống")
    ip_may = lay_ip_noi_bo()
    url_lan = f"http://{ip_may}:8501"
    st.image(tao_qr_ket_noi(url_lan), caption="Quét QR khi chạy nội bộ")
    st.code(url_lan)

    if st.button("🔴 Thoát & Tắt phần mềm", use_container_width=True):
        st.warning("Đang đóng phần mềm...")
        time.sleep(1)
        tat_hoan_toan_phan_mem()

du_lieu_bai = st.session_state.danh_sach_bai_cham[st.session_state.bai_cham_hien_tai]
so_da_cham = len(du_lieu_bai["ket_qua_hs"])

st.title(f"📱 Quét & Chấm Trắc Nghiệm Trực Tiếp — {st.session_state.bai_cham_hien_tai}")

tab1, tab2, tab3, tab4 = st.tabs([
    "1️⃣ Đáp Án & Danh Sách Thí Sinh",
    f"2️⃣ Quét & Chấm Ngay ({so_da_cham} bài đã xong)",
    "3️⃣ Báo Cáo Làn Điểm (THCS) & Phổ Điểm",
    "4️⃣ Tra Cứu Từng Học Sinh"
])

with tab1:
    st.subheader("1. Cấu hình thang điểm")
    c1, c2 = st.columns(2)
    du_lieu_bai["diem_p1"] = c1.number_input("Điểm mỗi câu Phần I", value=du_lieu_bai["diem_p1"], step=0.05)
    du_lieu_bai["diem_p3"] = c2.number_input("Điểm mỗi câu Phần III", value=du_lieu_bai["diem_p3"], step=0.05)

    st.divider()
    col_da, col_ts = st.columns(2)
    with col_da:
        st.subheader("2. Nạp kho Đáp án (Bắt buộc trước khi quét)")
        st.download_button(
            label="📥 Tải File Excel Đáp Án Mẫu",
            data=tao_file_excel_dap_an_mau(),
            file_name="Mau_Dap_An_Nhieu_Ma_De.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
        f_excel_da = st.file_uploader("Tải lên Excel Đáp Án (.xlsx)", type=["xlsx"], key="up_da")
        if f_excel_da:
            try:
                kho_moi = doc_excel_dap_an(f_excel_da)
                du_lieu_bai["kho_dap_an"].update(kho_moi)
                st.success(f"✅ Đã nạp **{len(kho_moi)} mã đề**: {', '.join(kho_moi.keys())}")
            except Exception as e:
                st.error(f"Lỗi đọc file đáp án: {e}")

        if du_lieu_bai["kho_dap_an"]:
            st.info(f"📚 Đã sẵn sàng **{len(du_lieu_bai['kho_dap_an'])} mã đề**: {', '.join(du_lieu_bai['kho_dap_an'].keys())}")

    with col_ts:
        st.subheader("3. Nạp Danh sách Thí sinh (Tùy chọn)")
        st.download_button(
            label="📥 Tải File Excel Danh Sách Thí Sinh Mẫu",
            data=tao_file_excel_thi_sinh_mau(),
            file_name="Mau_Danh_Sach_Thi_Sinh.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
        f_excel_ts = st.file_uploader("Tải lên Excel Danh sách thí sinh (.xlsx)", type=["xlsx"], key="up_ts")
        if f_excel_ts:
            try:
                ts_moi = doc_excel_thi_sinh(f_excel_ts)
                du_lieu_bai["ds_thi_sinh"].update(ts_moi)
                st.success(f"✅ Đã nạp **{len(ts_moi)} thí sinh**!")
            except Exception as e:
                st.error(f"Lỗi đọc danh sách thí sinh: {e}")

        if du_lieu_bai["ds_thi_sinh"]:
            st.info(f"🧑‍🎓 Đã có dữ liệu của **{len(du_lieu_bai['ds_thi_sinh'])} thí sinh**.")

with tab2:
    if not du_lieu_bai["kho_dap_an"]:
        st.error("⚠️ Thầy/cô vui lòng sang **Tab 1** nạp file Excel Đáp án trước khi mở máy quét!")
    else:
        st.subheader("Quét trực tiếp trên phần mềm — Bấm chụp là chấm điểm ngay lập tức")
        
        che_do_quet = st.radio(
            "Chọn cách quét:",
            [
                "📸 Quét Camera trực tiếp trên phần mềm (Bấm chụp -> Chấm điểm & Lưu ngay)",
                "📄 Nạp file PDF / Nhiều ảnh đã quét từ máy (Chấm tự động hàng loạt)"
            ],
            horizontal=True
        )

        if che_do_quet == "📸 Quét Camera trực tiếp trên phần mềm (Bấm chụp -> Chấm điểm & Lưu ngay)":
            col_cam, col_res_now = st.columns([1.15, 1])
            with col_cam:
                st.caption("Căn 4 mép tờ phiếu lọt vào khung hình rồi bấm nút Chụp (Bấm 🔄 trên góc camera để chuyển Camera Sau):")
                cam_photo = st.camera_input("Khung quét phiếu trắc nghiệm")
                if cam_photo is not None:
                    raw_bytes = cam_photo.getvalue()
                    photo_hash = hashlib.md5(raw_bytes).hexdigest()
                    if photo_hash != st.session_state.last_cam_hash:
                        st.session_state.last_cam_hash = photo_hash
                        img = Image.open(io.BytesIO(raw_bytes))
                        img_bgr = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
                        kq = quet_va_cham_truc_tiep_1_buoc(
                            img_bgr, du_lieu_bai["kho_dap_an"], du_lieu_bai["ds_thi_sinh"],
                            du_lieu_bai["diem_p1"], du_lieu_bai["diem_p3"], do_nhay_to
                        )
                        du_lieu_bai["ket_qua_hs"].append(kq)
                        st.session_state.bai_vua_cham = kq
                        st.toast(f"✅ Đã chấm xong SBD {kq['Số báo danh']}: {kq['Tổng điểm']} điểm!")
                        st.rerun()

            with col_res_now:
                st.write("#### ⚡ Kết quả bài vừa quét xong:")
                bai_moi_nhat = st.session_state.bai_vua_cham
                if bai_moi_nhat is not None:
                    st.metric(
                        label=f"SBD: {bai_moi_nhat['Số báo danh']} | Mã đề: {bai_moi_nhat['Mã đề']}",
                        value=f"{bai_moi_nhat['Tổng điểm']} điểm",
                        delta=bai_moi_nhat['Mức đánh giá (THCS)']
                    )
                    st.image(bai_moi_nhat["_graded_jpg"], caption="Xanh: Đúng | Đỏ: Sai | Vàng: Đáp án đúng", use_container_width=True)
                    if st.button("🗑️ Xóa bài vừa chụp này (nếu chụp lỗi)", use_container_width=True):
                        if du_lieu_bai["ket_qua_hs"] and du_lieu_bai["ket_qua_hs"][-1]["id"] == bai_moi_nhat["id"]:
                            du_lieu_bai["ket_qua_hs"].pop()
                        st.session_state.bai_vua_cham = None
                        st.rerun()
                else:
                    st.info("Đưa phiếu vào khung camera bên trái và bấm **Take Photo** — điểm số và phiếu đã chấm sẽ hiện ngay tại đây!")

        else:
            st.caption("Hỗ trợ tải lên file **PDF nhiều trang** (từ ứng dụng scan điện thoại) hoặc chọn **nhiều ảnh cùng lúc** — phần mềm tự động tách từng trang và chấm điểm ngay:")
            with st.form("form_cham_pdf_anh", clear_on_submit=True):
                up_files = st.file_uploader(
                    "Chọn file PDF (nhiều trang) hoặc nhiều ảnh phiếu (.pdf, .jpg, .png)",
                    type=["pdf", "jpg", "jpeg", "png"],
                    accept_multiple_files=True
                )
                if st.form_submit_button("⚡ QUÉT & CHẤM ĐIỂM NGAY LẬP TỨC", type="primary", use_container_width=True) and up_files:
                    p_bar = st.progress(0)
                    txt_st = st.empty()
                    danh_sach_anh_bgr = []

                    # Tách trang nếu là PDF, giữ nguyên nếu là ảnh
                    for f in up_files:
                        raw_b = f.read()
                        f_hash = hashlib.md5(raw_b).hexdigest()
                        if f_hash in st.session_state.processed_hashes:
                            continue
                        st.session_state.processed_hashes.add(f_hash)

                        if f.name.lower().endswith(".pdf"):
                            doc = fitz.open(stream=raw_b, filetype="pdf")
                            for page in doc:
                                pix = page.get_pixmap(dpi=150)
                                img_np = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                                if pix.n == 4:
                                    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGBA2BGR)
                                else:
                                    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                                danh_sach_anh_bgr.append(img_bgr)
                        else:
                            img = Image.open(io.BytesIO(raw_b))
                            img_bgr = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
                            danh_sach_anh_bgr.append(img_bgr)

                    tong_trang = len(danh_sach_anh_bgr)
                    for idx_p, img_bgr in enumerate(danh_sach_anh_bgr):
                        kq = quet_va_cham_truc_tiep_1_buoc(
                            img_bgr, du_lieu_bai["kho_dap_an"], du_lieu_bai["ds_thi_sinh"],
                            du_lieu_bai["diem_p1"], du_lieu_bai["diem_p3"], do_nhay_to
                        )
                        du_lieu_bai["ket_qua_hs"].append(kq)
                        st.session_state.bai_vua_cham = kq
                        if idx_p % 5 == 0 or idx_p == tong_trang - 1:
                            p_bar.progress((idx_p + 1) / max(1, tong_trang))
                            txt_st.text(f"Đang quét & chấm bài {idx_p + 1}/{tong_trang}...")

                    st.success(f"🎉 Đã quét và chấm xong **{tong_trang} bài thi**!")
                    time.sleep(1)
                    st.rerun()

        # Bảng danh sách các bài vừa chấm ngay bên dưới để kiểm soát nhanh
        if du_lieu_bai["ket_qua_hs"]:
            st.divider()
            st.subheader(f"📋 Danh sách {len(du_lieu_bai['ket_qua_hs'])} bài đã chấm (Tự động cập nhật)")
            df_live = pd.DataFrame(du_lieu_bai["ket_qua_hs"])
            cols_show = ["Số báo danh", "Họ và tên", "Lớp", "Mã đề", "Điểm Phần I", "Điểm Phần II", "Điểm Phần III", "Tổng điểm", "Trạng thái quét"]
            st.dataframe(df_live[cols_show].iloc[::-1], use_container_width=True, height=280)

with tab3:
    st.subheader("📊 Báo cáo làn điểm đánh giá cấp THCS (Thông tư 22) & Phân tích câu sai")
    ds_kq = du_lieu_bai["ket_qua_hs"]
    if ds_kq:
        df_full = pd.DataFrame(ds_kq)
        cols_drop = [c for c in ["id", "_bang_doi_chieu", "_loi_list", "_graded_jpg", "_cau_sai_ids", "_canh_bao"] if c in df_full.columns]
        df_show = df_full.drop(columns=cols_drop)
        tong_hs = len(df_show)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Tổng số bài đã chấm", tong_hs)
        c2.metric("Điểm trung bình", round(df_show["Tổng điểm"].mean(), 2))
        c3.metric("Điểm cao nhất", df_show["Tổng điểm"].max())
        c4.metric("Điểm thấp nhất", df_show["Tổng điểm"].min())

        st.divider()
        st.write("### 1. Thống kê làn điểm đánh giá cấp THCS (Thông tư 22)")
        cac_muc_thcs = ["Tốt (8.0 - 10)", "Khá (6.5 - < 8.0)", "Đạt (5.0 - < 6.5)", "Chưa đạt (< 5.0)"]
        du_lieu_lan = []
        for muc in cac_muc_thcs:
            sl = int((df_show["Mức đánh giá (THCS)"] == muc).sum())
            tl = round((sl / tong_hs) * 100, 2)
            du_lieu_lan.append({"Mức đánh giá (THCS)": muc, "Số lượng (HS)": sl, "Tỷ lệ (%)": f"{tl}%"})

        sl_dat = int((df_show["Tổng điểm"] >= 5.0).sum())
        du_lieu_lan.append({
            "Mức đánh giá (THCS)": "TỔNG ĐẠT YÊU CẦU (Từ 5.0 trở lên)",
            "Số lượng (HS)": sl_dat,
            "Tỷ lệ (%)": f"{round((sl_dat / tong_hs) * 100, 2)}%"
        })
        df_lan = pd.DataFrame(du_lieu_lan)

        col_t, col_c = st.columns([1.2, 1])
        with col_t:
            st.table(df_lan)
        with col_c:
            st.bar_chart(pd.DataFrame({"Số HS": [d["Số lượng (HS)"] for d in du_lieu_lan[:4]]},
                                      index=["Tốt", "Khá", "Đạt", "Chưa đạt"]))

        st.divider()
        st.write("### 2. Top 10 câu hỏi học sinh làm sai nhiều nhất")
        dem_cau_sai = {}
        for r in ds_kq:
            for cid in r.get("_cau_sai_ids", []):
                dem_cau_sai[cid] = dem_cau_sai.get(cid, 0) + 1
        if dem_cau_sai:
            top_sai = sorted(dem_cau_sai.items(), key=lambda x: x[1], reverse=True)[:10]
            df_top_sai = pd.DataFrame([
                {"Câu hỏi": k, "Số HS làm sai": v, "Tỷ lệ sai (%)": f"{round((v / tong_hs) * 100, 1)}%"}
                for k, v in top_sai
            ])
            st.table(df_top_sai)
        else:
            st.success("Tất cả học sinh đều làm đúng 100%!")

        st.divider()
        st.write("### 3. Bảng điểm tổng hợp toàn bộ thí sinh")
        st.dataframe(df_show, use_container_width=True)

        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            df_show.to_excel(writer, index=False, sheet_name="BangDiemChiTiet")
            df_lan.to_excel(writer, index=False, sheet_name="ThongKeLanDiem_THCS")
            if dem_cau_sai:
                df_top_sai.to_excel(writer, index=False, sheet_name="ThongKeCauSaiNhieu")

        col_dl, col_clr = st.columns([2, 1])
        with col_dl:
            st.download_button(
                label="📥 Xuất File Excel Báo Cáo Toàn Trường (Điểm + Làn điểm THCS + Câu sai)",
                data=buf.getvalue(),
                file_name=f"BaoCao_{st.session_state.bai_cham_hien_tai}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary",
                use_container_width=True
            )
        with col_clr:
            if st.button("🗑️ Xóa toàn bộ kết quả kỳ thi này", use_container_width=True):
                du_lieu_bai["ket_qua_hs"] = []
                st.session_state.bai_vua_cham = None
                st.session_state.processed_hashes.clear()
                st.rerun()
    else:
        st.info("Chưa có bài làm nào được chấm.")

with tab4:
    st.subheader("🧑‍🎓 Tra cứu, Sửa SBD & Đánh giá chi tiết từng học sinh")
    ds_kq = du_lieu_bai["ket_qua_hs"]
    if ds_kq:
        tu_khoa = st.text_input("🔍 Nhập Số báo danh, Họ tên hoặc chữ '⚠️' để lọc các bài có cảnh báo quét:", placeholder="VD: 000000101 hoặc ⚠️")
        ds_loc = [
            (i, r) for i, r in enumerate(ds_kq)
            if not tu_khoa or tu_khoa.lower() in r["Số báo danh"].lower() or tu_khoa.lower() in r["Họ và tên"].lower() or tu_khoa in r["Trạng thái quét"]
        ]
        if not ds_loc:
            st.warning("Không tìm thấy học sinh phù hợp.")
        else:
            ds_chon = [f"{i+1}. SBD: {r['Số báo danh']} - {r['Họ và tên']} ({r['Tổng điểm']} đ) [{r['Trạng thái quét']}]" for i, r in ds_loc]
            chon = st.selectbox("Chọn học sinh:", options=ds_chon)
            idx_hs = ds_loc[ds_chon.index(chon)][0]
            hs = ds_kq[idx_hs]

            # Cho phép sửa nhanh SBD / Họ tên hoặc xóa bài lỗi ngay tại đây
            col_edit1, col_edit2, col_edit3 = st.columns([1.2, 1.5, 1])
            with col_edit1:
                sbd_sua = st.text_input("Sửa SBD (nếu tô mờ):", value=hs["Số báo danh"], key=f"fix_sbd_{hs['id']}")
                if sbd_sua != hs["Số báo danh"]:
                    du_lieu_bai["ket_qua_hs"][idx_hs]["Số báo danh"] = sbd_sua
                    if sbd_sua in du_lieu_bai["ds_thi_sinh"]:
                        du_lieu_bai["ket_qua_hs"][idx_hs]["Họ và tên"] = du_lieu_bai["ds_thi_sinh"][sbd_sua]["HoTen"]
                        du_lieu_bai["ket_qua_hs"][idx_hs]["Lớp"] = du_lieu_bai["ds_thi_sinh"][sbd_sua]["Lop"]
                    st.rerun()
            with col_edit2:
                ten_sua = st.text_input("Họ và tên:", value=hs["Họ và tên"], key=f"fix_ten_{hs['id']}")
                if ten_sua != hs["Họ và tên"]:
                    du_lieu_bai["ket_qua_hs"][idx_hs]["Họ và tên"] = ten_sua
            with col_edit3:
                st.write("")
                st.write("")
                if st.button("❌ Xóa bài làm này để quét lại", key=f"del_hs_{hs['id']}", use_container_width=True):
                    du_lieu_bai["ket_qua_hs"].pop(idx_hs)
                    st.rerun()

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Tổng điểm", f"{hs['Tổng điểm']} đ")
            k2.metric("Xếp loại", hs["Mức đánh giá (THCS)"].split(" ")[0])
            k3.metric("Phần I", f"{hs['Điểm Phần I']} đ")
            k4.metric("Phần II", f"{hs['Điểm Phần II']} đ")
            k5.metric("Phần III", f"{hs['Điểm Phần III']} đ")

            st.divider()
            col_img_hs, col_l, col_r = st.columns([1.1, 1, 1.2])
            with col_img_hs:
                if "_graded_jpg" in hs:
                    st.image(hs["_graded_jpg"], caption="Phiếu bài làm (Xanh: Đúng | Đỏ: Sai | Vàng: Đáp án)", use_container_width=True)
            with col_l:
                st.write("#### ❌ Các câu làm sai cần khắc phục")
                if hs["_loi_list"]:
                    for idx_l, loi in enumerate(hs["_loi_list"], 1):
                        st.error(f"**{idx_l}.** {loi}")
                else:
                    st.success("🎉 Học sinh làm đúng 100% bài thi!")

            with col_r:
                st.write("#### 📋 Bảng đối chiếu đáp án từng câu")
                df_dc = pd.DataFrame(hs["_bang_doi_chieu"])
                if st.checkbox("Chỉ hiện câu sai / thiếu ý", value=True):
                    df_dc = df_dc[~df_dc["Kết quả"].str.contains("✅")]
                st.dataframe(df_dc, use_container_width=True, height=420)
    else:
        st.info("Chưa có dữ liệu học sinh.")

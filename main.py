from fastapi import FastAPI, UploadFile
import easyocr
import cv2
import numpy as np
import re

app = FastAPI()
reader = easyocr.Reader(['en'], gpu=False)

dict_char_to_int = {'O': '0',
                    'I': '1',
                    'J': '3',
                    'A': '4',
                    'G': '6',
                    'S': '5'}

dict_int_to_char = {'0': 'O',
                    '1': 'I',
                    '3': 'J',
                    '4': 'A',
                    '6': 'G',
                    '5': 'S'}

def license_complies_format(text):
    """
    Check Vietnamese license plate format:
    NN C NNNN or NN C NNNNN
    """
    if len(text) not in [7, 8]:
        return False

    # 2 số đầu
    if not (text[0].isdigit() or text[0] in dict_char_to_int):
        return False
    if not (text[1].isdigit() or text[1] in dict_char_to_int):
        return False

    # Ký tự chữ
    if not (text[2].isalpha() or text[2] in dict_int_to_char):
        return False

    # Các ký tự còn lại là số
    for c in text[3:]:
        if not (c.isdigit() or c in dict_char_to_int):
            return False

    return True


def format_license(text):
    """
    Normalize Vietnamese license plate text.
    """
    license_plate_ = ''

    for i, c in enumerate(text):
        # Vị trí cần là số
        if i in [0, 1] or i >= 3:
            if c in dict_char_to_int:
                license_plate_ += dict_char_to_int[c]
            else:
                license_plate_ += c
        # Vị trí cần là chữ
        elif i == 2:
            if c in dict_int_to_char:
                license_plate_ += dict_int_to_char[c]
            else:
                license_plate_ += c

    return license_plate_


@app.post("/ocr")
async def ocr_plate(file: UploadFile):
    img_bytes = await file.read()
    img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)

    detections = reader.readtext(img)

    best_plate = None
    best_score = 0.0

    for bbox, text, score in detections:
        # Chuẩn hóa text
        text = text.upper()
        text = re.sub(r'[^A-Z0-9]', '', text)  # bỏ ký tự đặc biệt

        if license_complies_format(text):
            formatted_text = format_license(text)

            if score > best_score:
                best_plate = formatted_text
                best_score = score

    if best_plate is not None:
        return {
            "success": True,
            "plate": best_plate,
            "confidence": round(float(best_score), 3)
        }

    return {
        "success": False,
        "plate": None,
        "confidence": None,
        "message": "No valid Vietnamese license plate detected"
    }


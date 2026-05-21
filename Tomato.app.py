import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import pandas as pd

# ==============================
# 1. CẤU HÌNH CHUNG
# ==============================

MODEL_PATH = "tomato_model.pth"
NUM_CLASSES = 10

# ==============================
# 2. LABEL TIẾNG VIỆT + GIẢI PHÁP
# ==============================

CSV_PATH = "train.csv"  # đổi đúng tên file của Boss


@st.cache_data
def load_labels():
    df = pd.read_csv(CSV_PATH)

    # Đảm bảo sort theo label (rất quan trọng)
    df = df.sort_values(by="label")

    label_map = dict(zip(df["label"], df["label_text"]))

    return label_map


label_map_vi = load_labels()
disease_info = {
    "Tomato___Bacterial_spot": {
        "vi": "Bệnh đốm vi khuẩn",
        "cause": "Do vi khuẩn phát triển mạnh trong môi trường ẩm ướt.",
        "prevention": "Tránh tưới lên lá, vệ sinh dụng cụ và dùng giống kháng bệnh.",
        "treatment": "Sử dụng thuốc chứa đồng (copper-based), loại bỏ lá nhiễm nặng."
    },

    "Tomato___Early_blight": {
        "vi": "Bệnh Úa lá sớm (Cháy lá sớm)",
        "cause": "Do nấm Alternaria phát triển trong điều kiện nóng ẩm.",
        "prevention": "Luân canh cây trồng, giữ khoảng cách giữa các cây.",
        "treatment": "Phun thuốc trừ nấm (Mancozeb, Chlorothalonil), cắt bỏ lá bệnh."
    },

    "Tomato___Late_blight": {
        "vi": "Bệnh mốc sương",
        "cause": "Nấm phát triển mạnh trong môi trường ẩm và lạnh.",
        "prevention": "Tránh tưới buổi tối, giữ vườn thông thoáng.",
        "treatment": "Dùng thuốc trừ nấm mạnh (Metalaxyl), tiêu hủy cây bệnh nặng."
    },

    "Tomato___Leaf_Mold": {
        "vi": "Bệnh mốc lá",
        "cause": "Nấm phát triển trong nhà kính độ ẩm cao.",
        "prevention": "Tăng thông gió, giảm độ ẩm.",
        "treatment": "Phun thuốc trừ nấm và cắt bỏ lá bị nhiễm."
    },

    "Tomato___Septoria_leaf_spot": {
        "vi": "Bệnh đốm lá Septoria",
        "cause": "Nấm lây lan qua nước và đất.",
        "prevention": "Không tưới lên lá, vệ sinh vườn.",
        "treatment": "Sử dụng thuốc trừ nấm và loại bỏ lá bệnh."
    },

    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "vi": "Nhện đỏ",
        "cause": "Côn trùng hút nhựa trong điều kiện khô nóng.",
        "prevention": "Giữ ẩm, kiểm tra mặt dưới lá.",
        "treatment": "Dùng thuốc trừ nhện (Abamectin) hoặc rửa lá bằng nước mạnh."
    },

    "Tomato___Target_Spot": {
        "vi": "Bệnh đốm mục tiêu",
        "cause": "Nấm phát triển trong môi trường ẩm.",
        "prevention": "Giảm độ ẩm, tránh tưới quá nhiều.",
        "treatment": "Phun thuốc trừ nấm và loại bỏ lá bệnh."
    },

    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "vi": "Bệnh xoăn lá vàng",
        "cause": "Virus lây qua bọ phấn trắng.",
        "prevention": "Dùng lưới chắn côn trùng, kiểm soát bọ phấn.",
        "treatment": "Không có thuốc đặc trị, cần nhổ bỏ cây bệnh để tránh lây lan."
    },

    "Tomato___Tomato_mosaic_virus": {
        "vi": "Bệnh khảm lá",
        "cause": "Virus lây qua tiếp xúc và dụng cụ.",
        "prevention": "Vệ sinh tay và dụng cụ trước khi chăm sóc.",
        "treatment": "Loại bỏ cây bệnh, không tái sử dụng đất nhiễm bệnh."
    },

    "Tomato___healthy": {
        "vi": "Cây khỏe mạnh",
        "cause": "Không có tác nhân gây bệnh.",
        "prevention": "Duy trì chăm sóc tốt, bón phân hợp lý.",
        "treatment": "Tiếp tục theo dõi và chăm sóc định kỳ."
    }
}
# ==============================
# 3. LOAD MODEL
# ==============================

@st.cache_resource
def load_model():
    model = models.efficientnet_b0(pretrained=False)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)

    model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
    model.eval()

    return model


model = load_model()

# ==============================
# 4. TIỀN XỬ LÝ ẢNH
# ==============================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def predict(image):
    image = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)

    return predicted.item()


#
# ==============================
# 5. UI STREAMLIT (LAYOUT MỚI)
# ==============================

st.set_page_config(page_title="Tomato Disease Detection", layout="wide")
st.markdown("""
<style>
.box {
    border: 2px solid #4CAF50;
    padding: 15px;
    border-radius: 10px;
    background-color: #f9f9f9;
}
</style>
""", unsafe_allow_html=True)

# CĂN TOP
st.markdown("""
<style>
.block-container {
    padding-top: 0rem;
}
</style>
""", unsafe_allow_html=True)

# ĐỊNH DẠNG NÚT CHUẨN ĐOÁN
st.markdown("""
<style>
div.stButton > button {
    background-color: #81C784;  /* xanh nhạt */
    color: white;
    border-radius: 8px;
    height: 50px;
    width: 100%;
    font-size: 16px;
    border: none;
}
div.stButton > button:hover {
    background-color: #66BB6A;  /* hover đậm hơn chút */
}
</style>
""", unsafe_allow_html=True)
st.markdown(
    "<h1 style='text-align: center;'>🍅 AI NHẬN DIỆN BỆNH CÀ CHUA</h1>",
    unsafe_allow_html=True

)
st.markdown(
    "<h3 style='text-align: center;'>Tác giả: Nguyễn Thị Thanh Hòa</h3>",
    unsafe_allow_html=True
)

#ĐỊNH DẠNG NÚT CHỌN ẢNH
st.markdown("""
<style>
/* Ẩn chữ gốc */
div[data-testid="stFileUploadDropzone"] button span {
    visibility: hidden;
}

/* Thay bằng chữ tiếng Việt */
div[data-testid="stFileUploadDropzone"] button::after {
    content: "📁 Chọn ảnh";
    visibility: visible;
    position: absolute;
    left: 50%;
    transform: translateX(-50%);
}
</style>
""", unsafe_allow_html=True)
# ==============================
# CHIA 2 CỘT CHÍNH
# ==============================

col1, col_line, col2 = st.columns([1, 0.02, 1])

# ==============================
# CỘT TRÁI: INPUT ẢNH
# ==============================

with col1:
    st.subheader("📷 Ảnh đầu vào")

    option = st.radio(
        "Chọn nguồn ảnh:",
        ("Upload ảnh", "Chụp camera")
    )

    image = None

    if option == "Upload ảnh":
        uploaded_file = st.file_uploader("Chọn ảnh", type=["jpg", "png", "jpeg"])
        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")

    elif option == "Chụp camera":
        camera_image = st.camera_input("Chụp ảnh")
        if camera_image is not None:
            image = Image.open(camera_image).convert("RGB")

    if image is not None:
        img_col, btn_col = st.columns([3, 1])

        with img_col:
            st.image(image, width=300)

        with btn_col:
            predict_button = st.button("🔍 Chuẩn đoán", key="predict_button")
# ==============================
# CỘT PHẢI: LINE
# ==============================
with col_line:
    st.markdown(
        """
        <div style="
            border-left: 2px solid #ccc;
            height: 500px;
            margin: auto;
        "></div>
        """,
        unsafe_allow_html=True
    )
# ==============================
# CỘT PHẢI: KẾT QUẢ
# ==============================

with col2:
    st.subheader("📊 Kết quả phân tích")

    if image is not None and predict_button:
        class_id = predict(image)
        disease_name_en = label_map_vi[class_id].strip()
        info = disease_info.get(disease_name_en)

        if info:
            st.success(f"🧠 {info['vi']}")

            st.markdown("---")

            st.info(f"🌿 **Nguyên nhân**\n{info['cause']}")
            st.warning(f"🛡️ **Phòng ngừa**\n{info['prevention']}")
            st.error(f"💊 **Xử lý**\n{info['treatment']}")

        else:
            st.error(f"Không tìm thấy thông tin cho: {disease_name_en}")
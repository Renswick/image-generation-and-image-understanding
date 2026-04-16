import streamlit as st
from PIL import Image
import numpy as np
import torch
import cv2

from transformers import (
    BlipProcessor, BlipForConditionalGeneration,
    BlipForQuestionAnswering,
    pipeline, DetrImageProcessor, DetrForObjectDetection
)

# ------------------ Load Models ------------------
@st.cache_resource
def load_models():
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    caption_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

    vqa_processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
    vqa_model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base")

    story_pipeline = pipeline("text-generation", model="gpt2")

    detr_processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
    detr_model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50")

    return processor, caption_model, vqa_processor, vqa_model, story_pipeline, detr_processor, detr_model

processor, caption_model, vqa_processor, vqa_model, story_pipeline, detr_processor, detr_model = load_models()

device = "cuda" if torch.cuda.is_available() else "cpu"

# ------------------ Functions ------------------

def classify_image(image):
    if np.mean(image) < 50:
        return "galaxy"
    elif np.mean(image) > 200:
        return "xray"
    else:
        return "general"

def detect_lsb_features(image):
    gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 2
    )
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    output_image = np.array(image).copy()
    cv2.drawContours(output_image, contours, -1, (0, 255, 0), 2)
    return Image.fromarray(output_image), len(contours)

# ------------------ UI ------------------

st.title("🧠 AI Image Understanding & Generation")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    img_np = np.array(image)
    img_type = classify_image(img_np)

    # -------- Caption --------
    if st.button("Generate Description"):
        if img_type == "galaxy":
            out_img, count = detect_lsb_features(image)
            st.image(out_img, caption="Detected Regions")
            st.success(f"Galaxy detected with {count} LSB regions")
        else:
            inputs = processor(image, return_tensors="pt")
            out = caption_model.generate(**inputs)
            caption = processor.decode(out[0], skip_special_tokens=True)
            st.success(f"{img_type.capitalize()} detected")
            st.write("Caption:", caption)

    # -------- Story --------
    if st.button("Generate Story"):
        inputs = processor(image, return_tensors="pt")
        out = caption_model.generate(**inputs)
        caption = processor.decode(out[0], skip_special_tokens=True)

        story = story_pipeline(caption, max_length=100)[0]["generated_text"]
        st.write("Story:", story)

    # -------- VQA --------
    question = st.text_input("Ask a question about image")

    if st.button("Get Answer"):
        detr_inputs = detr_processor(images=image, return_tensors="pt")

        with torch.no_grad():
            outputs = detr_model(**detr_inputs)

        target_sizes = torch.tensor([img_np.shape[:2]])
        results = detr_processor.post_process_object_detection(outputs, target_sizes=target_sizes)[0]

        detected_objects = []
        for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
            if score > 0.7:
                detected_objects.append({
                    "label": detr_model.config.id2label[label.item()],
                    "box": box.tolist()
                })

        q_lower = question.lower()

        if "what" in q_lower:
            names = list(set([obj["label"] for obj in detected_objects]))
            st.write("Detected:", ", ".join(names) if names else "No objects found")

        elif "where" in q_lower:
            found = False
            for obj in detected_objects:
                if obj["label"].lower() in q_lower:
                    box = obj["box"]
                    x_center = (box[0] + box[2]) / 2
                    y_center = (box[1] + box[3]) / 2

                    height, width = img_np.shape[:2]

                    vertical = "top" if y_center < height/3 else "bottom" if y_center > 2*height/3 else "center"
                    horizontal = "left" if x_center < width/3 else "right" if x_center > 2*width/3 else "center"

                    st.write(f"{obj['label']} is at {vertical} {horizontal}")
                    found = True
                    break

            if not found:
                st.write("Object not clearly detected")

        else:
            inputs = vqa_processor(image, question, return_tensors="pt")
            out = vqa_model.generate(**inputs)
            answer = vqa_processor.decode(out[0], skip_special_tokens=True)
            st.write("Answer:", answer)
# FaceShield AI

### AI-Based Face Privacy Protection System

**Protecting Facial Identity Through Landmark-Based Selective Transformation**

---

## 1. Project Overview

FaceShield AI is an AI-based facial privacy protection system designed to reduce the effectiveness of automated facial recognition on digital images.

The system uses facial landmark detection to identify important facial regions and applies selective transformations to reduce identity-related facial information.

Unlike traditional methods such as applying blur or pixelation to the entire face, FaceShield AI focuses on modifying selected identity-sensitive regions while attempting to preserve the natural appearance of the photograph.

The project combines MediaPipe, OpenCV, InsightFace, and facial embedding comparison to implement and evaluate facial privacy protection.

## 2. Project Objectives

- Improve facial biometric privacy in digital images.
- Detect facial landmarks using MediaPipe.
- Identify selected identity-sensitive facial regions.
- Apply selective transformations instead of modifying the entire image.
- Maintain visual quality while applying privacy protection.
- Evaluate changes in facial representations using InsightFace embeddings and cosine similarity.

## 3. Key Features

- **Facial Landmark Detection:** Uses MediaPipe Face Landmarker to identify facial landmark points.
- **Identity Region Identification:** Uses facial landmarks to identify selected facial regions.
- **Selective Identity Transformation:** Applies transformations to selected facial areas.
- **Facial Texture Transformation:** Modifies identity-related facial texture information.
- **Elastic Transformation:** Applies controlled geometric changes.
- **Facial Embedding Extraction:** Uses InsightFace to extract facial feature embeddings.
- **Similarity Evaluation:** Compares original and protected facial embeddings using cosine similarity.
- **Privacy Score:** Calculates an evaluation score representing the measured protection effect.
- **Image Comparison:** Displays original and protected images.
- **Image Download:** Allows users to download the protected image.

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Flask | Web application |
| OpenCV | Image processing |
| MediaPipe | Facial landmark detection |
| InsightFace | Facial embedding extraction |
| ONNX Runtime | Model inference |
| ONNX | Model format |
| NumPy | Numerical operations |
| HTML | Webpage structure |
| CSS | User interface styling |
| JavaScript | Frontend interactions |

## 5. System Workflow

1. **Image Upload:** The user uploads a facial photograph.
2. **Face Detection:** The system identifies the face in the image.
3. **Landmark Detection:** MediaPipe detects facial landmark points.
4. **Identity Region Identification:** Selected identity-sensitive regions are identified.
5. **Selective Transformation:** Geometric and texture-based transformations are applied according to the selected privacy mode.
6. **Embedding Extraction:** InsightFace extracts facial embeddings from the original and protected images.
7. **Similarity Evaluation:** Cosine similarity is used to compare the facial embeddings.
8. **Privacy Evaluation:** The system calculates a privacy score and displays the result.

## 6. FaceShield AI Protection Modes

FaceShield AI provides four protection modes. Each mode uses different transformation strengths to balance visual appearance and privacy protection.

### 1. Natural Appearance

- Uses lighter transformations.
- Focuses on maintaining the original facial appearance.
- Uses limited identity texture transformation.
- Does not enable elastic transformation or additional texture transformation.

### 2. Balanced Protection

- Provides a balance between appearance and privacy transformation.
- Uses geometric, texture, and elastic transformations.
- Applies identity texture transformation to selected regions.

### 3. Enhanced Privacy (High)

- Uses stronger geometric transformation.
- Applies increased texture and elastic transformation.
- Provides a stronger transformation than Balanced mode.

### 4. Maximum Privacy

- Uses the strongest transformation settings available in the application.
- Applies stronger geometric, texture, and elastic transformations.
- Enables a small blur component.

**Note:** These modes represent different transformation configurations. They do not guarantee specific privacy percentages or complete protection against facial recognition.

## 7. Core Concepts

### Facial Landmark Detection

Facial landmark detection identifies important points on a face, including the eyes, eyebrows, nose, and mouth.

MediaPipe Face Landmarker is used to detect these points.

### Delaunay Triangulation

Delaunay triangulation divides selected facial landmark points into smaller triangles. These triangles help apply controlled geometric transformations to facial regions.

### Selective Identity Transformation

Instead of changing the complete photograph, the system focuses on selected identity-sensitive facial regions.

This helps preserve the overall appearance of the photograph.

### Texture Transformation

Texture transformation modifies selected facial texture patterns to reduce identity-related information.

### Elastic Transformation

Elastic transformation introduces controlled geometric changes to selected facial regions.

### Facial Embedding Extraction

Facial embeddings are numerical representations of facial characteristics generated by a face recognition model.

InsightFace is used to extract these embeddings.

### Cosine Similarity

Cosine similarity measures how similar two numerical vectors are.

In this project, it compares the original and protected facial embeddings to evaluate the effect of the applied transformations.

### Privacy Score

The privacy score provides an evaluation of the protection effect based on the system's similarity evaluation.

It should be interpreted as an experimental measurement, not a guarantee of anonymity or security.

## 8. Application Interface

FaceShield AI provides a web-based interface developed using Flask.

Users can:

- Upload facial images.
- Select a privacy protection mode.
- Process the uploaded image.
- View the original and protected images.
- Check the privacy evaluation result.
- Download the protected image.

## 9. Potential Applications

- **Social Media Privacy:** Adds a privacy-conscious transformation before sharing photographs online.
- **Educational Institutions:** Supports privacy-conscious sharing of student and college event photographs.
- **AI Dataset Sharing:** Can be explored when preparing facial image datasets for privacy-aware research.
- **Digital Image Sharing:** Provides an additional layer of facial privacy protection.

## 10. Installation and Execution

### Prerequisites

- Python 3.11
- pip
- Windows, Linux, or macOS
- Internet connection for installing packages and obtaining required model files when needed

### Step 1: Clone the Repository

```bash
git clone https://github.com/rakshithapoojari01/AI_Based_Face_Privacy_Protection.git
cd AI_Based_Face_Privacy_Protection
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 3: Activate the Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 5: Run the Application

```bash
python app.py
```

### Step 6: Open the Application

Open the following address in your browser:

```text
http://127.0.0.1:5000
```

### Model Information

The MediaPipe Face Landmarker model is included in:

```text
models/face_landmarker.task
```

InsightFace uses its Buffalo_S model for facial analysis and embedding extraction. The model files may be downloaded automatically when InsightFace is initialized for the first time.

## 11. Project Structure

```text
FaceShield_AI/
│
├── app.py
├── app_streamlit.py
├── face_protection.py
├── face_similarity.py
├── gradient_adversarial.py
├── identity_region_v3.py
├── identity_texture_transform.py
├── elastic_identity_transform.py
├── frequency_identity_transform.py
├── semantic_identity_transform.py
├── texture_protection.py
├── mesh_generator.py
├── mesh_warp.py
├── privacy_controller.py
├── privacy_evaluator.py
├── privacy_score.py
│
├── models/
│   └── face_landmarker.task
│
├── static/
│   ├── css/
│   │   └── style.css
│   ├── images/
│   ├── uploads/
│   └── protected/
│
├── templates/
│   ├── index.html
│   ├── upload.html
│   ├── result.html
│   ├── about.html
│   └── contact.html
│
├── requirements.txt
└── README.md
```

## 12. Limitations

- The current implementation focuses on image-based facial privacy protection.
- Protection effectiveness may vary depending on image quality, lighting, facial visibility, and recognition models.
- Different facial recognition systems may respond differently to the transformations.
- The privacy score is an experimental evaluation measure and does not guarantee anonymity.
- The current application does not guarantee protection against every facial recognition method.

## 13. Future Enhancements

- Improve identity protection performance.
- Further improve the visual quality of protected images.
- Evaluate the system using additional face recognition models.
- Extend the application to support real-time facial privacy protection.
- Explore cloud and mobile deployment.
- Improve privacy evaluation using additional metrics.

## 14. Conclusion

FaceShield AI demonstrates an AI-based approach to facial biometric privacy protection using facial landmark detection and selective identity transformation.

By integrating MediaPipe, OpenCV, InsightFace, and facial embedding comparison, the project explores how selected facial regions can be transformed to reduce the effectiveness of automated facial recognition while attempting to preserve the visual appearance of photographs.

The system provides an experimental approach to privacy-conscious digital image sharing.
# MoodScan — Face-Based Mood Detector

A Python (Flask) + HTML/CSS/JS project that uses your webcam to detect your
face, classify your **mood** as **Fresh / Happy / Sad / Not Well**, and gives
you **suggestions** when it detects Sad or Not Well.

> Note: this is **mood/emotion detection**, not identity recognition — it
> reads facial expression, it doesn't identify *who* you are. That's the
> correct tool for a "how am I feeling today" scanner.

---

## How it works

1. **Frontend (HTML/CSS/JS)** — opens your webcam in the browser using
   `getUserMedia`, shows a live HUD scanner view, and sends a snapshot to the
   backend every time you click **Scan Now** (or automatically every 4s if
   you enable auto-scan).
2. **Backend (Python/Flask)**:
   - `OpenCV` Haar Cascade finds the largest face in the frame.
   - A pretrained CNN (`mini_XCEPTION`, trained on the FER2013 dataset —
     35k+ labelled faces) classifies the face into 7 raw emotions: angry,
     disgust, fear, happy, sad, surprise, neutral.
   - Those 7 are mapped into your 4 requested moods:

     | Raw emotion(s)                | Mapped mood |
     |--------------------------------|-------------|
     | happy                          | **Happy**   |
     | neutral, surprise              | **Fresh**   |
     | sad                            | **Sad**     |
     | angry, disgust, fear           | **Not Well**|

   - If the mood is **Sad** or **Not Well**, the backend returns 3 rotating,
     practical suggestions (breathing exercise, hydration, talk to someone,
     short break, etc.).
3. Everything runs **locally** — no image or video ever leaves your machine.

---

## Setup

### 1. Create a virtual environment (recommended)
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```
> First install will take a few minutes — TensorFlow is the largest package.
> If you're on a machine without a GPU, this is completely fine; the model
> is tiny (~850 KB) and runs comfortably on CPU in real time.

### 3. Model file
The pretrained model **`models/fer2013_mini_XCEPTION.102-0.66.hdf5`** is
already included in this project (it's small, ~850 KB) — you don't need to
download anything separately. It comes from the open-source
[`oarriaga/face_classification`](https://github.com/oarriaga/face_classification)
repo (MIT licensed), trained on FER2013.

### 4. Run
```bash
python app.py
```
Open **http://127.0.0.1:5000** in your browser, click **Start Camera**, then
**Scan Now** (or turn on **Auto-scan**).

---

## Project structure
```
mood-detector/
├── app.py                     # Flask backend: face detect + emotion CNN + mood mapping
├── requirements.txt
├── models/
│   └── fer2013_mini_XCEPTION.102-0.66.hdf5   # pretrained emotion CNN (included)
├── templates/
│   └── index.html             # scanner HUD page
├── static/
│   ├── css/style.css          # dark cyberpunk scanner theme
│   └── js/script.js           # webcam capture + live HUD updates
└── README.md
```

---

## Customizing

- **Suggestions**: edit `SAD_SUGGESTIONS` and `NOT_WELL_SUGGESTIONS` lists in
  `app.py` — add your own lines, playlists, or links.
- **Mood mapping**: edit `MOOD_MAP` in `app.py` if you want a different
  bucket logic (e.g. split "Not Well" into "Angry" and "Anxious").
- **Scan frequency**: change `4000` (ms) in `script.js`'s auto-scan interval.
- **Look/feel**: colors and fonts are all defined as CSS variables at the top
  of `static/css/style.css` (`--cyan`, `--gold`, `--blue`, `--red`).

## Possible extensions
- Log mood history to a small SQLite/MySQL table (fits your existing
  Flask + XAMPP/MySQL workflow) and chart mood-over-time.
- Add a "mood streak" or daily check-in reminder.
- Swap in a stronger model (e.g. a fine-tuned MobileNet on AffectNet) if you
  want higher accuracy than FER2013 gives.
- Package as a desktop app (Electron front + this Flask backend) — same
  pattern you've used for Nexus/Helion.

## Limitations (be upfront about these)
- FER2013-trained models are decent but not perfect — lighting, camera
  angle, and glasses/masks can throw off the reading.
- This is a fun/self-awareness tool, not a medical or diagnostic device. If
  "Sad" or "Not Well" keeps showing up over many days, that's worth talking
  to an actual person about, not just a suggestion card.

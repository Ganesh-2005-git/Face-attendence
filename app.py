"""
AI Face Recognition Attendance System
FIXED: LBPH saved with recognizer.save(yml) - NOT pickle
"""
import os, csv, base64, datetime, pickle, traceback
import cv2
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, session, jsonify

app = Flask(__name__)
app.secret_key = 'face_attendance_secret_2024'

DATASET_DIR     = 'dataset'
LBPH_MODEL_PATH = os.path.join('models', 'lbph_model.yml')
SVM_MODEL_PATH  = os.path.join('models', 'svm_model.pkl')
LABELS_PATH     = os.path.join('models', 'labels.pkl')
ATTENDANCE_FILE = 'attendance.csv'

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs('models', exist_ok=True)

ADMIN_USER = 'admin'
ADMIN_PASS = 'admin123'

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

try:
    _t = cv2.face.LBPHFaceRecognizer_create(); del _t
    USE_LBPH = True
    print("[ML] LBPH available (opencv-contrib)")
except AttributeError:
    USE_LBPH = False
    print("[ML] Using SVM (scikit-learn)")


def extract_features(img_gray, size=(100,100)):
    return cv2.resize(img_gray, size).flatten().astype(np.float32) / 255.0


def train_model():
    faces_raw, faces_vec, ids, label_map = [], [], [], {}
    cid = 0
    students = [d for d in os.listdir(DATASET_DIR)
                if os.path.isdir(os.path.join(DATASET_DIR, d))]
    if not students:
        return False, "No students found. Register students and capture images first."

    for person_name in students:
        pdir = os.path.join(DATASET_DIR, person_name)
        imgs = [f for f in os.listdir(pdir) if f.lower().endswith(('.jpg','.jpeg','.png'))]
        if not imgs:
            continue
        label_map[cid] = person_name
        for fn in imgs:
            img = cv2.imread(os.path.join(pdir, fn), cv2.IMREAD_GRAYSCALE)
            if img is None: continue
            faces_raw.append(cv2.resize(img, (100,100)))
            faces_vec.append(extract_features(img))
            ids.append(cid)
        cid += 1

    if not faces_vec:
        return False, "No images found. Please capture face images first."

    ids_arr = np.array(ids, dtype=np.int32)

    # Always save label_map with pickle (plain dict — safe)
    with open(LABELS_PATH, 'wb') as f:
        pickle.dump(label_map, f)

    if USE_LBPH:
        # KEY FIX: use recognizer.save() NOT pickle — LBPH cannot be pickled
        rec = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
        rec.train(faces_raw, ids_arr)
        rec.save(LBPH_MODEL_PATH)   # saves as .yml file
        algo = "LBPH"
    else:
        from sklearn.svm import SVC
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        y  = le.fit_transform(ids_arr)
        clf = SVC(kernel='rbf', probability=True, C=10, gamma='scale')
        clf.fit(np.array(faces_vec), y)
        with open(SVM_MODEL_PATH, 'wb') as f:
            pickle.dump({'clf': clf, 'le': le}, f)
        algo = "SVM"

    return True, f"Model trained! {len(faces_vec)} images, {len(label_map)} student(s), Algorithm: {algo}"


def model_is_trained():
    if not os.path.exists(LABELS_PATH): return False
    return os.path.exists(LBPH_MODEL_PATH if USE_LBPH else SVM_MODEL_PATH)


def load_model():
    if not os.path.exists(LABELS_PATH): return None, None
    with open(LABELS_PATH, 'rb') as f:
        label_map = pickle.load(f)
    if USE_LBPH and os.path.exists(LBPH_MODEL_PATH):
        rec = cv2.face.LBPHFaceRecognizer_create()
        rec.read(LBPH_MODEL_PATH)   # loads from .yml file
        return {'type':'lbph','rec':rec}, label_map
    if os.path.exists(SVM_MODEL_PATH):
        with open(SVM_MODEL_PATH,'rb') as f:
            d = pickle.load(f)
        return {'type':'svm','clf':d['clf'],'le':d['le']}, label_map
    return None, None


def predict_face(model_data, label_map, face_gray):
    if model_data['type'] == 'lbph':
        face_r = cv2.resize(face_gray, (100,100))
        lid, dist = model_data['rec'].predict(face_r)
        conf = max(0.0, 100.0 - dist)
        if dist > 80: return 'Unknown', round(conf,1)
        return label_map.get(lid,'Unknown'), round(conf,1)
    else:
        feat = extract_features(face_gray)
        prob = model_data['clf'].predict_proba([feat])[0]
        best = int(np.argmax(prob))
        conf = float(prob[best])
        if conf < 0.55: return 'Unknown', round(conf*100,1)
        lid = int(model_data['le'].inverse_transform([best])[0])
        return label_map.get(lid,'Unknown'), round(conf*100,1)


def mark_attendance(name):
    now = datetime.datetime.now()
    ds, ts = now.strftime('%Y-%m-%d'), now.strftime('%H:%M:%S')
    records = []
    if os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE,'r') as f: records = list(csv.DictReader(f))
    for r in records:
        if r['Name']==name and r['Date']==ds: return False
    records.append({'Name':name,'Date':ds,'Time':ts,'Status':'Present'})
    with open(ATTENDANCE_FILE,'w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=['Name','Date','Time','Status'])
        w.writeheader(); w.writerows(records)
    return True


def get_attendance():
    if not os.path.exists(ATTENDANCE_FILE): return []
    with open(ATTENDANCE_FILE,'r') as f: return list(csv.DictReader(f))


def get_students():
    return [d for d in os.listdir(DATASET_DIR)
            if os.path.isdir(os.path.join(DATASET_DIR,d))]


def decode_b64(b64):
    _, data = b64.split(',',1)
    return cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_COLOR)


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def index(): return redirect(url_for('dashboard' if 'user' in session else 'login'))

@app.route('/login', methods=['GET','POST'])
def login():
    error = None
    if request.method == 'POST':
        if request.form.get('username')==ADMIN_USER and request.form.get('password')==ADMIN_PASS:
            session['user'] = ADMIN_USER
            return redirect(url_for('dashboard'))
        error = 'Invalid credentials. Try admin / admin123'
    return render_template('login.html', error=error)

@app.route('/logout')
def logout(): session.clear(); return redirect(url_for('login'))

@app.route('/dashboard')
def dashboard():
    if 'user' not in session: return redirect(url_for('login'))
    att = get_attendance(); stu = get_students()
    today = datetime.date.today().strftime('%Y-%m-%d')
    return render_template('dashboard.html', attendance=att, students=stu,
        today_count=sum(1 for r in att if r['Date']==today),
        total_students=len(stu), model_ready=model_is_trained(), today=today)

@app.route('/register', methods=['GET','POST'])
def register():
    if 'user' not in session: return redirect(url_for('login'))
    message = None
    if request.method == 'POST':
        name = request.form.get('name','').strip().replace(' ','_')
        if not name: message=('error','Please enter a valid name.')
        else:
            os.makedirs(os.path.join(DATASET_DIR,name), exist_ok=True)
            message=('success',f'Student "{name.replace("_"," ")}" registered. Now capture face images below.')
    return render_template('register.html', message=message, students=get_students())

@app.route('/capture', methods=['POST'])
def capture():
    if 'user' not in session: return jsonify({'success':False,'msg':'Not authenticated'})
    try:
        data = request.get_json(force=True, silent=True) or {}
        name = data.get('name','').strip().replace(' ','_')
        b64  = data.get('image','')
        if not name or not b64: return jsonify({'success':False,'msg':'Missing data'})
        frame = decode_b64(b64)
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray,1.1,5,minSize=(60,60))
        if len(faces)==0: return jsonify({'success':False,'msg':'No face detected — improve lighting'})
        pdir = os.path.join(DATASET_DIR,name); os.makedirs(pdir,exist_ok=True)
        ex = [f for f in os.listdir(pdir) if f.lower().endswith(('.jpg','.png','.jpeg'))]
        x,y,w,h = faces[0]
        cv2.imwrite(os.path.join(pdir,f'{len(ex)}.jpg'), cv2.resize(gray[y:y+h,x:x+w],(200,200)))
        total = len(ex)+1
        return jsonify({'success':True,'msg':f'Captured! Total: {total}','count':total})
    except Exception as e:
        return jsonify({'success':False,'msg':f'Error: {e}'})

@app.route('/train', methods=['POST'])
def train():
    if 'user' not in session: return jsonify({'success':False,'msg':'Not authenticated'})
    try:
        ok, msg = train_model()
        return jsonify({'success':ok,'msg':msg})
    except Exception as e:
        print(traceback.format_exc())
        return jsonify({'success':False,'msg':f'Training error: {e}'})

@app.route('/recognize', methods=['POST'])
def recognize():
    if 'user' not in session: return jsonify({'success':False,'msg':'Not authenticated'})
    try:
        md, lm = load_model()
        if md is None: return jsonify({'success':False,'msg':'Model not trained yet.'})
        data = request.get_json(force=True, silent=True) or {}
        b64  = data.get('image','')
        if not b64: return jsonify({'success':False,'msg':'No image'})
        frame = decode_b64(b64)
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray,1.1,5,minSize=(60,60))
        results = []
        for (x,y,w,h) in faces:
            name,conf = predict_face(md,lm,gray[y:y+h,x:x+w])
            marked = mark_attendance(name) if name!='Unknown' else False
            results.append({'name':name,'confidence':conf,'marked':marked,'box':[int(x),int(y),int(w),int(h)]})
        return jsonify({'success':True,'results':results})
    except Exception as e:
        return jsonify({'success':False,'msg':f'Error: {e}'})

@app.route('/attendance')
def attendance():
    if 'user' not in session: return redirect(url_for('login'))
    return render_template('attendance.html', records=get_attendance())

@app.route('/delete_student', methods=['POST'])
def delete_student():
    if 'user' not in session: return jsonify({'success':False})
    import shutil
    name = (request.get_json(force=True,silent=True) or {}).get('name','')
    path = os.path.join(DATASET_DIR,name)
    if os.path.exists(path): shutil.rmtree(path)
    return jsonify({'success':True})

if __name__ == '__main__':
    print(f"\n{'='*50}\n  FaceAttend  |  http://localhost:5000\n  Login: admin / admin123\n  ML: {'LBPH' if USE_LBPH else 'SVM'}\n{'='*50}\n")
    app.run(debug=True, port=5000)

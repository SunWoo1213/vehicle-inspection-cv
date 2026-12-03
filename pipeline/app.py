"""현장 데모: 브라우저에서 사진을 고르면 차종·부품·손상 결과를 한 화면에 보여 준다(인터넷 불필요).

실행: python pipeline/app.py  →  http://127.0.0.1:7860
"""
import argparse
import base64
import glob
import io
import os
import sys
import threading
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor

from flask import Flask, jsonify, request, send_file
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import infer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024
lock, pool, models, examples = threading.Lock(), ThreadPoolExecutor(3), [], []

PAGE = """<!doctype html><html lang=ko><meta charset=utf-8><title>차량 외관 검사 데모</title><style>
body{font-family:'Malgun Gothic',sans-serif;margin:0;background:#eef1f5;color:#17263c}
main{max-width:1500px;margin:auto;padding:20px}h1{margin:0 0 12px;font-size:26px}
#ex img{height:92px;border-radius:8px;cursor:pointer;margin-right:8px;border:3px solid transparent}
#ex img:hover{border-color:#0a7d6b}label{display:inline-block;background:#0a7d6b;color:#fff;padding:12px 22px;border-radius:8px;cursor:pointer;font-weight:bold;margin:12px 12px 12px 0}
input{display:none}#msg{font-size:18px;font-weight:bold}#out{width:100%;border-radius:10px}</style>
<main><h1>차량 외관 검사: 차종 · 부품 · 손상을 동시에</h1><div id=ex></div>
<label>사진 선택<input type=file id=f accept="image/*"></label><span id=msg>예시를 누르거나 사진을 고르세요. (끌어다 놓아도 됩니다)</span>
<img id=out hidden></main><script>
const msg=document.getElementById('msg'),out=document.getElementById('out'),f=document.getElementById('f');
async function send(body){msg.textContent='분석 중…';try{const r=await fetch('/predict',{method:'POST',body});const j=await r.json();
if(j.error){msg.textContent=j.error;return}out.src='data:image/png;base64,'+j.image;out.hidden=false;msg.textContent='모델 3개 동시 계산 '+j.ms.toFixed(0)+'ms'}
catch(e){msg.textContent='오류: '+e}}
function file(x){if(!x)return;const d=new FormData();d.append('photo',x);send(d)}
f.onchange=()=>{file(f.files[0]);f.value=''};document.body.ondragover=e=>e.preventDefault();
document.body.ondrop=e=>{e.preventDefault();file(e.dataTransfer.files[0])};
for(let i=0;i<__N__;i++){const m=new Image();m.src='/example/'+i;m.alt='예시 '+(i+1);m.onclick=()=>{const d=new FormData();d.append('example',i);send(d)};document.getElementById('ex').append(m)}
</script></html>"""


@app.get("/")
def index():
    return PAGE.replace("__N__", str(len(examples)))


@app.get("/example/<int:i>")
def example(i):
    if i >= len(examples):
        return "", 404
    return send_file(examples[i])


def analyze(image):
    with lock:
        start = time.perf_counter()
        car, parts, masks = [j.result() for j in [pool.submit(m, image) for m in models]]
        ms = 1000 * (time.perf_counter() - start)
    rows, ratios = infer.combine(image, parts, masks)
    buffer = io.BytesIO()
    infer.render(image, car, parts, masks, rows, ratios, buffer)
    return base64.b64encode(buffer.getvalue()).decode(), ms


@app.post("/predict")
def predict():
    try:
        if "example" in request.form:
            source = examples[int(request.form["example"])]
        else:
            source = request.files["photo"].stream
        image = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
    except Exception:
        return jsonify(error="사진을 열 수 없습니다. JPG 또는 PNG 파일을 골라 주세요.")
    image.thumbnail((2400, 2400))
    try:
        picture, ms = analyze(image)
    except Exception as error:
        app.logger.exception("분석 실패")
        return jsonify(error=f"분석 실패: {error}")
    return jsonify(image=picture, ms=ms)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vehicle-cnn", default=r"C:\Portfolio\Vehicle_CNN")
    parser.add_argument("--damage", default=os.path.join(infer.MODELS, "weights", "unet_damage_best.pth"))
    parser.add_argument("--examples", default=os.path.join(ROOT, "data", "demo_photos"))
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    weights = os.path.join(args.vehicle_cnn, "weights")
    models.extend([
        infer.CarClassifier(os.path.join(weights, "resnet50_car_classifier_best.pth")),
        infer.PartDetector(args.vehicle_cnn, os.path.join(weights, "yolox_vehicle_best.pth")),
        infer.DamageSegmenter(args.damage),
    ])
    examples.extend(os.path.abspath(p) for p in sorted(glob.glob(os.path.join(args.examples, "*.jpg"))))
    warm = Image.open(examples[0]).convert("RGB") if examples else Image.new("RGB", (800, 600), "gray")
    for _ in range(3):
        analyze(warm)  # 첫 사진이 느리지 않게 미리 실행
    if not args.no_browser:
        threading.Timer(1, webbrowser.open, [f"http://127.0.0.1:{args.port}"]).start()
    print(f"준비 완료: http://127.0.0.1:{args.port} ({infer.DEVICE})", flush=True)
    app.run("127.0.0.1", args.port, threaded=True)


if __name__ == "__main__":
    main()

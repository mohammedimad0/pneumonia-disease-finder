import { useEffect, useRef, useState } from "react";
import metrics from "../../model/metrics.json";
import examples from "./examples.json";
import { examine, loadModel } from "./model.js";

const REPO = "https://github.com/mohammedimad0/pneumonia-disease-finder";
const cut = metrics.threshold, test = metrics.website_test;   // measured by running this page on every test X-ray
const pct = (n) => `${(n * 100).toFixed(1)}%`;

const PROBLEMS = {
  "not-image": "That file couldn't be opened as a picture. Use a JPG, PNG or WebP image.",
  "not-xray": "This picture is in colour, so it doesn't look like a chest X-ray. Try a black and white X-ray image.",
  other: "The model couldn't load. Check your internet connection and try again.",
};

/** Paint the model's 7x7 evidence map over the X-ray. Only evidence for pneumonia is shown. */
function Evidence({ map }) {
  const ref = useRef();
  useEffect(() => {
    const ctx = ref.current.getContext("2d"), px = ctx.createImageData(7, 7);
    const top = Math.max(4, ...map);
    map.forEach((e, i) => px.data.set([255, 150, 20, 190 * Math.max(0, e / top)], i * 4));
    ctx.putImageData(px, 0, 0);
  }, [map]);
  return <canvas ref={ref} width="7" height="7" className="evidence" aria-hidden="true" />;
}

function Viewer({ picture, result, overlay, onFile, imgRef, onReady, onBroken }) {
  const [over, setOver] = useState(false);
  return (
    <div className={`film${over ? " over" : ""}`}
      onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
      onDrop={(e) => { e.preventDefault(); setOver(false); onFile(e.dataTransfer.files[0]); }}>
      {picture
        ? <div className="sheet">
            <img key={picture.url} ref={imgRef} src={picture.url} alt="The chest X-ray being checked" 
              onLoad={(e) => { const i = e.currentTarget; i.parentElement.style.setProperty("--shape", i.naturalWidth / i.naturalHeight); onReady(); }} onError={onBroken} />
            {result && overlay && <Evidence map={result.evidence} />}
          </div>
        : <><img className="ghost" src="./examples/xray-4.webp" alt="" /><p>Your X-ray appears here</p></>}
    </div>
  );
}

function Result({ state, result, picture, overlay, setOverlay }) {
  if (state === "working") return <><p className="verdict">Checking the X-ray…</p><p className="small">The first one can take a few seconds.</p></>;
  if (PROBLEMS[state]) return <p className="problem">{PROBLEMS[state]}</p>;
  if (!result) return null;
  const found = result.score >= cut;
  return (
    <>
      <p className="verdict">{found ? "Signs of pneumonia found" : "No signs of pneumonia found"}</p>
      <div className="scale" role="img" aria-label={`Model score ${result.score.toFixed(2)}. Scores of ${cut.toFixed(2)} or more count as pneumonia.`}>
        <i style={{ left: `${cut * 100}%` }} /><b style={{ left: `${result.score * 100}%` }} />
      </div>
      <p className="small">Model score {result.score.toFixed(2)} out of 1. The line marks {cut.toFixed(2)}: from there up, it says pneumonia.
        The score is not the chance of being ill.</p>
      {picture.label && <p className="small">The label in the dataset for this X-ray: <strong>{picture.label}</strong>.</p>}
      <label className="check"><input type="checkbox" checked={overlay} onChange={(e) => setOverlay(e.target.checked)} />
        Show where the model saw signs of pneumonia</label>
      <p className="notice">This is a student project, not a medical test. Don't use it to decide about anyone's health.
        If someone is ill, see a doctor. If they struggle to breathe, get emergency help now.</p>
    </>
  );
}

function Bar({ title, right, wrong, rightText, wrongText }) {
  return (
    <div className="bar">
      <h3>{title}</h3>
      <div aria-hidden="true"><span style={{ flex: right }} /><span className="wrong" style={{ flex: wrong }} /></div>
      <p><strong>{right}</strong> {rightText}, <strong>{wrong}</strong> {wrongText}</p>
    </div>
  );
}

export default function App() {
  const [picture, setPicture] = useState(null);
  const [result, setResult] = useState(null);
  const [state, setState] = useState("idle");
  const [overlay, setOverlay] = useState(true);
  const img = useRef(), job = useRef(0);

  useEffect(() => { loadModel().catch(() => {}); }, []);      // fetch early; errors show when it is needed

  function show(next) {
    job.current++;
    if (picture?.own) URL.revokeObjectURL(picture.url);
    setResult(null); setState("working"); setPicture(next);
  }
  function openFile(file) {
    if (file) show({ url: URL.createObjectURL(file), own: true });
  }
  async function run() {
    const mine = job.current;
    try {
      const r = await examine(img.current);
      if (mine === job.current) { setResult(r); setState("done"); }
    } catch (e) {
      if (mine !== job.current) return;
      console.error(e);
      setState(e.message === "not-xray" ? "not-xray" : "other");
    }
  }

  return (
    <>
      <main>
        <section className="desk">
          <Viewer {...{ picture, result, overlay, imgRef: img }} onFile={openFile} onReady={run} onBroken={() => setState("not-image")} />
          <div className="side">
            <h1>Pneumonia Disease Finder</h1>
            <p className="lead">Choose a chest X-ray and a neural network looks for signs of pneumonia. It runs on your device, so the picture is never uploaded.</p>
            <label className="button">Choose an X-ray
              <input type="file" accept="image/*" onChange={(e) => { openFile(e.target.files[0]); e.target.value = ""; }} />
            </label>
            <div className="examples">
              <p id="ex">Or try one from a patient the model never saw:</p>
              <div role="group" aria-labelledby="ex">
                {examples.map((x, i) => (
                  <button key={x.file} onClick={() => show({ url: `./examples/${x.file}`, label: x.label })}
                    aria-label={`Example X-ray ${i + 1}`} aria-pressed={picture?.url === `./examples/${x.file}`}>
                    <img src={`./examples/${x.file}`} alt="" />
                  </button>
                ))}
              </div>
            </div>
            <div className="result" aria-live="polite"><Result {...{ state, result, picture, overlay, setOverlay }} /></div>
          </div>
        </section>

        <section className="text">
          <h2>How often is it right?</h2>
          <p>It was tested on {test.images} X-rays from patients who were not used in training. It was right on {pct(test.accuracy)} of them.</p>
          <Bar title="X-rays with pneumonia" right={test.true_pneumonia} wrong={test.missed_pneumonia} rightText="found" wrongText="missed" />
          <Bar title="Healthy X-rays" right={test.true_normal} wrong={test.false_alarm} rightText="cleared" wrongText="wrongly flagged" />
        </section>

        <section className="text">
          <h2>Where it can go wrong</h2>
          <ul>
            <li>It learned only from children aged 1 to 5, at one hospital in Guangzhou, China. Adults and other X-ray machines were never tested, so expect more mistakes there.</li>
            <li>It knows two answers, pneumonia or not. It can't recognise other lung problems.</li>
            <li>It can't tell a chest X-ray from any other black and white picture, and will score both.</li>
            <li>The highlighted areas show what raised the score. They don't mark where an infection is.</li>
          </ul>
        </section>

        <section className="text">
          <h2>How it works</h2>
          <p>The X-ray is shrunk to 224 by 224 pixels and passed through MobileNetV2, a small network that had already learned to see from everyday photos.
            Its last layers were retrained in TensorFlow on {metrics.train_images.toLocaleString("en")} chest X-rays.
            TensorFlow.js then runs the finished model inside your browser.</p>
          <p>X-rays from one patient never appear in both training and testing. The dataset's own split doesn't guarantee that, and it can make a model look better than it is.</p>
        </section>
      </main>
      <footer>
        <p>Made by <a href="https://mohammedimad0.github.io">Mohammed Imad</a>. <a href={REPO}>See the code on GitHub</a>.</p>
        <p>X-rays: Kermany, Zhang and Goldbaum, <a href="https://data.mendeley.com/datasets/rscbjbr9sj/2">Labeled Chest X-Ray Images</a>, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Example images were made smaller.</p>
      </footer>
    </>
  );
}
